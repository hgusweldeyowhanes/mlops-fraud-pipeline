"""Train fraud classifier, log to MLflow, register model, dump artifacts."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from shared.config import settings
from shared.features import build_features, label_from_rules, vector_to_row
from shared.metrics import CHAMPION_AUC
from shared.schemas import FEATURE_COLUMNS, TransactionEvent


ARTIFACTS = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))
ARTIFACTS.mkdir(parents=True, exist_ok=True)


def _synth_rows(n: int = 4000) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(42)
    rows: List[Dict[str, Any]] = []
    for i in range(n):
        amount = float(abs(rng.normal(80, 60)))
        if rng.random() < 0.1:
            amount = float(abs(rng.normal(900, 250)))
        amount = max(0.01, amount)
        device = float(np.clip(rng.beta(2, 5), 0, 1))
        hour = int(rng.integers(0, 24))
        country = str(rng.choice(["US", "GB", "DE", "NG", "RU", "CN", "BR", "CA"]))
        merchant = str(rng.choice(["electronics", "travel", "grocery", "other"]))
        event = TransactionEvent(
            event_id=f"seed-{i}",
            user_id=f"u-{int(rng.integers(1, 200))}",
            amount=amount,
            merchant_category=merchant,
            country=country,
            device_risk=device,
            hour=hour,
        )
        label = label_from_rules(event)
        if rng.random() < 0.05:
            label = 1 - label
        fv = build_features(
            event,
            user_txn_count_1h=float(rng.integers(0, 12)),
            user_amount_sum_1h=float(abs(rng.normal(200, 150))),
            user_avg_amount_24h=float(abs(rng.normal(90, 40))),
        )
        row = vector_to_row(fv)
        row["label"] = label
        rows.append(row)
    return rows


def _load_offline_or_synth() -> pd.DataFrame:
    try:
        from shared.feature_store import FeatureStore

        store = FeatureStore()
        rows = store.load_training_frame(limit=8000)
        if len(rows) >= 200:
            df = pd.DataFrame(rows)
            missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
            if missing:
                print(f"offline frame missing {missing}; using synthetic data", flush=True)
            else:
                return df
    except Exception as exc:  # noqa: BLE001
        print(f"offline store unavailable ({exc}); using synthetic data", flush=True)
    return pd.DataFrame(_synth_rows())


def _reference_stats(df: pd.DataFrame) -> Dict[str, Any]:
    stats: Dict[str, Any] = {"n": int(len(df)), "features": {}, "score_hist": [0] * 10}
    for col in FEATURE_COLUMNS:
        vals = df[col].astype(float).tolist()
        mean = float(np.mean(vals)) if vals else 0.0
        std = float(np.std(vals)) if vals else 1.0
        lo, hi = (float(min(vals)), float(max(vals))) if vals else (0.0, 1.0)
        if hi <= lo:
            hi = lo + 1.0
        hist = [0] * 10
        for v in vals:
            idx = min(9, int((v - lo) / (hi - lo) * 10))
            hist[idx] += 1
        stats["features"][col] = {"mean": mean, "std": std or 1.0, "hist": hist, "lo": lo, "hi": hi}
    return stats


def _score_hist(proba: np.ndarray) -> List[int]:
    hist = [0] * 10
    for v in proba:
        idx = min(9, max(0, int(float(v) * 10)))
        hist[idx] += 1
    return hist


def _metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> Dict[str, float]:
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "brier": float(brier_score_loss(y_true, proba)),
    }


def _best_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    best_t = 0.5
    best_f1 = -1.0
    for t in np.linspace(0.2, 0.8, 25):
        f1 = float(f1_score(y_true, (proba >= t).astype(int), zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t


def _calibrate(model: Any, X_val: pd.DataFrame, y_val: pd.Series) -> Any:
    calibrated = CalibratedClassifierCV(model, method="isotonic", cv="prefit")
    calibrated.fit(X_val, y_val)
    return calibrated


def _champion_auc(X_test: pd.DataFrame, y_test: pd.Series) -> Optional[float]:
    path = ARTIFACTS / "model.joblib"
    if not path.exists():
        return None
    try:
        bundle = joblib.load(path)
        model = bundle["model"]
        features = bundle.get("features") or FEATURE_COLUMNS
        if list(features) != list(FEATURE_COLUMNS):
            return None
        proba = model.predict_proba(X_test[features])[:, 1]
        return float(roc_auc_score(y_test, proba))
    except Exception as exc:  # noqa: BLE001
        print(f"champion eval skipped: {exc}", flush=True)
        return None


def _model_card(meta: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "name": settings.model_name,
        "version": meta.get("version"),
        "model_type": meta.get("model_type"),
        "threshold": meta.get("threshold"),
        "features": FEATURE_COLUMNS,
        "metrics": meta.get("metrics"),
        "champion": meta.get("champion"),
        "intended_use": "Demo card-transaction fraud scoring with review/block bands.",
        "limitations": "Synthetic labels. Not a certified risk system.",
        "trained_at": meta.get("trained_at"),
    }


def train_and_register(offline: bool = False) -> Dict[str, Any]:
    df = pd.DataFrame(_synth_rows()) if offline else _load_offline_or_synth()
    if "label" not in df.columns:
        raise RuntimeError("training frame missing label")
    X = df[FEATURE_COLUMNS].astype(float)
    y = df["label"].astype(int)
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

    candidates: List[Tuple[str, Any]] = [
        ("logreg", LogisticRegression(max_iter=500, class_weight="balanced")),
        ("rf", RandomForestClassifier(n_estimators=120, max_depth=8, random_state=42, class_weight="balanced")),
        ("gb", GradientBoostingClassifier(random_state=42)),
    ]

    tracking = "file://" + str((ARTIFACTS / "mlruns").resolve()) if offline else settings.mlflow_tracking_uri
    mlflow.set_tracking_uri(tracking)
    mlflow.set_experiment("fraud-detection")

    best_name = ""
    best_model = None
    best_auc = -1.0
    best_metrics: Dict[str, float] = {}
    best_threshold = 0.5

    with mlflow.start_run(run_name=f"train-{int(time.time())}") as run:
        for name, model in candidates:
            model.fit(X_train, y_train)
            calibrated = _calibrate(model, X_val, y_val)
            proba_val = calibrated.predict_proba(X_val)[:, 1]
            threshold = _best_threshold(y_val.to_numpy(), proba_val)
            proba = calibrated.predict_proba(X_test)[:, 1]
            metrics = _metrics(y_test.to_numpy(), proba, threshold)
            mlflow.log_metrics({f"{name}_{k}": v for k, v in metrics.items()})
            mlflow.log_metric(f"{name}_threshold", threshold)
            if metrics["roc_auc"] > best_auc:
                best_auc = metrics["roc_auc"]
                best_name = name
                best_model = calibrated
                best_metrics = metrics
                best_threshold = threshold

        assert best_model is not None
        champion_auc = _champion_auc(X_test, y_test)
        promote = champion_auc is None or best_auc + 1e-9 >= (champion_auc - settings.champion_auc_tolerance)
        mlflow.log_params(
            {
                "winner": best_name,
                "n_train": len(X_train),
                "features": len(FEATURE_COLUMNS),
                "threshold": best_threshold,
                "promoted": promote,
            }
        )
        mlflow.log_metrics(best_metrics)
        mlflow.sklearn.log_model(best_model, artifact_path="model")

        model_path = ARTIFACTS / "model.joblib"
        meta_path = ARTIFACTS / "model_meta.json"
        ref_path = ARTIFACTS / "reference_stats.json"
        card_path = ARTIFACTS / "model_card.json"
        challenger_path = ARTIFACTS / "challenger.joblib"

        bundle = {"model": best_model, "features": FEATURE_COLUMNS, "threshold": best_threshold}
        joblib.dump(bundle, challenger_path)
        if promote:
            if model_path.exists():
                shutil.copy2(model_path, ARTIFACTS / "model_prev.joblib")
            joblib.dump(bundle, model_path)
        elif not model_path.exists():
            joblib.dump(bundle, model_path)
            promote = True

        test_proba = best_model.predict_proba(X_test)[:, 1]
        meta = {
            "model_type": best_name,
            "metrics": best_metrics,
            "run_id": run.info.run_id,
            "version": run.info.run_id[:8],
            "features": FEATURE_COLUMNS,
            "threshold": best_threshold,
            "trained_at": time.time(),
            "champion": {
                "promoted": promote,
                "previous_auc": champion_auc,
                "challenger_auc": best_auc,
            },
        }
        if promote:
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            ref = _reference_stats(pd.concat([X_train, y_train.rename("label")], axis=1))
            ref["score_hist"] = _score_hist(test_proba)
            ref["score_lo"] = 0.0
            ref["score_hi"] = 1.0
            ref_path.write_text(json.dumps(ref, indent=2), encoding="utf-8")
            card_path.write_text(json.dumps(_model_card(meta), indent=2), encoding="utf-8")
            mlflow.log_artifact(str(ref_path))
            mlflow.log_artifact(str(card_path))
            try:
                CHAMPION_AUC.set(best_auc)
            except Exception:  # noqa: BLE001
                pass
        else:
            print(
                json.dumps(
                    {
                        "status": "challenger_rejected",
                        "challenger_auc": best_auc,
                        "champion_auc": champion_auc,
                    }
                ),
                flush=True,
            )
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                meta["last_challenger"] = {
                    "auc": best_auc,
                    "model_type": best_name,
                    "run_id": run.info.run_id,
                }
                meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            return meta

        if not offline:
            try:
                model_uri = f"runs:/{run.info.run_id}/model"
                mv = mlflow.register_model(model_uri, settings.model_name)
                client = mlflow.tracking.MlflowClient()
                client.transition_model_version_stage(
                    name=settings.model_name,
                    version=mv.version,
                    stage="Production",
                    archive_existing_versions=True,
                )
                meta["registry_version"] = mv.version
                meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            except Exception as exc:  # noqa: BLE001
                print(f"registry update skipped: {exc}", flush=True)

        print(json.dumps({"status": "trained", **meta}), flush=True)
        return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="Train without Kafka/Postgres/MLflow server")
    parser.add_argument("--loop", action="store_true", help="Listen for retrain signals")
    args = parser.parse_args()

    if args.loop and not args.offline:
        from shared.kafka_io import ensure_topics, make_consumer
        from shared.metrics import RETRAIN_TRIGGERS, serve_metrics

        metrics_port = int(os.getenv("METRICS_PORT", "9104"))
        serve_metrics(metrics_port)
        train_and_register(offline=False)
        ensure_topics([settings.topic_retrain, settings.topic_feedback])
        consumer = make_consumer("trainer", [settings.topic_retrain])
        print("trainer listening for retrain signals", flush=True)
        last = 0.0
        while True:
            msg = consumer.poll(1.0)
            if msg is None:
                continue
            if msg.error():
                print(msg.error(), flush=True)
                continue
            now = time.time()
            if now - last < settings.retrain_cooldown_sec:
                print("retrain skipped (cooldown)", flush=True)
                continue
            print(f"retrain triggered: {msg.value().decode('utf-8')}", flush=True)
            RETRAIN_TRIGGERS.inc()
            train_and_register(offline=False)
            last = now
    else:
        train_and_register(offline=args.offline)


if __name__ == "__main__":
    main()
