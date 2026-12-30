"""Train fraud classifiers with calibration, ensembles, cost-sensitive thresholds, slices, and rollback."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from shared.config import settings
from shared.evaluation import (
    calibration_bins,
    compute_metrics,
    evaluate_promotion,
    optimize_threshold_cost,
    optimize_threshold_f1,
    slice_metrics,
)
from shared.features import build_features, label_from_rules, vector_to_row
from shared.metrics import CHALLENGER_REJECTED, CHAMPION_AUC, CHAMPION_BRIER, CHAMPION_PR_AUC
from shared.models import ScaledLogisticRegression
from shared.schemas import FEATURE_COLUMNS, TransactionEvent


ARTIFACTS = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))
ARTIFACTS.mkdir(parents=True, exist_ok=True)
_stop_requested = False


def _handle_stop(signum: int, _frame: Any) -> None:
    global _stop_requested
    print(f"trainer received signal {signum}; shutting down", flush=True)
    _stop_requested = True


def _atomic_dump_joblib(obj: Any, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    joblib.dump(obj, tmp)
    os.replace(tmp, target)


def _atomic_write_json(data: Dict[str, Any], target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, target)


def _append_history(entry: Dict[str, Any]) -> None:
    history_path = ARTIFACTS / "history.jsonl"
    with history_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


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
        row["sample_weight"] = 1.0
        rows.append(row)
    return rows


def _load_feedback_rows() -> List[Dict[str, Any]]:
    path = ARTIFACTS / "feedback.jsonl"
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        feats = rec.get("features")
        if not isinstance(feats, dict):
            continue
        if not all(col in feats for col in FEATURE_COLUMNS):
            continue
        row = {col: float(feats[col]) for col in FEATURE_COLUMNS}
        row["label"] = int(rec.get("is_fraud", 0))
        row["sample_weight"] = float(settings.feedback_weight)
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
                df["sample_weight"] = 1.0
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


def _calibrate(model: Any, X_cal: pd.DataFrame, y_cal: pd.Series) -> Any:
    """Calibrate probabilities on a held-out calibration split (sklearn version-safe)."""
    try:
        from sklearn.frozen import FrozenEstimator  # sklearn >= 1.6

        calibrated = CalibratedClassifierCV(FrozenEstimator(model), method="isotonic")
        calibrated.fit(X_cal, y_cal)
        return calibrated
    except ImportError:
        calibrated = CalibratedClassifierCV(model, method="isotonic", cv="prefit")
        calibrated.fit(X_cal, y_cal)
        return calibrated


def _extract_feature_importances(model: Any) -> Dict[str, float]:
    from shared.explain import _extract_importance_and_coef

    avg_imp, avg_coef = _extract_importance_and_coef(model, len(FEATURE_COLUMNS))
    arr = avg_imp if avg_imp is not None else (np.abs(avg_coef) if avg_coef is not None else None)
    if arr is None:
        return {}
    total = float(arr.sum()) or 1.0
    pairs = {col: round(float(val / total), 5) for col, val in zip(FEATURE_COLUMNS, arr)}
    return dict(sorted(pairs.items(), key=lambda kv: -kv[1]))


def _evaluate_champion(X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Optional[float]]:
    path = ARTIFACTS / "model.joblib"
    if not path.exists():
        return {"roc_auc": None, "pr_auc": None, "brier": None}
    try:
        bundle = joblib.load(path)
        model = bundle["model"]
        features = bundle.get("features") or FEATURE_COLUMNS
        if list(features) != list(FEATURE_COLUMNS):
            return {"roc_auc": None, "pr_auc": None, "brier": None}
        proba = model.predict_proba(X_test[features])[:, 1]
        y_arr = y_test.to_numpy()
        has_both = len(np.unique(y_arr)) >= 2
        return {
            "roc_auc": float(roc_auc_score(y_arr, proba)) if has_both else None,
            "pr_auc": float(average_precision_score(y_arr, proba)) if has_both else None,
            "brier": float(brier_score_loss(y_arr, proba)),
        }
    except Exception as exc:  # noqa: BLE001
        print(f"champion eval skipped: {exc}", flush=True)
        return {"roc_auc": None, "pr_auc": None, "brier": None}


def _model_card(meta: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "name": settings.model_name,
        "version": meta.get("version"),
        "model_type": meta.get("model_type"),
        "threshold": meta.get("threshold"),
        "cost_threshold": meta.get("cost_threshold"),
        "features": FEATURE_COLUMNS,
        "metrics": meta.get("metrics"),
        "comparison": meta.get("comparison"),
        "slice_metrics": meta.get("slice_metrics"),
        "calibration_bins": meta.get("calibration_bins"),
        "feature_importances": meta.get("feature_importances"),
        "feedback_rows_used": meta.get("feedback_rows_used", 0),
        "champion": meta.get("champion"),
        "intended_use": "Card-transaction fraud scoring with hybrid policy rules, shadow mode, and review/block bands.",
        "limitations": "Synthetic baseline labels unless fed by production analyst feedback. Not a certified risk system.",
        "trained_at": meta.get("trained_at"),
    }


def _build_candidates() -> List[Tuple[str, Any]]:
    logreg = ScaledLogisticRegression(max_iter=500, class_weight="balanced")
    rf = RandomForestClassifier(
        n_estimators=160,
        max_depth=9,
        min_samples_leaf=3,
        random_state=42,
        class_weight="balanced",
    )
    gb = GradientBoostingClassifier(
        n_estimators=120,
        max_depth=3,
        learning_rate=0.06,
        random_state=42,
    )
    hgb = HistGradientBoostingClassifier(
        max_depth=6,
        learning_rate=0.06,
        max_iter=150,
        random_state=42,
    )
    ensemble = VotingClassifier(
        estimators=[
            ("logreg", ScaledLogisticRegression(max_iter=500, class_weight="balanced")),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=120,
                    max_depth=9,
                    min_samples_leaf=3,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
            (
                "hgb",
                HistGradientBoostingClassifier(
                    max_depth=6,
                    learning_rate=0.06,
                    max_iter=150,
                    random_state=42,
                ),
            ),
        ],
        voting="soft",
    )
    return [
        ("logreg", logreg),
        ("rf", rf),
        ("gb", gb),
        ("hgb", hgb),
        ("ensemble", ensemble),
    ]


def _fit_with_optional_weights(name: str, model: Any, X_train: pd.DataFrame, y_train: pd.Series, w_train: np.ndarray) -> None:
    model.fit(X_train, y_train, sample_weight=w_train)


def _split_data(
    X: pd.DataFrame, y: pd.Series, w: np.ndarray
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series, np.ndarray]:
    """4-way split: train (60%), cal (15%), val (10%), test (15%) to eliminate calibration/threshold leakage."""
    X_train, X_temp, y_train, y_temp, w_train, _ = train_test_split(
        X, y, w, test_size=0.4, random_state=42, stratify=y
    )
    X_cal, X_vt, y_cal, y_vt = train_test_split(X_temp, y_temp, test_size=0.625, random_state=42, stratify=y_temp)
    X_val, X_test, y_val, y_test = train_test_split(X_vt, y_vt, test_size=0.6, random_state=42, stratify=y_vt)
    return X_train, X_cal, X_val, X_test, y_train, y_cal, y_val, y_test, w_train


def rollback_model() -> Dict[str, Any]:
    """Atomically roll back `model.joblib` to `model_prev.joblib`."""
    prev_path = ARTIFACTS / "model_prev.joblib"
    model_path = ARTIFACTS / "model.joblib"
    meta_path = ARTIFACTS / "model_meta.json"
    if not prev_path.exists():
        raise FileNotFoundError("no previous champion model available at model_prev.joblib")
    tmp_swap = ARTIFACTS / "model_rollback.tmp"
    shutil.copy2(prev_path, tmp_swap)
    os.replace(tmp_swap, model_path)
    bundle = joblib.load(model_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    restored_version = str(bundle.get("version", "rollback"))
    meta["rolled_back_from"] = meta.get("version")
    meta["version"] = restored_version
    meta["model_type"] = bundle.get("model_type", meta.get("model_type"))
    meta["threshold"] = float(bundle.get("threshold", meta.get("threshold", 0.5)))
    meta["rolled_back_at"] = time.time()
    _atomic_write_json(meta, meta_path)
    _append_history({"action": "rollback", "version": restored_version, "ts": time.time()})
    return meta


def train_and_register(offline: bool = False) -> Dict[str, Any]:
    df = pd.DataFrame(_synth_rows()) if offline else _load_offline_or_synth()
    if "sample_weight" not in df.columns:
        df["sample_weight"] = 1.0

    feedback_rows = _load_feedback_rows()
    if feedback_rows:
        fb_df = pd.DataFrame(feedback_rows)
        df = pd.concat([df, fb_df], ignore_index=True)

    if "label" not in df.columns:
        raise RuntimeError("training frame missing label")

    X = df[FEATURE_COLUMNS].astype(float)
    y = df["label"].astype(int)
    w = df["sample_weight"].astype(float).to_numpy()
    X_train, X_cal, X_val, X_test, y_train, y_cal, y_val, y_test, w_train = _split_data(X, y, w)

    # Compute baseline stats from training split for reference-centered explanations
    baseline_means = {col: float(X_train[col].mean()) for col in FEATURE_COLUMNS}
    baseline_stds = {col: float(X_train[col].std()) or 1.0 for col in FEATURE_COLUMNS}

    candidates = _build_candidates()

    tracking = "file://" + str((ARTIFACTS / "mlruns").resolve()) if offline else settings.mlflow_tracking_uri
    mlflow.set_tracking_uri(tracking)
    mlflow.set_experiment("fraud-detection")

    best_name = ""
    best_model = None
    best_score = -1.0
    best_metrics: Dict[str, float] = {}
    best_threshold = 0.5
    best_cost_threshold = 0.5
    comparison: Dict[str, Dict[str, float]] = {}

    with mlflow.start_run(run_name=f"train-{int(time.time())}") as run:
        version = run.info.run_id[:8]
        for name, model in candidates:
            _fit_with_optional_weights(name, model, X_train, y_train, w_train)
            calibrated = _calibrate(model, X_cal, y_cal)

            proba_val = calibrated.predict_proba(X_val)[:, 1]
            threshold = optimize_threshold_f1(y_val.to_numpy(), proba_val)
            cost_threshold, _ = optimize_threshold_cost(
                y_val.to_numpy(),
                proba_val,
                fp_cost=settings.fp_cost,
                fn_cost=settings.fn_cost,
            )

            proba_test = calibrated.predict_proba(X_test)[:, 1]
            metrics = compute_metrics(
                y_test.to_numpy(),
                proba_test,
                threshold,
                fp_cost=settings.fp_cost,
                fn_cost=settings.fn_cost,
            )
            comparison[name] = {
                "roc_auc": round(metrics["roc_auc"], 5),
                "pr_auc": round(metrics["pr_auc"], 5),
                "brier": round(metrics["brier"], 5),
                "ece": round(metrics["ece"], 5),
                "f1": round(metrics["f1"], 5),
                "recall_at_5pct_fpr": round(metrics["recall_at_5pct_fpr"], 5),
                "expected_cost_per_txn": round(metrics["expected_cost_per_txn"], 4),
            }
            mlflow.log_metrics({f"{name}_{k}": v for k, v in metrics.items()})
            mlflow.log_metric(f"{name}_threshold", threshold)
            mlflow.log_metric(f"{name}_cost_threshold", cost_threshold)

            # Primary ranking blends ROC-AUC with PR-AUC (crucial for imbalanced fraud)
            rank_score = 0.65 * metrics["roc_auc"] + 0.35 * metrics["pr_auc"]
            if rank_score > best_score:
                best_score = rank_score
                best_name = name
                best_model = calibrated
                best_metrics = metrics
                best_threshold = threshold
                best_cost_threshold = cost_threshold

        assert best_model is not None
        champ = _evaluate_champion(X_test, y_test)
        promote, promo_reasons = evaluate_promotion(
            best_metrics,
            champ["roc_auc"],
            champion_pr_auc=champ["pr_auc"],
            champion_brier=champ["brier"],
            auc_tolerance=settings.champion_auc_tolerance,
            pr_auc_tolerance=settings.champion_pr_auc_tolerance,
            brier_tolerance=settings.champion_brier_tolerance,
        )

        model_path = ARTIFACTS / "model.joblib"
        meta_path = ARTIFACTS / "model_meta.json"
        ref_path = ARTIFACTS / "reference_stats.json"
        card_path = ARTIFACTS / "model_card.json"
        challenger_path = ARTIFACTS / "challenger.joblib"

        if not model_path.exists():
            promote = True
            promo_reasons = ["no_existing_champion"]

        mlflow.log_params(
            {
                "winner": best_name,
                "n_train": len(X_train),
                "n_cal": len(X_cal),
                "n_val": len(X_val),
                "n_test": len(X_test),
                "feedback_rows_used": len(feedback_rows),
                "features": len(FEATURE_COLUMNS),
                "threshold": best_threshold,
                "cost_threshold": best_cost_threshold,
                "promoted": promote,
            }
        )
        mlflow.log_metrics(best_metrics)
        mlflow.sklearn.log_model(best_model, artifact_path="model")

        bundle = {
            "model": best_model,
            "features": FEATURE_COLUMNS,
            "threshold": best_threshold,
            "cost_threshold": best_cost_threshold,
            "version": version,
            "model_type": best_name,
            "baseline_means": baseline_means,
            "baseline_stds": baseline_stds,
        }
        # Always persist latest challenger so serving can run shadow scoring
        _atomic_dump_joblib(bundle, challenger_path)

        test_proba = best_model.predict_proba(X_test)[:, 1]
        slices = slice_metrics(X_test, y_test.to_numpy(), test_proba, best_threshold)
        cal_bins = calibration_bins(y_test.to_numpy(), test_proba, n_bins=10)
        feat_imp = _extract_feature_importances(best_model)

        meta: Dict[str, Any] = {
            "model_type": best_name,
            "metrics": best_metrics,
            "comparison": comparison,
            "slice_metrics": slices,
            "calibration_bins": cal_bins,
            "feature_importances": feat_imp,
            "feedback_rows_used": len(feedback_rows),
            "run_id": run.info.run_id,
            "version": version,
            "features": FEATURE_COLUMNS,
            "threshold": best_threshold,
            "cost_threshold": best_cost_threshold,
            "trained_at": time.time(),
            "champion": {
                "promoted": promote,
                "reasons": promo_reasons,
                "previous_auc": champ["roc_auc"],
                "previous_pr_auc": champ["pr_auc"],
                "previous_brier": champ["brier"],
                "challenger_auc": best_metrics["roc_auc"],
                "challenger_pr_auc": best_metrics["pr_auc"],
                "challenger_brier": best_metrics["brier"],
            },
        }

        if promote:
            if model_path.exists():
                prev_tmp = ARTIFACTS / "model_prev.joblib.tmp"
                shutil.copy2(model_path, prev_tmp)
                os.replace(prev_tmp, ARTIFACTS / "model_prev.joblib")
            _atomic_dump_joblib(bundle, model_path)
            _atomic_write_json(meta, meta_path)

            ref = _reference_stats(pd.concat([X_train, y_train.rename("label")], axis=1))
            ref["score_hist"] = _score_hist(test_proba)
            ref["score_lo"] = 0.0
            ref["score_hi"] = 1.0
            _atomic_write_json(ref, ref_path)
            _atomic_write_json(_model_card(meta), card_path)
            mlflow.log_artifact(str(ref_path))
            mlflow.log_artifact(str(card_path))
            try:
                CHAMPION_AUC.set(best_metrics["roc_auc"])
                CHAMPION_PR_AUC.set(best_metrics["pr_auc"])
                CHAMPION_BRIER.set(best_metrics["brier"])
            except Exception:  # noqa: BLE001
                pass
            _append_history({"action": "promote", "version": version, "model_type": best_name, "metrics": best_metrics, "ts": time.time()})
        else:
            CHALLENGER_REJECTED.inc()
            _append_history(
                {
                    "action": "reject",
                    "version": version,
                    "model_type": best_name,
                    "reasons": promo_reasons,
                    "metrics": best_metrics,
                    "ts": time.time(),
                }
            )
            print(json.dumps({"status": "challenger_rejected", "reasons": promo_reasons, "champion": champ}), flush=True)
            if meta_path.exists():
                existing = json.loads(meta_path.read_text(encoding="utf-8"))
                existing["last_challenger"] = {
                    "version": version,
                    "model_type": best_name,
                    "run_id": run.info.run_id,
                    "auc": best_metrics["roc_auc"],
                    "pr_auc": best_metrics["pr_auc"],
                    "brier": best_metrics["brier"],
                    "reasons": promo_reasons,
                }
                _atomic_write_json(existing, meta_path)
                return existing
            return meta

        if not offline:
            try:
                model_uri = f"runs:/{run.info.run_id}/model"
                mv = mlflow.register_model(model_uri, settings.model_name)
                client = mlflow.tracking.MlflowClient()
                if hasattr(client, "set_registered_model_alias"):
                    client.set_registered_model_alias(settings.model_name, "champion", str(mv.version))
                else:
                    client.transition_model_version_stage(
                        name=settings.model_name,
                        version=mv.version,
                        stage="Production",
                        archive_existing_versions=True,
                    )
                meta["registry_version"] = mv.version
                _atomic_write_json(meta, meta_path)
            except Exception as exc:  # noqa: BLE001
                print(f"registry update skipped: {exc}", flush=True)

        print(json.dumps({"status": "trained", "version": version, "model_type": best_name, "metrics": best_metrics}), flush=True)
        return meta


def main() -> None:
    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="Train without Kafka/Postgres/MLflow server")
    parser.add_argument("--loop", action="store_true", help="Listen for retrain signals")
    parser.add_argument("--rollback", action="store_true", help="Roll back to previous champion model")
    args = parser.parse_args()

    if args.rollback:
        meta = rollback_model()
        print(json.dumps({"status": "rolled_back", "version": meta.get("version")}), flush=True)
        return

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
        try:
            while not _stop_requested:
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
        finally:
            consumer.close()
    else:
        train_and_register(offline=args.offline)


if __name__ == "__main__":
    main()
