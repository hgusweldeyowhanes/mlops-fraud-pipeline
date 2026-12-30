"""PSI + KS + JS feature drift and live concept-drift detector -> Kafka retrain topic."""
from __future__ import annotations

import json
import os
import signal
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Deque, Dict, List

from shared.config import settings
from shared.drift import ConceptDriftTracker, evaluate_feature_drift, hist_for, psi
from shared.kafka_io import ensure_topics, make_consumer, make_producer, publish
from shared.metrics import (
    DRIFT_JS,
    DRIFT_KS,
    DRIFT_MAX_PSI,
    DRIFT_PSI,
    FEATURE_PSI,
    LIVE_AUC,
    LIVE_BRIER,
    RETRAIN_TRIGGERS,
    SCORE_PSI,
    serve_metrics,
)
from shared.schemas import FEATURE_COLUMNS, RetrainSignal

ARTIFACTS = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))
WINDOW = int(os.getenv("DRIFT_WINDOW", "300"))
CHECK_EVERY = float(os.getenv("DRIFT_CHECK_SEC", "30"))
_stop_requested = False


def _handle_stop(signum: int, _frame: Any) -> None:
    global _stop_requested
    print(f"drift-monitor received signal {signum}; shutting down", flush=True)
    _stop_requested = True


def _psi(expected: List[int], actual: List[int]) -> float:
    return psi(expected, actual)


def _load_reference() -> Dict[str, Any]:
    path = ARTIFACTS / "reference_stats.json"
    deadline = time.time() + 120
    while time.time() < deadline and not _stop_requested:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        time.sleep(2)
    return {"features": {}}


def _load_baseline_auc() -> float | None:
    meta_path = ARTIFACTS / "model_meta.json"
    if not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        auc = (meta.get("metrics") or {}).get("roc_auc")
        return float(auc) if auc is not None else None
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    metrics_port = int(os.getenv("METRICS_PORT", "9105"))
    serve_metrics(metrics_port)
    ensure_topics([settings.topic_predictions, settings.topic_retrain])
    ref = _load_reference()
    baseline_auc = _load_baseline_auc()
    producer = make_producer()
    consumer = make_consumer("drift-monitor", [settings.topic_predictions])

    buffers: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=WINDOW))
    score_buf: Deque[float] = deque(maxlen=WINDOW)
    concept_tracker = ConceptDriftTracker(maxlen=WINDOW, min_samples=50)
    last_check = 0.0
    last_retrain = 0.0
    print("drift-monitor ready", flush=True)

    try:
        while not _stop_requested:
            msg = consumer.poll(1.0)
            if msg is not None and not msg.error():
                payload = json.loads(msg.value().decode("utf-8"))
                feats = payload.get("features") or {}
                for col in FEATURE_COLUMNS:
                    if col in feats:
                        buffers[col].append(float(feats[col]))
                if "score" in payload:
                    score = float(payload["score"])
                    score_buf.append(score)
                    if payload.get("label") is not None:
                        concept_tracker.add(int(payload["label"]), score)

            now = time.time()
            if now - last_check < CHECK_EVERY:
                continue
            last_check = now
            if not ref.get("features"):
                ref = _load_reference()
                baseline_auc = _load_baseline_auc()
                continue
            if min((len(buffers[c]) for c in FEATURE_COLUMNS), default=0) < 50:
                continue

            report = evaluate_feature_drift(
                ref["features"],
                buffers,
                FEATURE_COLUMNS,
                psi_threshold=settings.psi_threshold,
                psi_max_threshold=settings.psi_max_threshold,
                ks_threshold=settings.ks_threshold,
                js_threshold=settings.js_threshold,
                min_drifted_features=settings.min_drifted_features,
            )
            DRIFT_PSI.set(report["mean_psi"])
            DRIFT_MAX_PSI.set(report["max_psi"])
            DRIFT_KS.set(report["mean_ks"])
            DRIFT_JS.set(report["mean_js"])
            for col, val in report["per_feature_psi"].items():
                FEATURE_PSI.labels(feature=col).set(val)

            score_psi = 0.0
            expected_scores = ref.get("score_hist")
            if expected_scores and len(score_buf) >= 50:
                actual_scores = hist_for(list(score_buf), 0.0, 1.0)
                score_psi = psi(expected_scores, actual_scores)
                SCORE_PSI.set(score_psi)

            concept_drifted, concept_reasons, live = concept_tracker.is_drifted(
                baseline_auc=baseline_auc,
                auc_drop=settings.concept_drift_auc_drop,
                brier_max=settings.concept_drift_brier_max,
            )
            if live.get("ready"):
                if live.get("auc") is not None:
                    LIVE_AUC.set(live["auc"])
                if live.get("brier") is not None:
                    LIVE_BRIER.set(live["brier"])

            print(
                f"psi_mean={report['mean_psi']:.4f} psi_max={report['max_psi']:.4f} "
                f"ks={report['mean_ks']:.4f} js={report['mean_js']:.4f} "
                f"score_psi={score_psi:.4f} severity={report['severity']} "
                f"drifted_features={len(report['drifted_features'])} "
                f"live_auc={live.get('auc')}",
                flush=True,
            )

            reasons = list(report["reasons"])
            if score_psi >= settings.psi_threshold:
                reasons.append("score_drift")
            if concept_drifted:
                reasons.extend(concept_reasons)

            if reasons and (now - last_retrain) >= settings.retrain_cooldown_sec:
                signal_msg = RetrainSignal(
                    reason="+".join(reasons),
                    psi=report["mean_psi"],
                    max_psi=report["max_psi"],
                    ks=report["mean_ks"],
                    js_divergence=report["mean_js"],
                    score_psi=score_psi,
                    drifted_features=report["drifted_features"],
                    severity=report["severity"],
                    live_auc=live.get("auc"),
                    live_brier=live.get("brier"),
                    details={
                        "per_feature_psi": report["per_feature_psi"],
                        "per_feature_ks": report["per_feature_ks"],
                        "per_feature_js": report["per_feature_js"],
                        "live_metrics": live,
                    },
                )
                publish(producer, settings.topic_retrain, signal_msg.model_dump(mode="json"))
                producer.flush(2)
                RETRAIN_TRIGGERS.inc()
                last_retrain = now
                print(f"published retrain signal reasons={signal_msg.reason}", flush=True)
    finally:
        producer.flush(2)
        consumer.close()


if __name__ == "__main__":
    main()
