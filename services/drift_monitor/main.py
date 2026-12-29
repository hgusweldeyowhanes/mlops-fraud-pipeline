"""PSI + KS drift detection on live features and scores → Kafka retrain topic."""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Deque, Dict, List

from shared.config import settings
from shared.drift import hist_for, ks_from_hist, psi
from shared.kafka_io import ensure_topics, make_consumer, make_producer, publish
from shared.metrics import DRIFT_KS, DRIFT_PSI, RETRAIN_TRIGGERS, SCORE_PSI, serve_metrics
from shared.schemas import FEATURE_COLUMNS, RetrainSignal

ARTIFACTS = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))
WINDOW = int(os.getenv("DRIFT_WINDOW", "300"))
CHECK_EVERY = float(os.getenv("DRIFT_CHECK_SEC", "30"))


def _psi(expected: List[int], actual: List[int]) -> float:
    return psi(expected, actual)


def _load_reference() -> Dict[str, Any]:
    path = ARTIFACTS / "reference_stats.json"
    deadline = time.time() + 120
    while time.time() < deadline:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        time.sleep(2)
    return {"features": {}}


def main() -> None:
    metrics_port = int(os.getenv("METRICS_PORT", "9105"))
    serve_metrics(metrics_port)
    ensure_topics([settings.topic_predictions, settings.topic_retrain])
    ref = _load_reference()
    producer = make_producer()
    consumer = make_consumer("drift-monitor", [settings.topic_predictions])

    buffers: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=WINDOW))
    score_buf: Deque[float] = deque(maxlen=WINDOW)
    last_check = 0.0
    last_retrain = 0.0
    print("drift-monitor ready", flush=True)

    while True:
        msg = consumer.poll(1.0)
        if msg is not None and not msg.error():
            payload = json.loads(msg.value().decode("utf-8"))
            feats = payload.get("features") or {}
            for col in FEATURE_COLUMNS:
                if col in feats:
                    buffers[col].append(float(feats[col]))
            if "score" in payload:
                score_buf.append(float(payload["score"]))

        now = time.time()
        if now - last_check < CHECK_EVERY:
            continue
        last_check = now
        if not ref.get("features"):
            ref = _load_reference()
            continue
        if min((len(buffers[c]) for c in FEATURE_COLUMNS), default=0) < 50:
            continue

        per_feature_psi: Dict[str, float] = {}
        per_feature_ks: Dict[str, float] = {}
        for col in FEATURE_COLUMNS:
            meta = ref["features"].get(col) or {}
            expected = meta.get("hist") or [1] * 10
            lo = float(meta.get("lo", 0.0))
            hi = float(meta.get("hi", 1.0))
            actual = hist_for(list(buffers[col]), lo, hi)
            per_feature_psi[col] = psi(expected, actual)
            per_feature_ks[col] = ks_from_hist(expected, actual)

        mean_psi = sum(per_feature_psi.values()) / max(1, len(per_feature_psi))
        mean_ks = sum(per_feature_ks.values()) / max(1, len(per_feature_ks))
        DRIFT_PSI.set(mean_psi)
        DRIFT_KS.set(mean_ks)

        score_psi = 0.0
        expected_scores = ref.get("score_hist")
        if expected_scores and len(score_buf) >= 50:
            actual_scores = hist_for(list(score_buf), 0.0, 1.0)
            score_psi = psi(expected_scores, actual_scores)
            SCORE_PSI.set(score_psi)

        print(
            f"psi={mean_psi:.4f} ks={mean_ks:.4f} score_psi={score_psi:.4f} "
            f"threshold={settings.psi_threshold}",
            flush=True,
        )

        drifted = (
            mean_psi >= settings.psi_threshold
            or mean_ks >= settings.ks_threshold
            or score_psi >= settings.psi_threshold
        )
        if drifted and (now - last_retrain) >= settings.retrain_cooldown_sec:
            reasons = []
            if mean_psi >= settings.psi_threshold:
                reasons.append("psi_drift")
            if mean_ks >= settings.ks_threshold:
                reasons.append("ks_drift")
            if score_psi >= settings.psi_threshold:
                reasons.append("score_drift")
            signal = RetrainSignal(
                reason="+".join(reasons) or "drift",
                psi=mean_psi,
                ks=mean_ks,
                score_psi=score_psi,
                details={"per_feature_psi": per_feature_psi, "per_feature_ks": per_feature_ks},
            )
            publish(producer, settings.topic_retrain, signal.model_dump(mode="json"))
            producer.flush(2)
            RETRAIN_TRIGGERS.inc()
            last_retrain = now
            print(f"published retrain signal psi={mean_psi:.4f} ks={mean_ks:.4f}", flush=True)


if __name__ == "__main__":
    main()
