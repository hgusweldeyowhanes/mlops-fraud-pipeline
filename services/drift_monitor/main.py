"""PSI drift detection on live prediction features → Kafka retrain topic."""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Deque, Dict, List

from shared.config import settings
from shared.kafka_io import ensure_topics, make_consumer, make_producer, publish
from shared.metrics import DRIFT_PSI, RETRAIN_TRIGGERS, serve_metrics
from shared.schemas import FEATURE_COLUMNS, RetrainSignal

ARTIFACTS = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))
WINDOW = int(os.getenv("DRIFT_WINDOW", "300"))
CHECK_EVERY = float(os.getenv("DRIFT_CHECK_SEC", "30"))


def _psi(expected: List[int], actual: List[int]) -> float:
    eps = 1e-6
    e_total = sum(expected) + eps * len(expected)
    a_total = sum(actual) + eps * len(actual)
    total = 0.0
    for e, a in zip(expected, actual):
        e_p = (e + eps) / e_total
        a_p = (a + eps) / a_total
        total += (a_p - e_p) * __import__("math").log(a_p / e_p)
    return float(total)


def _load_reference() -> Dict[str, Any]:
    path = ARTIFACTS / "reference_stats.json"
    deadline = time.time() + 120
    while time.time() < deadline:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        time.sleep(2)
    return {"features": {}}


def _hist_for(values: List[float], lo: float, hi: float) -> List[int]:
    if hi <= lo:
        hi = lo + 1.0
    hist = [0] * 10
    for v in values:
        idx = min(9, int((v - lo) / (hi - lo) * 10))
        hist[idx] += 1
    return hist


def main() -> None:
    metrics_port = int(os.getenv("METRICS_PORT", "9105"))
    serve_metrics(metrics_port)
    ensure_topics([settings.topic_predictions, settings.topic_retrain])
    ref = _load_reference()
    producer = make_producer()
    consumer = make_consumer("drift-monitor", [settings.topic_predictions])

    buffers: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=WINDOW))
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

        now = time.time()
        if now - last_check < CHECK_EVERY:
            continue
        last_check = now
        if not ref.get("features"):
            ref = _load_reference()
            continue
        if min((len(buffers[c]) for c in FEATURE_COLUMNS), default=0) < 50:
            continue

        per_feature: Dict[str, float] = {}
        for col in FEATURE_COLUMNS:
            meta = ref["features"].get(col) or {}
            expected = meta.get("hist") or [1] * 10
            lo = float(meta.get("lo", 0.0))
            hi = float(meta.get("hi", 1.0))
            actual = _hist_for(list(buffers[col]), lo, hi)
            per_feature[col] = _psi(expected, actual)

        mean_psi = sum(per_feature.values()) / max(1, len(per_feature))
        DRIFT_PSI.set(mean_psi)
        print(f"psi={mean_psi:.4f} threshold={settings.psi_threshold}", flush=True)

        if mean_psi >= settings.psi_threshold and (now - last_retrain) >= settings.retrain_cooldown_sec:
            signal = RetrainSignal(
                reason="psi_drift",
                psi=mean_psi,
                details={"per_feature": per_feature},
            )
            publish(producer, settings.topic_retrain, signal.model_dump(mode="json"))
            producer.flush(2)
            RETRAIN_TRIGGERS.inc()
            last_retrain = now
            print(f"published retrain signal psi={mean_psi:.4f}", flush=True)


if __name__ == "__main__":
    main()
