"""Consume transactions → validate → enrich features → score → publish predictions."""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict

import httpx
from pydantic import ValidationError

from shared.config import settings
from shared.feature_store import FeatureStore
from shared.features import build_features, vector_to_row
from shared.kafka_io import ensure_topics, make_consumer, make_producer, publish
from shared.metrics import DQ_REJECTS, FRAUD_RATE, PREDICTIONS, SCORE_LATENCY, TRANSACTIONS_IN, serve_metrics
from shared.quality import validate_transaction
from shared.schemas import TransactionEvent

_roll_n = 0
_roll_fraud = 0


def _score_via_api(payload: Dict[str, Any]) -> Dict[str, Any]:
    url = f"{settings.serving_url.rstrip('/')}/v1/score"
    with httpx.Client(timeout=5.0) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        return resp.json()


def _dead_letter(producer, raw: str, errors: list[str]) -> None:
    DQ_REJECTS.inc()
    publish(
        producer,
        settings.topic_dlq,
        {"raw": raw, "errors": errors, "ts": time.time()},
    )
    producer.poll(0)


def main() -> None:
    global _roll_n, _roll_fraud
    metrics_port = int(os.getenv("METRICS_PORT", "9102"))
    serve_metrics(metrics_port)

    ensure_topics(
        [
            settings.topic_transactions,
            settings.topic_predictions,
            settings.topic_dlq,
            settings.topic_feedback,
        ]
    )
    store = FeatureStore()
    producer = make_producer()
    consumer = make_consumer("stream-processor", [settings.topic_transactions])
    print("stream-processor ready", flush=True)

    while True:
        msg = consumer.poll(1.0)
        if msg is None:
            continue
        if msg.error():
            print(f"kafka error: {msg.error()}", flush=True)
            continue
        raw = msg.value().decode("utf-8")
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            _dead_letter(producer, raw, ["invalid json"])
            continue

        ok, errors = validate_transaction(payload)
        if not ok:
            _dead_letter(producer, raw, errors)
            continue
        try:
            event = TransactionEvent.model_validate(payload)
        except ValidationError as exc:
            _dead_letter(producer, raw, [str(exc)])
            continue

        TRANSACTIONS_IN.inc()

        aggs = store.update_user_aggregates(event.user_id, event.amount)
        fv = build_features(
            event,
            user_txn_count_1h=aggs["user_txn_count_1h"],
            user_amount_sum_1h=aggs["user_amount_sum_1h"],
            user_avg_amount_24h=aggs["user_avg_amount_24h"],
        )
        row = vector_to_row(fv)
        store.put_online(event.user_id, row)
        store.put_offline(event.event_id, event.user_id, row, event.is_fraud)

        score_payload = {
            "user_id": event.user_id,
            "amount": event.amount,
            "merchant_category": event.merchant_category,
            "country": event.country,
            "device_risk": event.device_risk,
            "hour": event.hour,
            "request_id": event.event_id,
        }
        t0 = time.perf_counter()
        try:
            result = _score_via_api(score_payload)
            SCORE_LATENCY.observe(time.perf_counter() - t0)
            pred = {
                "event_id": event.event_id,
                "user_id": event.user_id,
                "score": result["score"],
                "is_fraud": result["is_fraud"],
                "decision": result.get("decision", "allow"),
                "model_version": result.get("model_version", "unknown"),
                "label": event.is_fraud,
                "features": row,
                "explanations": result.get("explanations", []),
                "ts": event.ts.isoformat(),
            }
        except Exception as exc:  # noqa: BLE001
            SCORE_LATENCY.observe(time.perf_counter() - t0)
            heuristic = 1 if (event.amount > 700 and event.device_risk > 0.6) else 0
            pred = {
                "event_id": event.event_id,
                "user_id": event.user_id,
                "score": float(heuristic),
                "is_fraud": bool(heuristic),
                "decision": "block" if heuristic else "allow",
                "model_version": "heuristic",
                "label": event.is_fraud,
                "features": row,
                "error": str(exc),
                "ts": event.ts.isoformat(),
            }

        publish(producer, settings.topic_predictions, pred, key=event.user_id)
        producer.poll(0)
        PREDICTIONS.labels(label=str(int(pred["is_fraud"]))).inc()
        _roll_n += 1
        _roll_fraud += int(pred["is_fraud"])
        if _roll_n >= 50:
            FRAUD_RATE.set(_roll_fraud / _roll_n)
            _roll_n = 0
            _roll_fraud = 0


if __name__ == "__main__":
    main()
