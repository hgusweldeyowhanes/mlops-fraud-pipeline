"""Consume transactions -> validate -> enrich features -> score (with circuit breaker) -> publish predictions."""
from __future__ import annotations

import json
import os
import signal
import time
from typing import Any, Dict

import httpx
from pydantic import ValidationError

from shared.circuit_breaker import CircuitBreaker
from shared.config import settings
from shared.feature_store import FeatureStore
from shared.features import build_features, vector_to_row
from shared.kafka_io import ensure_topics, make_consumer, make_producer, publish
from shared.metrics import (
    CIRCUIT_BREAKER_STATE,
    DQ_REJECTS,
    DQ_REJECTS_BY_REASON,
    FRAUD_RATE,
    PREDICTIONS,
    SCORE_LATENCY,
    TRANSACTIONS_IN,
    serve_metrics,
)
from shared.quality import validate_transaction
from shared.rules import evaluate_rules
from shared.schemas import TransactionEvent

_roll_n = 0
_roll_fraud = 0
_stop_requested = False


def _handle_stop(signum: int, _frame: Any) -> None:
    global _stop_requested
    print(f"stream-processor received signal {signum}; shutting down", flush=True)
    _stop_requested = True


def _score_via_api(client: httpx.Client, payload: Dict[str, Any]) -> Dict[str, Any]:
    url = f"{settings.serving_url.rstrip('/')}/v1/score"
    headers = {"X-API-Key": settings.api_key} if settings.api_key else {}
    resp = client.post(url, json=payload, headers=headers)
    resp.raise_for_status()
    return resp.json()


def _dead_letter(producer: Any, raw: str, errors: list[str]) -> None:
    DQ_REJECTS.inc()
    for err in errors:
        reason = err.split(" ", 1)[0].lower()[:32] or "unknown"
        DQ_REJECTS_BY_REASON.labels(reason=reason).inc()
    publish(
        producer,
        settings.topic_dlq,
        {"raw": raw, "errors": errors, "ts": time.time()},
    )
    producer.poll(0)


def main() -> None:
    global _roll_n, _roll_fraud
    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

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
    breaker = CircuitBreaker(
        failure_threshold=settings.cb_failure_threshold,
        recovery_sec=settings.cb_recovery_sec,
    )
    http_client = httpx.Client(
        timeout=httpx.Timeout(2.5, connect=1.0),
        limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
    )
    print("stream-processor ready", flush=True)

    try:
        while not _stop_requested:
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
                _dead_letter(producer, raw, ["invalid_json"])
                continue

            ok, errors = validate_transaction(payload)
            if not ok:
                _dead_letter(producer, raw, errors)
                continue
            try:
                event = TransactionEvent.model_validate(payload)
            except ValidationError as exc:
                _dead_letter(producer, raw, [f"schema_validation: {exc}"])
                continue

            TRANSACTIONS_IN.inc()

            aggs = store.update_user_aggregates(event.user_id, event.amount, event_id=event.event_id)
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
            if breaker.allow_request():
                try:
                    result = _score_via_api(http_client, score_payload)
                    breaker.record_success()
                    CIRCUIT_BREAKER_STATE.set(breaker.state_code())
                    SCORE_LATENCY.observe(time.perf_counter() - t0)
                    pred = {
                        "event_id": event.event_id,
                        "user_id": event.user_id,
                        "score": result["score"],
                        "ml_score": result.get("ml_score", result["score"]),
                        "is_fraud": result["is_fraud"],
                        "decision": result.get("decision", "allow"),
                        "risk_tier": result.get("risk_tier", "low"),
                        "triggered_rules": result.get("triggered_rules", []),
                        "reason_codes": result.get("reason_codes", []),
                        "model_version": result.get("model_version", "unknown"),
                        "shadow_score": result.get("shadow_score"),
                        "label": event.is_fraud,
                        "features": row,
                        "explanations": result.get("explanations", []),
                        "ts": event.ts.isoformat(),
                    }
                except Exception as exc:  # noqa: BLE001
                    breaker.record_failure()
                    CIRCUIT_BREAKER_STATE.set(breaker.state_code())
                    SCORE_LATENCY.observe(time.perf_counter() - t0)
                    rule_res = evaluate_rules(event.user_id, row, 0.7 if (event.amount > 700 and event.device_risk > 0.6) else 0.1)
                    is_fraud = rule_res.effective_score >= 0.7
                    pred = {
                        "event_id": event.event_id,
                        "user_id": event.user_id,
                        "score": rule_res.effective_score,
                        "is_fraud": is_fraud,
                        "decision": rule_res.decision_override or ("block" if is_fraud else "allow"),
                        "triggered_rules": rule_res.triggered_rules,
                        "model_version": "heuristic_fallback",
                        "label": event.is_fraud,
                        "features": row,
                        "error": str(exc),
                        "ts": event.ts.isoformat(),
                    }
            else:
                CIRCUIT_BREAKER_STATE.set(breaker.state_code())
                rule_res = evaluate_rules(event.user_id, row, 0.7 if (event.amount > 700 and event.device_risk > 0.6) else 0.1)
                is_fraud = rule_res.effective_score >= 0.7
                pred = {
                    "event_id": event.event_id,
                    "user_id": event.user_id,
                    "score": rule_res.effective_score,
                    "is_fraud": is_fraud,
                    "decision": rule_res.decision_override or ("block" if is_fraud else "allow"),
                    "triggered_rules": rule_res.triggered_rules,
                    "model_version": "circuit_open_fallback",
                    "label": event.is_fraud,
                    "features": row,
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
    finally:
        http_client.close()
        producer.flush(5)
        consumer.close()


if __name__ == "__main__":
    main()
