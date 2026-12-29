"""Synthetic transaction producer → Kafka `transactions` topic."""
from __future__ import annotations

import os
import random
import time
import uuid

from shared.config import settings
from shared.features import label_from_rules
from shared.kafka_io import ensure_topics, make_producer, publish
from shared.metrics import TRANSACTIONS_IN, serve_metrics
from shared.schemas import HIGH_RISK_COUNTRIES, TransactionEvent

MERCHANTS = ["electronics", "travel", "grocery", "other", "restaurant", "fuel"]
COUNTRIES = ["US", "GB", "DE", "FR", "NG", "RU", "CN", "BR", "PK", "CA", "AU"]


def _sample_event(fraud_boost: float = 0.0) -> TransactionEvent:
    amount = abs(random.gauss(80, 60))
    if random.random() < 0.08 + fraud_boost:
        amount = abs(random.gauss(900, 250))
    amount = max(0.01, amount)
    device_risk = min(1.0, max(0.0, random.betavariate(2, 5) + fraud_boost))
    hour = random.randint(0, 23)
    if random.random() < 0.1 + fraud_boost:
        hour = random.choice([0, 1, 2, 3, 23])
    country = random.choice(COUNTRIES)
    if random.random() < 0.12 + fraud_boost:
        country = random.choice(list(HIGH_RISK_COUNTRIES))
    event = TransactionEvent(
        event_id=str(uuid.uuid4()),
        user_id=f"u-{random.randint(1, 200)}",
        amount=round(amount, 2),
        merchant_category=random.choice(MERCHANTS),
        country=country,
        device_risk=round(device_risk, 3),
        hour=hour,
    )
    event.is_fraud = label_from_rules(event)
    return event


def _scheduled_boost(base: float, sent: int, drift_after: int, drift_max: float) -> float:
    if sent < drift_after or drift_max <= 0:
        return base
    ramp = min(1.0, (sent - drift_after) / max(1, drift_after))
    return min(1.0, base + drift_max * ramp)


def main() -> None:
    metrics_port = int(os.getenv("METRICS_PORT", "9101"))
    rate = float(os.getenv("PRODUCER_RATE", "5"))
    fraud_boost = float(os.getenv("FRAUD_BOOST", "0.0"))
    drift_after = int(os.getenv("DRIFT_AFTER_EVENTS", "250"))
    drift_max = float(os.getenv("DRIFT_BOOST_MAX", "0.22"))
    serve_metrics(metrics_port)

    ensure_topics(
        [
            settings.topic_transactions,
            settings.topic_predictions,
            settings.topic_retrain,
            settings.topic_dlq,
            settings.topic_feedback,
        ]
    )
    producer = make_producer()
    sent = 0
    print(
        f"producer started rate={rate}/s fraud_boost={fraud_boost} "
        f"drift_after={drift_after} drift_max={drift_max}",
        flush=True,
    )
    while True:
        boost = _scheduled_boost(fraud_boost, sent, drift_after, drift_max)
        event = _sample_event(fraud_boost=boost)
        publish(producer, settings.topic_transactions, event.model_dump(mode="json"), key=event.user_id)
        TRANSACTIONS_IN.inc()
        producer.flush(1)
        sent += 1
        time.sleep(max(0.05, 1.0 / rate))


if __name__ == "__main__":
    main()
