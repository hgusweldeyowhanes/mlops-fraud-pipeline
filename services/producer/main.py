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


def main() -> None:
    metrics_port = int(os.getenv("METRICS_PORT", "9101"))
    rate = float(os.getenv("PRODUCER_RATE", "5"))
    fraud_boost = float(os.getenv("FRAUD_BOOST", "0.0"))
    serve_metrics(metrics_port)

    ensure_topics([settings.topic_transactions, settings.topic_predictions, settings.topic_retrain])
    producer = make_producer()
    print(f"producer started rate={rate}/s fraud_boost={fraud_boost}", flush=True)
    while True:
        event = _sample_event(fraud_boost=fraud_boost)
        publish(producer, settings.topic_transactions, event.model_dump(mode="json"), key=event.user_id)
        TRANSACTIONS_IN.inc()
        producer.flush(1)
        time.sleep(max(0.05, 1.0 / rate))


if __name__ == "__main__":
    main()
