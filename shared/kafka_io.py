from __future__ import annotations

import json
import time
from typing import Any, Callable, Iterable, Optional

from confluent_kafka import Consumer, KafkaException, Producer
from confluent_kafka.admin import AdminClient, NewTopic

from shared.config import settings


def wait_for_kafka(bootstrap: Optional[str] = None, timeout_sec: float = 90.0) -> None:
    bootstrap = bootstrap or settings.kafka_bootstrap
    deadline = time.time() + timeout_sec
    last_err = None
    while time.time() < deadline:
        try:
            admin = AdminClient({"bootstrap.servers": bootstrap})
            admin.list_topics(timeout=5)
            return
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(2)
    raise RuntimeError(f"Kafka not ready at {bootstrap}: {last_err}")


def ensure_topics(topics: Iterable[str], bootstrap: Optional[str] = None, partitions: int = 1) -> None:
    bootstrap = bootstrap or settings.kafka_bootstrap
    wait_for_kafka(bootstrap)
    admin = AdminClient({"bootstrap.servers": bootstrap})
    existing = set(admin.list_topics(timeout=10).topics.keys())
    to_create = [NewTopic(t, num_partitions=partitions, replication_factor=1) for t in topics if t not in existing]
    if not to_create:
        return
    futures = admin.create_topics(to_create)
    for topic, fut in futures.items():
        try:
            fut.result()
        except Exception as exc:  # noqa: BLE001
            # Topic may already exist due to race
            if "already exists" not in str(exc).lower():
                raise


def make_producer(bootstrap: Optional[str] = None) -> Producer:
    return Producer({"bootstrap.servers": bootstrap or settings.kafka_bootstrap})


def make_consumer(group_id: str, topics: list[str], bootstrap: Optional[str] = None) -> Consumer:
    consumer = Consumer(
        {
            "bootstrap.servers": bootstrap or settings.kafka_bootstrap,
            "group.id": group_id,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": True,
        }
    )
    consumer.subscribe(topics)
    return consumer


def publish(producer: Producer, topic: str, payload: dict[str, Any], key: Optional[str] = None) -> None:
    producer.produce(
        topic,
        key=(key or "").encode("utf-8") if key else None,
        value=json.dumps(payload, default=str).encode("utf-8"),
    )
    producer.poll(0)


def consume_loop(
    consumer: Consumer,
    handler: Callable[[dict[str, Any]], None],
    *,
    poll_timeout: float = 1.0,
) -> None:
    while True:
        msg = consumer.poll(poll_timeout)
        if msg is None:
            continue
        if msg.error():
            raise KafkaException(msg.error())
        payload = json.loads(msg.value().decode("utf-8"))
        handler(payload)
