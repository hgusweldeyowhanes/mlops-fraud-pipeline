"""Online (Redis) + offline (Postgres) feature store."""
from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

import redis
from sqlalchemy import Column, DateTime, Float, Integer, MetaData, String, Table, create_engine, inspect, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Engine

from shared.config import settings
from shared.schemas import FEATURE_COLUMNS, utc_now


metadata = MetaData()

offline_features = Table(
    "offline_features",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("event_id", String(64), nullable=False, unique=True),
    Column("user_id", String(64), index=True, nullable=False),
    Column("label", Integer, nullable=True),
    Column("ts", DateTime(timezone=True), nullable=False),
    *[Column(col, Float, nullable=False) for col in FEATURE_COLUMNS],
)


class FeatureStore:
    def __init__(
        self,
        redis_url: Optional[str] = None,
        postgres_url: Optional[str] = None,
    ) -> None:
        self.redis = redis.Redis.from_url(redis_url or settings.redis_url, decode_responses=True)
        self.engine: Engine = create_engine(postgres_url or settings.postgres_url, future=True)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        # Retry Postgres readiness
        deadline = time.time() + 90
        last = None
        while time.time() < deadline:
            try:
                metadata.create_all(self.engine)
                self._ensure_feature_columns()
                return
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(2)
        raise RuntimeError(f"Postgres not ready: {last}")

    def _ensure_feature_columns(self) -> None:
        inspector = inspect(self.engine)
        if not inspector.has_table("offline_features"):
            return
        existing = {col["name"] for col in inspector.get_columns("offline_features")}
        missing = [col for col in FEATURE_COLUMNS if col not in existing]
        if not missing:
            return
        with self.engine.begin() as conn:
            for col in missing:
                conn.execute(text(f"ALTER TABLE offline_features ADD COLUMN {col} FLOAT NOT NULL DEFAULT 0"))

    def _user_key(self, user_id: str) -> str:
        return f"user:{user_id}:agg"

    def update_user_aggregates(self, user_id: str, amount: float) -> Dict[str, float]:
        key = self._user_key(user_id)
        pipe = self.redis.pipeline()
        now = time.time()
        # Sliding-ish counters via sorted sets of event timestamps
        txn_key = f"{key}:txn_ts"
        amt_key = f"{key}:amt_ts"
        pipe.zadd(txn_key, {str(now): now})
        pipe.zadd(amt_key, {f"{now}:{amount}": now})
        pipe.zremrangebyscore(txn_key, 0, now - 3600)
        pipe.zremrangebyscore(amt_key, 0, now - 86400)
        pipe.zcard(txn_key)
        pipe.execute()
        count_1h = self.redis.zcard(txn_key)
        recent_amts = self.redis.zrangebyscore(amt_key, now - 3600, now)
        sum_1h = 0.0
        for item in recent_amts:
            try:
                sum_1h += float(str(item).split(":", 1)[1])
            except (IndexError, ValueError):
                continue
        day_amts = []
        for item in self.redis.zrangebyscore(amt_key, now - 86400, now):
            try:
                day_amts.append(float(str(item).split(":", 1)[1]))
            except (IndexError, ValueError):
                continue
        avg_24h = sum(day_amts) / len(day_amts) if day_amts else amount
        aggs = {
            "user_txn_count_1h": float(count_1h),
            "user_amount_sum_1h": float(sum_1h),
            "user_avg_amount_24h": float(avg_24h),
        }
        self.redis.hset(key, mapping={k: str(v) for k, v in aggs.items()})
        self.redis.expire(key, 86400)
        return aggs

    def get_user_aggregates(self, user_id: str) -> Dict[str, float]:
        raw = self.redis.hgetall(self._user_key(user_id))
        if not raw:
            return {"user_txn_count_1h": 0.0, "user_amount_sum_1h": 0.0, "user_avg_amount_24h": 0.0}
        return {k: float(v) for k, v in raw.items()}

    def put_online(self, user_id: str, features: Dict[str, float]) -> None:
        self.redis.hset(f"features:{user_id}", mapping={k: str(v) for k, v in features.items()})
        self.redis.expire(f"features:{user_id}", 3600)

    def get_online(self, user_id: str) -> Dict[str, float]:
        raw = self.redis.hgetall(f"features:{user_id}")
        return {k: float(v) for k, v in raw.items()}

    def put_offline(self, event_id: str, user_id: str, features: Dict[str, float], label: Optional[int]) -> None:
        values = {
            "event_id": event_id,
            "user_id": user_id,
            "label": label,
            "ts": utc_now(),
            **{c: float(features[c]) for c in FEATURE_COLUMNS},
        }
        dialect = self.engine.dialect.name
        with self.engine.begin() as conn:
            if dialect == "postgresql":
                stmt = pg_insert(offline_features).values(**values)
                stmt = stmt.on_conflict_do_nothing(index_elements=["event_id"])
                conn.execute(stmt)
            else:
                from sqlalchemy.exc import IntegrityError

                try:
                    conn.execute(offline_features.insert().values(**values))
                except IntegrityError:
                    pass


    def load_training_frame(self, limit: int = 5000) -> List[Dict[str, Any]]:
        cols = ["event_id", "user_id", "label", "ts", *FEATURE_COLUMNS]
        with self.engine.begin() as conn:
            rows = conn.execute(
                select(*[offline_features.c[c] for c in cols])
                .where(offline_features.c.label.is_not(None))
                .order_by(offline_features.c.id.desc())
                .limit(limit)
            ).mappings().all()
        return [dict(r) for r in rows]

    def dump_reference_stats(self, path: str) -> Dict[str, Any]:
        rows = self.load_training_frame(limit=10000)
        stats: Dict[str, Any] = {"n": len(rows), "features": {}}
        for col in FEATURE_COLUMNS:
            vals = [float(r[col]) for r in rows]
            if not vals:
                stats["features"][col] = {"mean": 0.0, "std": 1.0, "hist": [0] * 10}
                continue
            mean = sum(vals) / len(vals)
            var = sum((v - mean) ** 2 for v in vals) / max(1, len(vals))
            lo, hi = min(vals), max(vals)
            if hi <= lo:
                hi = lo + 1.0
            hist = [0] * 10
            for v in vals:
                idx = min(9, int((v - lo) / (hi - lo) * 10))
                hist[idx] += 1
            stats["features"][col] = {"mean": mean, "std": var**0.5 or 1.0, "hist": hist, "lo": lo, "hi": hi}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(stats, fh)
        return stats
