"""Online (Redis) + offline (Postgres) feature store."""
from __future__ import annotations

import json
import time
import uuid
from typing import Any, Dict, List, Optional

import redis
from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    inspect,
    select,
    text,
    update,
)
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


class OnlineFeatureClient:
    """Fast, Redis-only online feature reader for hot scoring paths (never touches Postgres)."""

    def __init__(self, redis_url: Optional[str] = None, socket_timeout: float | None = None) -> None:
        timeout = socket_timeout if socket_timeout is not None else settings.online_redis_timeout_sec
        self.redis = redis.Redis.from_url(
            redis_url or settings.redis_url,
            decode_responses=True,
            socket_timeout=timeout,
            socket_connect_timeout=timeout,
            retry_on_timeout=False,
        )

    def _user_key(self, user_id: str) -> str:
        return f"user:{user_id}:agg"

    def get_user_aggregates(self, user_id: str) -> Dict[str, float]:
        raw = self.redis.hgetall(self._user_key(user_id))
        if not raw:
            return {"user_txn_count_1h": 0.0, "user_amount_sum_1h": 0.0, "user_avg_amount_24h": 0.0}
        return {k: float(v) for k, v in raw.items()}

    def get_online(self, user_id: str) -> Dict[str, float]:
        raw = self.redis.hgetall(f"features:{user_id}")
        return {k: float(v) for k, v in raw.items()}

    def close(self) -> None:
        try:
            self.redis.close()
        except Exception:  # noqa: BLE001
            pass


class FeatureStore:
    def __init__(
        self,
        redis_url: Optional[str] = None,
        postgres_url: Optional[str] = None,
        *,
        init_schema: bool = True,
        redis_timeout: float = 1.0,
    ) -> None:
        self.redis = redis.Redis.from_url(
            redis_url or settings.redis_url,
            decode_responses=True,
            socket_timeout=redis_timeout,
            socket_connect_timeout=redis_timeout,
        )
        self.engine: Engine = create_engine(postgres_url or settings.postgres_url, future=True, pool_pre_ping=True)
        if init_schema:
            self._ensure_schema()

    def _ensure_schema(self) -> None:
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

    def update_user_aggregates(
        self,
        user_id: str,
        amount: float,
        *,
        event_id: Optional[str] = None,
    ) -> Dict[str, float]:
        key = self._user_key(user_id)
        pipe = self.redis.pipeline()
        now = time.time()
        member_id = event_id or f"{now}:{uuid.uuid4().hex[:8]}"
        txn_key = f"{key}:txn_ts"
        amt_key = f"{key}:amt_ts"
        # Use unique member_id to prevent silent overwrites when events share a timestamp
        pipe.zadd(txn_key, {member_id: now})
        pipe.zadd(amt_key, {f"{member_id}:{amount}": now})
        pipe.zremrangebyscore(txn_key, 0, now - 3600)
        pipe.zremrangebyscore(amt_key, 0, now - 86400)
        pipe.zcard(txn_key)
        pipe.zrangebyscore(amt_key, now - 3600, now)
        pipe.zrangebyscore(amt_key, now - 86400, now)
        results = pipe.execute()

        count_1h = results[4]
        recent_amts = results[5]
        day_raw = results[6]

        sum_1h = 0.0
        for item in recent_amts:
            try:
                sum_1h += float(str(item).rsplit(":", 1)[1])
            except (IndexError, ValueError):
                continue

        day_amts: List[float] = []
        for item in day_raw:
            try:
                day_amts.append(float(str(item).rsplit(":", 1)[1]))
            except (IndexError, ValueError):
                continue

        avg_24h = sum(day_amts) / len(day_amts) if day_amts else amount
        aggs = {
            "user_txn_count_1h": float(count_1h),
            "user_amount_sum_1h": float(sum_1h),
            "user_avg_amount_24h": float(avg_24h),
        }
        pipe = self.redis.pipeline()
        pipe.hset(key, mapping={k: str(v) for k, v in aggs.items()})
        pipe.expire(key, 86400)
        pipe.expire(txn_key, 7200)
        pipe.expire(amt_key, 86400)
        pipe.execute()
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

    def update_label(self, event_id: str, label: int) -> int:
        """Write an analyst/chargeback label back to the offline store for retraining."""
        with self.engine.begin() as conn:
            res = conn.execute(
                update(offline_features)
                .where(offline_features.c.event_id == event_id)
                .values(label=int(label))
            )
            return int(res.rowcount or 0)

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
                stats["features"][col] = {"mean": 0.0, "std": 1.0, "hist": [0] * 10, "lo": 0.0, "hi": 1.0}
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
