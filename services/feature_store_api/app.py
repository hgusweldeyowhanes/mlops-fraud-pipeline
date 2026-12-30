"""HTTP feature-store API for online lookups, offline writes, label feedback, and reference stats."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import text

from shared.feature_store import FeatureStore
from shared.metrics import serve_metrics

store: Optional[FeatureStore] = None


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    global store
    metrics_port = int(os.getenv("METRICS_PORT", "9103"))
    serve_metrics(metrics_port)
    store = FeatureStore()
    yield


app = FastAPI(title="Feature Store", version="2.0.0", lifespan=lifespan)


class FeatureWrite(BaseModel):
    event_id: str
    user_id: str
    features: Dict[str, float]
    label: Optional[int] = None


class LabelUpdate(BaseModel):
    label: int = Field(ge=0, le=1)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
def ready() -> Dict[str, Any]:
    if store is None:
        raise HTTPException(status_code=503, detail="feature store not initialized")
    redis_ok = postgres_ok = False
    try:
        redis_ok = bool(store.redis.ping())
    except Exception:  # noqa: BLE001
        pass
    try:
        with store.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            postgres_ok = True
    except Exception:  # noqa: BLE001
        pass
    if not (redis_ok and postgres_ok):
        raise HTTPException(status_code=503, detail={"redis": redis_ok, "postgres": postgres_ok})
    return {"status": "ready", "redis": redis_ok, "postgres": postgres_ok}


@app.get("/v1/online/{user_id}")
def get_online(user_id: str) -> Dict[str, Any]:
    assert store is not None
    feats = store.get_online(user_id)
    aggs = store.get_user_aggregates(user_id)
    return {"user_id": user_id, "features": feats, "aggregates": aggs}


@app.post("/v1/offline")
def put_offline(body: FeatureWrite) -> Dict[str, str]:
    assert store is not None
    store.put_offline(body.event_id, body.user_id, body.features, body.label)
    store.put_online(body.user_id, body.features)
    return {"status": "stored"}


@app.post("/v1/labels/{event_id}")
def update_label(event_id: str, body: LabelUpdate) -> Dict[str, Any]:
    assert store is not None
    updated = store.update_label(event_id, body.label)
    if updated == 0:
        raise HTTPException(status_code=404, detail="event_id not found in offline_features")
    return {"status": "updated", "event_id": event_id, "label": body.label, "rows": updated}


@app.get("/v1/training-sample")
def training_sample(limit: int = 100) -> Dict[str, Any]:
    assert store is not None
    rows = store.load_training_frame(limit=limit)
    return {"count": len(rows), "rows": rows}


@app.post("/v1/reference-stats")
def reference_stats(path: str = "/artifacts/reference_stats.json") -> Dict[str, Any]:
    assert store is not None
    try:
        stats = store.dump_reference_stats(path)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"path": path, "n": stats.get("n", 0)}
