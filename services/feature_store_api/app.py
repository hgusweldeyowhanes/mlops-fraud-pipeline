"""HTTP feature-store API for online lookups and offline dumps."""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from shared.feature_store import FeatureStore
from shared.metrics import serve_metrics

app = FastAPI(title="Feature Store", version="1.0.0")
store: Optional[FeatureStore] = None


class FeatureWrite(BaseModel):
    event_id: str
    user_id: str
    features: Dict[str, float]
    label: Optional[int] = None


@app.on_event("startup")
def startup() -> None:
    global store
    metrics_port = int(os.getenv("METRICS_PORT", "9103"))
    serve_metrics(metrics_port)
    store = FeatureStore()


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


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
