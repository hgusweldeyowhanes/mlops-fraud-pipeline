"""Fraud scoring API with explanations, decisions, feedback, and hot reload."""
from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from shared.decision import decide
from shared.explain import explain_row
from shared.features import build_features, vector_to_row
from shared.metrics import DECISIONS, FEEDBACK, MODEL_VERSION, PREDICTIONS, SCORE_LATENCY
from shared.schemas import (
    BatchScoreRequest,
    BatchScoreResponse,
    FEATURE_COLUMNS,
    FeatureContribution,
    FeedbackRequest,
    FeedbackResponse,
    ScoreRequest,
    ScoreResponse,
    TransactionEvent,
    utc_now,
)

ARTIFACTS = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))
app = FastAPI(title="Fraud Serving API", version="2.0.0")

_bundle: Optional[Dict[str, Any]] = None
_meta: Dict[str, Any] = {"version": "unloaded"}
_loaded_mtime: float = 0.0


def _load_model(force: bool = False) -> None:
    global _bundle, _meta, _loaded_mtime
    path = ARTIFACTS / "model.joblib"
    meta_path = ARTIFACTS / "model_meta.json"
    if not path.exists():
        return
    mtime = path.stat().st_mtime
    if not force and _bundle is not None and mtime <= _loaded_mtime:
        return
    _bundle = joblib.load(path)
    _loaded_mtime = mtime
    if meta_path.exists():
        _meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        _meta = {"version": "local"}
    MODEL_VERSION.labels(version=str(_meta.get("version", "local"))).set(1)


def _heuristic_score(req: ScoreRequest) -> float:
    s = 0.0
    if req.amount > 750:
        s += 0.4
    if req.device_risk > 0.7:
        s += 0.4
    if req.country.upper() in {"NG", "RU", "CN", "BR", "PK"}:
        s += 0.2
    return min(1.0, s)


def _feature_row(req: ScoreRequest) -> Dict[str, float]:
    hour = req.hour if req.hour is not None else utc_now().hour
    event = TransactionEvent(
        event_id=req.request_id or "api",
        user_id=req.user_id,
        amount=req.amount,
        merchant_category=req.merchant_category,
        country=req.country,
        device_risk=req.device_risk,
        hour=hour,
    )
    txn_1h = amt_1h = avg_24 = 0.0
    try:
        from shared.feature_store import FeatureStore

        store = FeatureStore()
        aggs = store.get_user_aggregates(req.user_id)
        txn_1h = aggs.get("user_txn_count_1h", 0.0)
        amt_1h = aggs.get("user_amount_sum_1h", 0.0)
        avg_24 = aggs.get("user_avg_amount_24h", 0.0)
        online = store.get_online(req.user_id)
        if online and all(col in online for col in FEATURE_COLUMNS):
            # Prefer freshly computed request features; keep online velocity.
            pass
    except Exception:  # noqa: BLE001
        pass

    fv = build_features(
        event,
        user_txn_count_1h=txn_1h,
        user_amount_sum_1h=amt_1h,
        user_avg_amount_24h=avg_24 or req.amount,
    )
    return vector_to_row(fv)


def _score_one(req: ScoreRequest) -> ScoreResponse:
    t0 = time.perf_counter()
    _load_model()
    request_id = req.request_id or str(uuid.uuid4())
    row = _feature_row(req)
    explanations: List[FeatureContribution] = []

    if _bundle is None:
        score_val = _heuristic_score(req)
        version = "heuristic"
        threshold = 0.5
    else:
        import pandas as pd

        model = _bundle["model"]
        features = list(_bundle.get("features") or FEATURE_COLUMNS)
        threshold = float(_bundle.get("threshold", _meta.get("threshold", 0.5)))
        missing = [c for c in features if c not in row]
        if missing:
            raise HTTPException(status_code=500, detail=f"feature mismatch: {missing}")
        X = pd.DataFrame([[row[c] for c in features]], columns=features)
        score_val = float(model.predict_proba(X)[0, 1])
        version = str(_meta.get("version", "local"))
        explanations = [FeatureContribution(**item) for item in explain_row(model, features, row)]

    is_fraud = score_val >= threshold
    decision = decide(score_val, threshold=threshold)
    PREDICTIONS.labels(label=str(int(is_fraud))).inc()
    DECISIONS.labels(decision=decision).inc()
    latency = (time.perf_counter() - t0) * 1000
    SCORE_LATENCY.observe(latency / 1000.0)
    return ScoreResponse(
        user_id=req.user_id,
        score=score_val,
        is_fraud=is_fraud,
        model_version=version,
        features=row,
        latency_ms=latency,
        request_id=request_id,
        decision=decision,
        threshold=threshold,
        explanations=explanations,
    )


@app.on_event("startup")
def startup() -> None:
    deadline = time.time() + 60
    while time.time() < deadline:
        _load_model(force=True)
        if _bundle is not None:
            break
        time.sleep(2)


@app.get("/health")
def health() -> Dict[str, Any]:
    _load_model()
    return {
        "status": "ok" if _bundle else "warming",
        "model_version": _meta.get("version", "unloaded"),
        "model_type": _meta.get("model_type"),
        "threshold": _meta.get("threshold", (_bundle or {}).get("threshold")),
    }


@app.get("/ready")
def ready() -> Dict[str, Any]:
    _load_model()
    if _bundle is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {"status": "ready", "model_version": _meta.get("version", "local")}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/v1/model")
def model_info() -> Dict[str, Any]:
    _load_model()
    card_path = ARTIFACTS / "model_card.json"
    card = json.loads(card_path.read_text(encoding="utf-8")) if card_path.exists() else {}
    return {
        "loaded": _bundle is not None,
        "meta": _meta,
        "card": card,
        "features": (_bundle or {}).get("features", FEATURE_COLUMNS),
        "threshold": (_bundle or {}).get("threshold", _meta.get("threshold", 0.5)),
    }


@app.post("/v1/score", response_model=ScoreResponse)
def score(req: ScoreRequest) -> ScoreResponse:
    return _score_one(req)


@app.post("/v1/score/batch", response_model=BatchScoreResponse)
def score_batch(body: BatchScoreRequest) -> BatchScoreResponse:
    results = [_score_one(item) for item in body.items]
    return BatchScoreResponse(count=len(results), results=results)


@app.post("/v1/feedback", response_model=FeedbackResponse)
def feedback(body: FeedbackRequest) -> FeedbackResponse:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    path = ARTIFACTS / "feedback.jsonl"
    record = body.model_dump()
    record["received_at"] = utc_now().isoformat()
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    FEEDBACK.labels(label=str(body.is_fraud)).inc()
    stored = sum(1 for _ in path.open("r", encoding="utf-8"))
    return FeedbackResponse(status="stored", event_id=body.event_id, stored=stored)


@app.get("/v1/feedback/stats")
def feedback_stats() -> Dict[str, Any]:
    path = ARTIFACTS / "feedback.jsonl"
    if not path.exists():
        return {"count": 0, "fraud": 0, "legit": 0}
    fraud = legit = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if int(row.get("is_fraud", 0)) == 1:
            fraud += 1
        else:
            legit += 1
    return {"count": fraud + legit, "fraud": fraud, "legit": legit}


@app.post("/v1/reload")
def reload_model() -> Dict[str, Any]:
    _load_model(force=True)
    return {"status": "reloaded", "model_version": _meta.get("version")}
