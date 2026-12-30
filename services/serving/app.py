"""Fraud scoring API with shadow mode, policy rules, signed explanations, feedback tracking, and rollback."""
from __future__ import annotations

import json
import os
import random
import shutil
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Deque, Dict, List, Optional

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from shared.config import settings
from shared.decision import decide, risk_tier
from shared.drift import ConceptDriftTracker
from shared.explain import explain_row, generate_reason_codes
from shared.features import build_features, vector_to_row
from shared.metrics import (
    DECISIONS,
    FEEDBACK,
    LIVE_AUC,
    LIVE_BRIER,
    MODEL_VERSION,
    PREDICTIONS,
    RULES_TRIGGERED,
    SCORE_LATENCY,
    SHADOW_AGREEMENT,
    SHADOW_LATENCY,
    SHADOW_SCORE_DIFF,
)
from shared.rules import evaluate_rules
from shared.schemas import (
    BatchScoreRequest,
    BatchScoreResponse,
    FEATURE_COLUMNS,
    FeatureContribution,
    FeedbackRequest,
    FeedbackResponse,
    ReasonCode,
    ScoreRequest,
    ScoreResponse,
    TransactionEvent,
    utc_now,
)

ARTIFACTS = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))

_lock = threading.Lock()
_bundle: Optional[Dict[str, Any]] = None
_meta: Dict[str, Any] = {"version": "unloaded"}
_loaded_mtime: float = 0.0

_shadow_bundle: Optional[Dict[str, Any]] = None
_shadow_mtime: float = 0.0
_shadow_diffs: Deque[float] = deque(maxlen=1000)
_shadow_agreed: int = 0
_shadow_total: int = 0

_online_client: Any = None
_online_init_failed_at: float = 0.0
_feedback_tracker = ConceptDriftTracker(maxlen=500, min_samples=20)
_ref_means: Dict[str, float] = {}
_ref_stds: Dict[str, float] = {}


def _parse_id_set(env_name: str) -> set[str]:
    raw = os.getenv(env_name, "")
    return {item.strip() for item in raw.split(",") if item.strip()}


_ALLOWLIST = _parse_id_set("USER_ALLOWLIST")
_BLOCKLIST = _parse_id_set("USER_BLOCKLIST")


def _require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")


def _load_reference_baselines() -> None:
    global _ref_means, _ref_stds
    ref_path = ARTIFACTS / "reference_stats.json"
    if not ref_path.exists():
        return
    try:
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        feats = ref.get("features") or {}
        _ref_means = {k: float(v.get("mean", 0.0)) for k, v in feats.items()}
        _ref_stds = {k: float(v.get("std", 1.0)) or 1.0 for k, v in feats.items()}
    except Exception:  # noqa: BLE001
        pass


def _load_model(force: bool = False) -> None:
    global _bundle, _meta, _loaded_mtime, _shadow_bundle, _shadow_mtime
    with _lock:
        path = ARTIFACTS / "model.joblib"
        meta_path = ARTIFACTS / "model_meta.json"
        if path.exists():
            mtime = path.stat().st_mtime
            if force or _bundle is None or mtime > _loaded_mtime:
                _bundle = joblib.load(path)
                _loaded_mtime = mtime
                if meta_path.exists():
                    _meta = json.loads(meta_path.read_text(encoding="utf-8"))
                else:
                    _meta = {"version": str(_bundle.get("version", "local"))}
                _load_reference_baselines()
                try:
                    MODEL_VERSION.labels(version=str(_meta.get("version", "local"))).set(1)
                except Exception:  # noqa: BLE001
                    pass

        challenger_path = ARTIFACTS / "challenger.joblib"
        if settings.shadow_enabled and challenger_path.exists():
            s_mtime = challenger_path.stat().st_mtime
            if force or _shadow_bundle is None or s_mtime > _shadow_mtime:
                try:
                    _shadow_bundle = joblib.load(challenger_path)
                    _shadow_mtime = s_mtime
                except Exception:  # noqa: BLE001
                    _shadow_bundle = None
        elif not settings.shadow_enabled:
            _shadow_bundle = None


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    deadline = time.time() + 10
    while time.time() < deadline:
        _load_model(force=True)
        if _bundle is not None:
            break
        time.sleep(0.5)
    yield
    if _online_client is not None:
        try:
            _online_client.close()
        except Exception:  # noqa: BLE001
            pass


app = FastAPI(title="Fraud Serving API", version="3.0.0", lifespan=lifespan)


def _get_online_client() -> Any:
    global _online_client, _online_init_failed_at
    if _online_client is not None:
        return _online_client
    # Avoid retry storms when Redis is unavailable in offline/test mode
    if _online_init_failed_at and (time.monotonic() - _online_init_failed_at) < 30.0:
        return None
    try:
        from shared.feature_store import OnlineFeatureClient

        _online_client = OnlineFeatureClient()
        return _online_client
    except Exception:  # noqa: BLE001
        _online_init_failed_at = time.monotonic()
        return None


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
    client = _get_online_client()
    if client is not None:
        try:
            aggs = client.get_user_aggregates(req.user_id)
            txn_1h = aggs.get("user_txn_count_1h", 0.0)
            amt_1h = aggs.get("user_amount_sum_1h", 0.0)
            avg_24 = aggs.get("user_avg_amount_24h", 0.0)
        except Exception:  # noqa: BLE001
            pass

    fv = build_features(
        event,
        user_txn_count_1h=txn_1h,
        user_amount_sum_1h=amt_1h,
        user_avg_amount_24h=avg_24 or req.amount,
    )
    return vector_to_row(fv)


def _run_shadow(row: Dict[str, float], champ_score: float, champ_decision: str, champ_version: str) -> tuple[Optional[float], Optional[str]]:
    global _shadow_agreed, _shadow_total
    if not settings.shadow_enabled or _shadow_bundle is None:
        return None, None
    shadow_version = str(_shadow_bundle.get("version", "challenger"))
    if shadow_version == champ_version:
        return None, None
    if settings.shadow_sample_rate < 1.0 and random.random() > settings.shadow_sample_rate:
        return None, None
    try:
        t0 = time.perf_counter()
        s_model = _shadow_bundle["model"]
        s_features = list(_shadow_bundle.get("features") or FEATURE_COLUMNS)
        s_threshold = float(_shadow_bundle.get("threshold", 0.5))
        X_s = pd.DataFrame([[row[c] for c in s_features]], columns=s_features)
        s_score = float(s_model.predict_proba(X_s)[0, 1])
        s_decision = decide(s_score, threshold=s_threshold)
        SHADOW_LATENCY.observe(time.perf_counter() - t0)
        diff = abs(s_score - champ_score)
        _shadow_diffs.append(diff)
        _shadow_total += 1
        agreed = s_decision == champ_decision
        if agreed:
            _shadow_agreed += 1
        SHADOW_SCORE_DIFF.observe(diff)
        SHADOW_AGREEMENT.labels(agreed=str(agreed).lower()).inc()
        return s_score, shadow_version
    except Exception:  # noqa: BLE001
        return None, None


def _build_response(
    req: ScoreRequest,
    row: Dict[str, float],
    ml_score: float,
    version: str,
    threshold: float,
    request_id: str,
    t0: float,
    explanations: List[FeatureContribution],
) -> ScoreResponse:
    rule_res = evaluate_rules(
        req.user_id,
        row,
        ml_score,
        allowlist=_ALLOWLIST,
        blocklist=_BLOCKLIST,
    )
    for r_name in rule_res.triggered_rules:
        RULES_TRIGGERED.labels(rule=r_name).inc()

    effective = rule_res.effective_score
    decision = rule_res.decision_override or decide(effective, threshold=threshold)
    tier = "critical" if rule_res.decision_override == "block" else risk_tier(effective, threshold=threshold)
    is_fraud = decision == "block" or (rule_res.decision_override is None and effective >= threshold)
    reason_codes = [ReasonCode(**rc) for rc in generate_reason_codes(row, rule_res.triggered_rules)]

    shadow_score, shadow_version = _run_shadow(row, ml_score, decision, version)

    PREDICTIONS.labels(label=str(int(is_fraud))).inc()
    DECISIONS.labels(decision=decision).inc()
    latency = (time.perf_counter() - t0) * 1000.0
    SCORE_LATENCY.observe(latency / 1000.0)

    if settings.prediction_log_enabled and ARTIFACTS.exists():
        try:
            log_path = ARTIFACTS / "predictions.jsonl"
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "request_id": request_id,
                            "user_id": req.user_id,
                            "ml_score": round(ml_score, 6),
                            "score": round(effective, 6),
                            "decision": decision,
                            "risk_tier": tier,
                            "triggered_rules": rule_res.triggered_rules,
                            "model_version": version,
                            "shadow_score": round(shadow_score, 6) if shadow_score is not None else None,
                            "ts": utc_now().isoformat(),
                        }
                    )
                    + "\n"
                )
        except Exception:  # noqa: BLE001
            pass

    return ScoreResponse(
        user_id=req.user_id,
        score=effective,
        ml_score=ml_score,
        rule_score=rule_res.rule_score,
        risk_tier=tier,
        is_fraud=is_fraud,
        model_version=version,
        features=row,
        latency_ms=latency,
        request_id=request_id,
        decision=decision,
        threshold=threshold,
        explanations=explanations,
        reason_codes=reason_codes,
        triggered_rules=rule_res.triggered_rules,
        shadow_score=shadow_score,
        shadow_model_version=shadow_version,
    )


def _score_one(req: ScoreRequest) -> ScoreResponse:
    t0 = time.perf_counter()
    _load_model()
    request_id = req.request_id or str(uuid.uuid4())
    row = _feature_row(req)
    explanations: List[FeatureContribution] = []

    if _bundle is None:
        ml_score = _heuristic_score(req)
        version = "heuristic"
        threshold = 0.5
    else:
        model = _bundle["model"]
        features = list(_bundle.get("features") or FEATURE_COLUMNS)
        threshold = float(_bundle.get("threshold", _meta.get("threshold", 0.5)))
        missing = [c for c in features if c not in row]
        if missing:
            raise HTTPException(status_code=500, detail=f"feature mismatch: {missing}")
        X = pd.DataFrame([[row[c] for c in features]], columns=features)
        ml_score = float(model.predict_proba(X)[0, 1])
        version = str(_meta.get("version", _bundle.get("version", "local")))
        b_means = _bundle.get("baseline_means") or _ref_means or None
        b_stds = _bundle.get("baseline_stds") or _ref_stds or None
        explanations = [
            FeatureContribution(**item)
            for item in explain_row(model, features, row, baseline_means=b_means, baseline_stds=b_stds)
        ]

    return _build_response(req, row, ml_score, version, threshold, request_id, t0, explanations)


@app.get("/health")
def health() -> Dict[str, Any]:
    _load_model()
    return {
        "status": "ok" if _bundle else "warming",
        "model_version": _meta.get("version", "unloaded"),
        "model_type": _meta.get("model_type"),
        "threshold": _meta.get("threshold", (_bundle or {}).get("threshold")),
        "shadow_loaded": _shadow_bundle is not None,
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
        "cost_threshold": (_bundle or {}).get("cost_threshold", _meta.get("cost_threshold")),
    }


@app.get("/v1/model/metrics")
def model_metrics() -> Dict[str, Any]:
    _load_model()
    return {
        "version": _meta.get("version"),
        "model_type": _meta.get("model_type"),
        "metrics": _meta.get("metrics", {}),
        "comparison": _meta.get("comparison", {}),
        "slice_metrics": _meta.get("slice_metrics", {}),
        "calibration_bins": _meta.get("calibration_bins", []),
        "feature_importances": _meta.get("feature_importances", {}),
        "champion": _meta.get("champion", {}),
    }


@app.get("/v1/history")
def model_history() -> Dict[str, Any]:
    path = ARTIFACTS / "history.jsonl"
    if not path.exists():
        return {"count": 0, "events": []}
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {"count": len(events), "events": events[-50:]}


@app.get("/v1/shadow/stats")
def shadow_stats() -> Dict[str, Any]:
    diffs = list(_shadow_diffs)
    return {
        "enabled": settings.shadow_enabled,
        "challenger_loaded": _shadow_bundle is not None,
        "challenger_version": (_shadow_bundle or {}).get("version"),
        "count": _shadow_total,
        "agreement_rate": float(_shadow_agreed / _shadow_total) if _shadow_total else None,
        "mean_abs_diff": float(sum(diffs) / len(diffs)) if diffs else None,
        "max_abs_diff": float(max(diffs)) if diffs else None,
    }


@app.post("/v1/score", response_model=ScoreResponse, dependencies=[Depends(_require_api_key)])
def score(req: ScoreRequest, response: Response) -> ScoreResponse:
    res = _score_one(req)
    response.headers["X-Request-ID"] = res.request_id
    return res


@app.post("/v1/score/batch", response_model=BatchScoreResponse, dependencies=[Depends(_require_api_key)])
def score_batch(body: BatchScoreRequest) -> BatchScoreResponse:
    t0 = time.perf_counter()
    _load_model()
    rows = [_feature_row(item) for item in body.items]
    req_ids = [item.request_id or str(uuid.uuid4()) for item in body.items]

    if _bundle is None:
        scores = [_heuristic_score(item) for item in body.items]
        version = "heuristic"
        threshold = 0.5
        all_explanations: List[List[FeatureContribution]] = [[] for _ in body.items]
    else:
        model = _bundle["model"]
        features = list(_bundle.get("features") or FEATURE_COLUMNS)
        threshold = float(_bundle.get("threshold", _meta.get("threshold", 0.5)))
        X_batch = pd.DataFrame([[r[c] for c in features] for r in rows], columns=features)
        scores = [float(p) for p in model.predict_proba(X_batch)[:, 1]]
        version = str(_meta.get("version", _bundle.get("version", "local")))
        b_means = _bundle.get("baseline_means") or _ref_means or None
        b_stds = _bundle.get("baseline_stds") or _ref_stds or None
        all_explanations = [
            [
                FeatureContribution(**e)
                for e in explain_row(model, features, r, baseline_means=b_means, baseline_stds=b_stds)
            ]
            for r in rows
        ]

    results = [
        _build_response(item, row, ml_s, version, threshold, rid, t0, expl)
        for item, row, ml_s, rid, expl in zip(body.items, rows, scores, req_ids, all_explanations)
    ]
    return BatchScoreResponse(count=len(results), results=results)


@app.post("/v1/feedback", response_model=FeedbackResponse, dependencies=[Depends(_require_api_key)])
def feedback(body: FeedbackRequest) -> FeedbackResponse:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    path = ARTIFACTS / "feedback.jsonl"
    record = body.model_dump()
    record["received_at"] = utc_now().isoformat()
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    FEEDBACK.labels(label=str(body.is_fraud)).inc()

    if body.score is not None:
        _feedback_tracker.add(body.is_fraud, body.score)
        live = _feedback_tracker.metrics(threshold=float((_bundle or {}).get("threshold", 0.5)))
        if live["ready"]:
            if live["auc"] is not None:
                LIVE_AUC.set(live["auc"])
            if live["brier"] is not None:
                LIVE_BRIER.set(live["brier"])

    if settings.publish_feedback_to_kafka:
        try:
            from shared.kafka_io import make_producer, publish

            producer = make_producer()
            publish(producer, settings.topic_feedback, record, key=body.event_id)
            producer.flush(1)
        except Exception:  # noqa: BLE001
            pass

    stored = sum(1 for line in path.open("r", encoding="utf-8") if line.strip())
    return FeedbackResponse(status="stored", event_id=body.event_id, stored=stored)


@app.get("/v1/rules")
def rules_info() -> Dict[str, Any]:
    return {
        "rules": [
            "BLOCKLIST_USER",
            "ALLOWLIST_USER",
            "EXTREME_VELOCITY_BURST",
            "HIGH_VELOCITY_ELEVATED_RISK",
            "HIGH_AMOUNT_HIGH_RISK_DEVICE",
            "ANOMALOUS_SPEND_SPIKE",
            "HIGH_RISK_NIGHT_COMBO",
        ],
        "allowlist_count": len(_ALLOWLIST),
        "blocklist_count": len(_BLOCKLIST),
        "review_threshold": settings.review_threshold,
        "block_threshold": settings.block_threshold,
    }


@app.get("/v1/feedback/stats")
def feedback_stats() -> Dict[str, Any]:
    path = ARTIFACTS / "feedback.jsonl"
    if not path.exists():
        return {"count": 0, "fraud": 0, "legit": 0, "live_metrics": _feedback_tracker.metrics()}
    fraud = legit = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if int(row.get("is_fraud", 0)) == 1:
            fraud += 1
        else:
            legit += 1
    threshold = float((_bundle or {}).get("threshold", 0.5))
    return {
        "count": fraud + legit,
        "fraud": fraud,
        "legit": legit,
        "live_metrics": _feedback_tracker.metrics(threshold=threshold),
    }


@app.post("/v1/reload", dependencies=[Depends(_require_api_key)])
def reload_model() -> Dict[str, Any]:
    _load_model(force=True)
    return {
        "status": "reloaded",
        "model_version": _meta.get("version"),
        "shadow_version": (_shadow_bundle or {}).get("version"),
    }


@app.post("/v1/rollback", dependencies=[Depends(_require_api_key)])
def rollback() -> Dict[str, Any]:
    prev_path = ARTIFACTS / "model_prev.joblib"
    model_path = ARTIFACTS / "model.joblib"
    meta_path = ARTIFACTS / "model_meta.json"
    if not prev_path.exists():
        raise HTTPException(status_code=404, detail="no previous champion model available")
    tmp_swap = ARTIFACTS / "model_rollback.tmp"
    shutil.copy2(prev_path, tmp_swap)
    os.replace(tmp_swap, model_path)
    bundle = joblib.load(model_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    old_version = meta.get("version")
    new_version = str(bundle.get("version", "rollback"))
    meta["rolled_back_from"] = old_version
    meta["version"] = new_version
    meta["model_type"] = bundle.get("model_type", meta.get("model_type"))
    meta["threshold"] = float(bundle.get("threshold", meta.get("threshold", 0.5)))
    meta["rolled_back_at"] = time.time()
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with (ARTIFACTS / "history.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"action": "rollback", "from": old_version, "to": new_version, "ts": time.time()}) + "\n")
    _load_model(force=True)
    return {"status": "rolled_back", "from_version": old_version, "model_version": new_version}
