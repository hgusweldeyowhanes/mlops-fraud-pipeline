import json
from pathlib import Path

import joblib
import numpy as np
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from services.serving import app as serving_mod
from shared.schemas import FEATURE_COLUMNS


def _client_with_model(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    serving_mod.ARTIFACTS = Path(tmp_path)

    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, len(FEATURE_COLUMNS)))
    y = (X[:, 0] + X[:, 2] > 0).astype(int)
    model = LogisticRegression(max_iter=200).fit(X, y)
    joblib.dump({"model": model, "features": FEATURE_COLUMNS, "threshold": 0.5}, tmp_path / "model.joblib")
    (tmp_path / "model_meta.json").write_text(json.dumps({"version": "test", "model_type": "logreg", "threshold": 0.5}))
    (tmp_path / "model_card.json").write_text(json.dumps({"name": "fraud_classifier", "version": "test"}))

    serving_mod._bundle = None
    serving_mod._load_model(force=True)
    return TestClient(serving_mod.app)


def test_score_endpoint_with_model(tmp_path, monkeypatch):
    client = _client_with_model(tmp_path, monkeypatch)
    resp = client.post(
        "/v1/score",
        json={
            "user_id": "u-1",
            "amount": 50,
            "merchant_category": "grocery",
            "country": "US",
            "device_risk": 0.1,
            "hour": 12,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "score" in body
    assert body["model_version"] == "test"
    assert body["decision"] in {"allow", "review", "block"}
    assert body["request_id"]
    assert len(body["explanations"]) >= 1
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/ready").status_code == 200
    assert client.get("/v1/model").json()["loaded"] is True


def test_batch_score_and_feedback(tmp_path, monkeypatch):
    client = _client_with_model(tmp_path, monkeypatch)
    batch = client.post(
        "/v1/score/batch",
        json={
            "items": [
                {"user_id": "u-1", "amount": 20, "merchant_category": "grocery", "country": "US", "device_risk": 0.1, "hour": 10},
                {"user_id": "u-2", "amount": 980, "merchant_category": "electronics", "country": "NG", "device_risk": 0.9, "hour": 2},
            ]
        },
    )
    assert batch.status_code == 200
    assert batch.json()["count"] == 2

    fb = client.post("/v1/feedback", json={"event_id": "e-9", "user_id": "u-2", "is_fraud": 1, "score": 0.91})
    assert fb.status_code == 200
    stats = client.get("/v1/feedback/stats").json()
    assert stats["count"] == 1
    assert stats["fraud"] == 1


def test_score_rejects_invalid_amount(tmp_path, monkeypatch):
    client = _client_with_model(tmp_path, monkeypatch)
    resp = client.post("/v1/score", json={"user_id": "u-1", "amount": 0, "device_risk": 0.1})
    assert resp.status_code == 422


def test_shadow_mode_reason_codes_and_rollback(tmp_path, monkeypatch):
    client = _client_with_model(tmp_path, monkeypatch)
    rng = np.random.default_rng(9)
    X = rng.normal(size=(120, len(FEATURE_COLUMNS)))
    y = (X[:, 0] - X[:, 1] > 0).astype(int)
    alt = LogisticRegression(max_iter=200).fit(X, y)
    joblib.dump({"model": alt, "features": FEATURE_COLUMNS, "threshold": 0.5, "version": "chal-2"}, tmp_path / "challenger.joblib")
    joblib.dump({"model": alt, "features": FEATURE_COLUMNS, "threshold": 0.5, "version": "prev-0"}, tmp_path / "model_prev.joblib")
    serving_mod._load_model(force=True)

    resp = client.post(
        "/v1/score",
        json={
            "user_id": "u-77",
            "amount": 1600,
            "merchant_category": "electronics",
            "country": "NG",
            "device_risk": 0.92,
            "hour": 2,
        },
    )
    assert resp.status_code == 200
    assert resp.headers.get("X-Request-ID")
    body = resp.json()
    assert body["decision"] == "block"
    assert body["risk_tier"] == "critical"
    assert "HIGH_AMOUNT_HIGH_RISK_DEVICE" in body["triggered_rules"]
    assert body["reason_codes"]
    assert body["shadow_model_version"] == "chal-2"
    assert body["shadow_score"] is not None

    shadow = client.get("/v1/shadow/stats").json()
    assert shadow["challenger_loaded"] is True
    assert shadow["count"] >= 1

    rb = client.post("/v1/rollback")
    assert rb.status_code == 200
    assert rb.json()["model_version"] == "prev-0"
    hist = client.get("/v1/history").json()
    assert hist["count"] >= 1
