import json
from pathlib import Path

import joblib
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
import numpy as np

from shared.schemas import FEATURE_COLUMNS
from services.serving import app as serving_mod


def test_score_endpoint_with_model(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    serving_mod.ARTIFACTS = Path(tmp_path)

    X = np.random.randn(100, len(FEATURE_COLUMNS))
    y = (X[:, 0] + X[:, 2] > 0).astype(int)
    model = LogisticRegression(max_iter=200).fit(X, y)
    joblib.dump({"model": model, "features": FEATURE_COLUMNS, "threshold": 0.5}, tmp_path / "model.joblib")
    (tmp_path / "model_meta.json").write_text(json.dumps({"version": "test", "model_type": "logreg"}))

    serving_mod._bundle = None
    serving_mod._load_model(force=True)
    client = TestClient(serving_mod.app)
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
    assert client.get("/health").json()["status"] == "ok"
