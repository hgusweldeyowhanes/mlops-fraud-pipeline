import numpy as np
import pandas as pd

from shared.circuit_breaker import CircuitBreaker
from shared.decision import decide, risk_tier
from shared.drift import ConceptDriftTracker, evaluate_feature_drift, js_divergence, psi_severity
from shared.evaluation import (
    calibration_bins,
    compute_metrics,
    evaluate_promotion,
    expected_calibration_error,
    optimize_threshold_cost,
    precision_at_k,
    recall_at_fpr,
    slice_metrics,
)
from shared.explain import generate_reason_codes
from shared.rules import evaluate_rules


def test_rules_block_and_allowlist():
    row = {
        "amount": 1800.0,
        "device_risk": 0.92,
        "country_high_risk": 1.0,
        "night_txn": 1.0,
        "user_txn_count_1h": 14.0,
        "amount_to_avg_ratio": 10.0,
        "merchant_risk": 0.75,
    }
    res = evaluate_rules("u-99", row, 0.25)
    assert res.decision_override == "block"
    assert res.effective_score >= 0.85
    assert "EXTREME_VELOCITY_BURST" in res.triggered_rules
    assert "HIGH_AMOUNT_HIGH_RISK_DEVICE" in res.triggered_rules

    allow = evaluate_rules("vip-1", row, 0.95, allowlist={"vip-1"})
    assert allow.decision_override == "allow"
    assert allow.effective_score <= 0.10

    blk = evaluate_rules("bad-1", {"amount": 10.0}, 0.01, blocklist={"bad-1"})
    assert blk.decision_override == "block"
    assert blk.effective_score == 1.0


def test_reason_codes_ordered_by_severity():
    row = {
        "amount": 1600.0,
        "device_risk": 0.9,
        "country_high_risk": 1.0,
        "user_txn_count_1h": 13.0,
        "amount_to_avg_ratio": 9.0,
        "night_txn": 1.0,
        "merchant_risk": 0.75,
    }
    codes = generate_reason_codes(row, triggered_rules=["EXTREME_VELOCITY_BURST"])
    assert codes
    assert codes[0]["severity"] == "high"
    names = {c["code"] for c in codes}
    assert "VELOCITY_SPIKE" in names
    assert "HIGH_DEVICE_RISK" in names


def test_risk_tier_and_decide():
    assert decide(0.1) == "allow"
    assert risk_tier(0.1) == "low"
    assert risk_tier(0.45) == "medium"
    assert risk_tier(0.75) == "high"
    assert risk_tier(0.92) == "critical"


def test_js_divergence_and_single_feature_drift():
    same = [20, 20, 20, 20, 20, 20, 20, 20, 20, 20]
    assert js_divergence(same, same) < 1e-4
    assert psi_severity(0.05) == "none"
    assert psi_severity(0.15) == "moderate"
    assert psi_severity(0.35) == "severe"

    ref = {
        "a": {"hist": [50, 30, 10, 5, 5, 0, 0, 0, 0, 0], "lo": 0.0, "hi": 10.0},
        "b": {"hist": [10] * 10, "lo": 0.0, "hi": 10.0},
    }
    # Feature "a" shifts dramatically while "b" stays stable
    buffers = {
        "a": [9.5] * 100,
        "b": [float(i % 10) for i in range(100)],
    }
    report = evaluate_feature_drift(ref, buffers, ["a", "b"], psi_max_threshold=0.30, min_drifted_features=2)
    assert report["drifted"] is True
    assert "a" in report["drifted_features"]
    assert report["max_psi"] > 0.30
    assert "single_feature_psi_drift" in report["reasons"]


def test_concept_drift_tracker():
    tracker = ConceptDriftTracker(maxlen=200, min_samples=20)
    for _ in range(30):
        tracker.add(1, 0.1)
        tracker.add(0, 0.9)
    drifted, reasons, m = tracker.is_drifted(baseline_auc=0.90, auc_drop=0.08, brier_max=0.25)
    assert m["ready"] is True
    assert drifted is True
    assert "concept_drift_auc_drop" in reasons
    assert "concept_drift_brier_spike" in reasons


def test_evaluation_metrics_cost_and_slices():
    rng = np.random.default_rng(7)
    n = 300
    y = (rng.random(n) < 0.25).astype(int)
    p = np.clip(y * 0.7 + rng.normal(0.15, 0.15, n), 0.0, 1.0)
    t_cost, cost = optimize_threshold_cost(y, p, fp_cost=5.0, fn_cost=100.0)
    assert 0.05 <= t_cost <= 0.90
    assert cost >= 0.0
    m = compute_metrics(y, p, t_cost)
    assert m["roc_auc"] > 0.8
    assert 0.0 <= expected_calibration_error(y, p) <= 1.0
    assert len(calibration_bins(y, p, n_bins=5)) == 5
    assert 0.0 <= recall_at_fpr(y, p, 0.05) <= 1.0
    assert 0.0 <= precision_at_k(y, p, 0.1) <= 1.0

    X = pd.DataFrame(
        {
            "country_high_risk": (rng.random(n) < 0.4).astype(float),
            "night_txn": (rng.random(n) < 0.3).astype(float),
            "high_velocity": (rng.random(n) < 0.2).astype(float),
            "merchant_electronics": (rng.random(n) < 0.5).astype(float),
        }
    )
    slices = slice_metrics(X, y, p, t_cost)
    assert "high_risk_country" in slices
    assert "standard_country" in slices


def test_promotion_gates():
    ok, reasons = evaluate_promotion({"roc_auc": 0.92, "pr_auc": 0.85, "brier": 0.08}, 0.91, champion_pr_auc=0.84, champion_brier=0.09)
    assert ok is True
    assert reasons == ["passed_all_gates"]

    bad, reasons = evaluate_promotion({"roc_auc": 0.91, "pr_auc": 0.70, "brier": 0.15}, 0.91, champion_pr_auc=0.84, champion_brier=0.09)
    assert bad is False
    assert any("pr_auc_regression" in r for r in reasons)
    assert any("brier_regression" in r for r in reasons)


def test_circuit_breaker_transitions():
    cb = CircuitBreaker(failure_threshold=2, recovery_sec=5.0)
    assert cb.allow_request(now=0.0) is True
    cb.record_failure(now=1.0)
    assert cb.state == "closed"
    cb.record_failure(now=2.0)
    assert cb.state == "open"
    assert cb.allow_request(now=4.0) is False
    assert cb.allow_request(now=8.0) is True
    assert cb.state == "half_open"
    cb.record_success()
    assert cb.state == "closed"


def test_scaled_logistic_regression_weights_and_pickle(tmp_path):
    import joblib
    from shared.models import ScaledLogisticRegression

    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, 4))
    X[:, 0] *= 100.0  # intentionally huge scale difference
    y = (X[:, 0] / 100.0 + X[:, 1] > 0).astype(int)
    w = np.where(y == 1, 2.0, 1.0)

    clf = ScaledLogisticRegression().fit(X, y, sample_weight=w)
    assert hasattr(clf, "coef_")
    path = tmp_path / "slr.joblib"
    joblib.dump(clf, path)
    loaded = joblib.load(path)
    proba = loaded.predict_proba(X)[:, 1]
    assert proba.shape == (80,)
    assert 0.0 <= float(proba.min()) <= float(proba.max()) <= 1.0
