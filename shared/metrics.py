"""Prometheus metrics helpers shared across services."""
from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram, start_http_server

TRANSACTIONS_IN = Counter("mlops_transactions_in_total", "Transactions ingested")
PREDICTIONS = Counter("mlops_predictions_total", "Predictions emitted", ["label"])
DECISIONS = Counter("mlops_decisions_total", "Operational decisions", ["decision"])
DQ_REJECTS = Counter("mlops_dq_rejects_total", "Transactions rejected by data-quality gates")
DQ_REJECTS_BY_REASON = Counter(
    "mlops_dq_rejects_by_reason_total",
    "Transactions rejected by data-quality gate reason",
    ["reason"],
)
FEEDBACK = Counter("mlops_feedback_total", "Analyst feedback labels received", ["label"])
RULES_TRIGGERED = Counter(
    "mlops_rules_triggered_total",
    "Deterministic risk policy rules triggered",
    ["rule"],
)
SCORE_LATENCY = Histogram(
    "mlops_score_latency_seconds",
    "Scoring latency",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)

# Shadow / challenger evaluation metrics
SHADOW_SCORE_DIFF = Histogram(
    "mlops_shadow_score_diff",
    "Absolute score difference between champion and challenger",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 1.0),
)
SHADOW_AGREEMENT = Counter(
    "mlops_shadow_agreement_total",
    "Champion vs challenger decision agreement count",
    ["agreed"],
)
SHADOW_LATENCY = Histogram(
    "mlops_shadow_latency_seconds",
    "Challenger shadow scoring latency",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)

# Drift & live performance metrics
DRIFT_PSI = Gauge("mlops_drift_psi", "Latest mean population stability index")
DRIFT_MAX_PSI = Gauge("mlops_drift_max_psi", "Latest max single-feature PSI")
DRIFT_KS = Gauge("mlops_drift_ks", "Latest histogram KS statistic")
DRIFT_JS = Gauge("mlops_drift_js", "Latest mean Jensen-Shannon divergence")
SCORE_PSI = Gauge("mlops_score_psi", "Latest prediction-score PSI")
FEATURE_PSI = Gauge("mlops_feature_psi", "Latest PSI per feature", ["feature"])
LIVE_AUC = Gauge("mlops_live_auc", "Rolling live ROC AUC from delayed labels")
LIVE_BRIER = Gauge("mlops_live_brier", "Rolling live Brier score from delayed labels")
RETRAIN_TRIGGERS = Counter("mlops_retrain_triggers_total", "Retrain signals published")
CHALLENGER_REJECTED = Counter("mlops_challenger_rejected_total", "Challenger promotions rejected by gates")

# Model & stream health metrics
MODEL_VERSION = Gauge("mlops_model_version_info", "Active model version gauge", ["version"])
FRAUD_RATE = Gauge("mlops_live_fraud_rate", "Rolling fraud prediction rate")
CHAMPION_AUC = Gauge("mlops_champion_roc_auc", "Champion model ROC AUC")
CHAMPION_PR_AUC = Gauge("mlops_champion_pr_auc", "Champion model PR AUC")
CHAMPION_BRIER = Gauge("mlops_champion_brier", "Champion model Brier score")
CIRCUIT_BREAKER_STATE = Gauge(
    "mlops_circuit_breaker_state",
    "Serving API circuit breaker state (0=closed, 1=open, 2=half_open)",
)


def serve_metrics(port: int) -> None:
    start_http_server(port)
