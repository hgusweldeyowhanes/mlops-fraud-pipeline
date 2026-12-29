"""Prometheus metrics helpers shared across services."""
from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram, start_http_server

TRANSACTIONS_IN = Counter("mlops_transactions_in_total", "Transactions ingested")
PREDICTIONS = Counter("mlops_predictions_total", "Predictions emitted", ["label"])
DECISIONS = Counter("mlops_decisions_total", "Operational decisions", ["decision"])
DQ_REJECTS = Counter("mlops_dq_rejects_total", "Transactions rejected by data-quality gates")
FEEDBACK = Counter("mlops_feedback_total", "Analyst feedback labels received", ["label"])
SCORE_LATENCY = Histogram(
    "mlops_score_latency_seconds",
    "Scoring latency",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)
DRIFT_PSI = Gauge("mlops_drift_psi", "Latest population stability index")
DRIFT_KS = Gauge("mlops_drift_ks", "Latest histogram KS statistic")
SCORE_PSI = Gauge("mlops_score_psi", "Latest prediction-score PSI")
RETRAIN_TRIGGERS = Counter("mlops_retrain_triggers_total", "Retrain signals published")
MODEL_VERSION = Gauge("mlops_model_version_info", "Active model version gauge", ["version"])
FRAUD_RATE = Gauge("mlops_live_fraud_rate", "Rolling fraud prediction rate")
CHAMPION_AUC = Gauge("mlops_champion_roc_auc", "Champion model ROC AUC")


def serve_metrics(port: int) -> None:
    start_http_server(port)
