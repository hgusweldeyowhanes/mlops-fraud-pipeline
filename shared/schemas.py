from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


Decision = Literal["allow", "review", "block"]
RiskTier = Literal["low", "medium", "high", "critical"]
DriftSeverity = Literal["none", "moderate", "severe"]


class TransactionEvent(BaseModel):
    event_id: str
    user_id: str
    amount: float = Field(gt=0.0)
    merchant_category: str
    country: str
    device_risk: float = Field(ge=0.0, le=1.0)
    hour: int = Field(ge=0, le=23)
    is_fraud: Optional[int] = None  # label for training / simulation only
    ts: datetime = Field(default_factory=utc_now)


class FeatureVector(BaseModel):
    user_id: str
    amount: float
    amount_log: float
    device_risk: float
    hour_sin: float
    hour_cos: float
    merchant_electronics: float
    merchant_travel: float
    merchant_grocery: float
    merchant_other: float
    country_high_risk: float
    user_txn_count_1h: float
    user_amount_sum_1h: float
    user_avg_amount_24h: float
    amount_to_avg_ratio: float
    night_txn: float
    high_velocity: float
    merchant_risk: float
    ts: datetime = Field(default_factory=utc_now)


class ScoreRequest(BaseModel):
    user_id: str = Field(min_length=1)
    amount: float = Field(gt=0.0)
    merchant_category: str = "other"
    country: str = "US"
    device_risk: float = Field(default=0.1, ge=0.0, le=1.0)
    hour: Optional[int] = Field(default=None, ge=0, le=23)
    request_id: Optional[str] = None


class FeatureContribution(BaseModel):
    feature: str
    value: float
    contribution: float
    direction: Literal["increase", "decrease", "neutral"] = "increase"


class ReasonCode(BaseModel):
    code: str
    severity: Literal["low", "medium", "high"]
    message: str
    value: Optional[float] = None


class ScoreResponse(BaseModel):
    user_id: str
    score: float
    is_fraud: bool
    model_version: str
    features: Dict[str, float]
    latency_ms: float
    request_id: str = ""
    decision: Decision = "allow"
    threshold: float = 0.5
    explanations: List[FeatureContribution] = Field(default_factory=list)
    ml_score: Optional[float] = None
    rule_score: float = 0.0
    risk_tier: RiskTier = "low"
    reason_codes: List[ReasonCode] = Field(default_factory=list)
    triggered_rules: List[str] = Field(default_factory=list)
    shadow_score: Optional[float] = None
    shadow_model_version: Optional[str] = None


class BatchScoreRequest(BaseModel):
    items: List[ScoreRequest] = Field(min_length=1, max_length=100)


class BatchScoreResponse(BaseModel):
    count: int
    results: List[ScoreResponse]


class FeedbackRequest(BaseModel):
    event_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    is_fraud: int = Field(ge=0, le=1)
    score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    request_id: Optional[str] = None
    features: Optional[Dict[str, float]] = None
    notes: Optional[str] = None


class FeedbackResponse(BaseModel):
    status: str
    event_id: str
    stored: int


class RetrainSignal(BaseModel):
    reason: str
    psi: float
    triggered_at: datetime = Field(default_factory=utc_now)
    details: Dict[str, Any] = Field(default_factory=dict)
    ks: Optional[float] = None
    score_psi: Optional[float] = None
    max_psi: Optional[float] = None
    js_divergence: Optional[float] = None
    drifted_features: List[str] = Field(default_factory=list)
    severity: DriftSeverity = "moderate"
    live_auc: Optional[float] = None
    live_brier: Optional[float] = None


FEATURE_COLUMNS: List[str] = [
    "amount",
    "amount_log",
    "device_risk",
    "hour_sin",
    "hour_cos",
    "merchant_electronics",
    "merchant_travel",
    "merchant_grocery",
    "merchant_other",
    "country_high_risk",
    "user_txn_count_1h",
    "user_amount_sum_1h",
    "user_avg_amount_24h",
    "amount_to_avg_ratio",
    "night_txn",
    "high_velocity",
    "merchant_risk",
]

HIGH_RISK_COUNTRIES = {"NG", "RU", "CN", "BR", "PK"}
MERCHANT_BUCKETS = ("electronics", "travel", "grocery", "other")
MERCHANT_RISK = {
    "electronics": 0.75,
    "travel": 0.70,
    "fuel": 0.45,
    "restaurant": 0.30,
    "grocery": 0.20,
    "other": 0.35,
}
