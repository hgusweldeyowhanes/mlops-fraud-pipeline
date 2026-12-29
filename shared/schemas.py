from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class TransactionEvent(BaseModel):
    event_id: str
    user_id: str
    amount: float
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
    ts: datetime = Field(default_factory=utc_now)


class ScoreRequest(BaseModel):
    user_id: str
    amount: float
    merchant_category: str = "other"
    country: str = "US"
    device_risk: float = 0.1
    hour: Optional[int] = None


class ScoreResponse(BaseModel):
    user_id: str
    score: float
    is_fraud: bool
    model_version: str
    features: Dict[str, float]
    latency_ms: float


class RetrainSignal(BaseModel):
    reason: str
    psi: float
    triggered_at: datetime = Field(default_factory=utc_now)
    details: Dict[str, Any] = Field(default_factory=dict)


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
]

HIGH_RISK_COUNTRIES = {"NG", "RU", "CN", "BR", "PK"}
MERCHANT_BUCKETS = ("electronics", "travel", "grocery", "other")
