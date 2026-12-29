"""Feature engineering shared by stream processor, trainer, and serving."""
from __future__ import annotations

import math
from typing import Dict, Optional

from shared.schemas import (
    FEATURE_COLUMNS,
    HIGH_RISK_COUNTRIES,
    FeatureVector,
    TransactionEvent,
)


def _merchant_one_hot(category: str) -> Dict[str, float]:
    cat = (category or "other").lower()
    if cat not in {"electronics", "travel", "grocery"}:
        cat = "other"
    return {
        "merchant_electronics": 1.0 if cat == "electronics" else 0.0,
        "merchant_travel": 1.0 if cat == "travel" else 0.0,
        "merchant_grocery": 1.0 if cat == "grocery" else 0.0,
        "merchant_other": 1.0 if cat == "other" else 0.0,
    }


def build_features(
    event: TransactionEvent,
    *,
    user_txn_count_1h: float = 0.0,
    user_amount_sum_1h: float = 0.0,
    user_avg_amount_24h: float = 0.0,
) -> FeatureVector:
    hour = event.hour
    return FeatureVector(
        user_id=event.user_id,
        amount=float(event.amount),
        amount_log=math.log1p(max(0.0, float(event.amount))),
        device_risk=float(event.device_risk),
        hour_sin=math.sin(2 * math.pi * hour / 24.0),
        hour_cos=math.cos(2 * math.pi * hour / 24.0),
        country_high_risk=1.0 if event.country.upper() in HIGH_RISK_COUNTRIES else 0.0,
        user_txn_count_1h=float(user_txn_count_1h),
        user_amount_sum_1h=float(user_amount_sum_1h),
        user_avg_amount_24h=float(user_avg_amount_24h),
        ts=event.ts,
        **_merchant_one_hot(event.merchant_category),
    )


def vector_to_row(fv: FeatureVector) -> Dict[str, float]:
    data = fv.model_dump()
    return {k: float(data[k]) for k in FEATURE_COLUMNS}


def label_from_rules(event: TransactionEvent) -> int:
    """Simulator ground truth — noisy but useful for demo training."""
    score = 0.0
    if event.amount > 750:
        score += 0.35
    if event.device_risk > 0.7:
        score += 0.35
    if event.country.upper() in HIGH_RISK_COUNTRIES:
        score += 0.2
    if event.hour < 5 or event.hour > 22:
        score += 0.15
    if event.merchant_category.lower() in {"electronics", "travel"} and event.amount > 400:
        score += 0.15
    return 1 if score >= 0.55 else 0
