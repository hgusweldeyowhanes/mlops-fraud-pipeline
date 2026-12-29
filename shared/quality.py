"""Data-quality gates for inbound transactions."""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Tuple

COUNTRY_RE = re.compile(r"^[A-Za-z]{2}$")
MAX_AMOUNT = 50_000.0


def validate_transaction(payload: Dict[str, Any]) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    event_id = str(payload.get("event_id") or "").strip()
    user_id = str(payload.get("user_id") or "").strip()
    merchant = str(payload.get("merchant_category") or "").strip()
    country = str(payload.get("country") or "").strip()

    if not event_id:
        errors.append("event_id is required")
    if not user_id:
        errors.append("user_id is required")
    if not merchant:
        errors.append("merchant_category is required")
    if not COUNTRY_RE.match(country):
        errors.append("country must be a 2-letter code")

    try:
        amount = float(payload.get("amount"))
        if not math.isfinite(amount) or amount <= 0 or amount > MAX_AMOUNT:
            errors.append("amount must be a finite value in (0, 50000]")
    except (TypeError, ValueError):
        errors.append("amount must be numeric")

    try:
        device_risk = float(payload.get("device_risk"))
        if not math.isfinite(device_risk) or device_risk < 0 or device_risk > 1:
            errors.append("device_risk must be in [0, 1]")
    except (TypeError, ValueError):
        errors.append("device_risk must be numeric")

    try:
        hour = int(payload.get("hour"))
        if hour < 0 or hour > 23:
            errors.append("hour must be in [0, 23]")
    except (TypeError, ValueError):
        errors.append("hour must be an integer")

    return (len(errors) == 0, errors)
