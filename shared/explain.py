"""Signed local feature attributions and structured fraud reason codes."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def _unwrap_estimators(model: Any) -> List[Any]:
    """Unwrap CalibratedClassifierCV / FrozenEstimator / Pipeline / VotingClassifier."""
    if hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
        inner = model.calibrated_classifiers_[0]
        base = getattr(inner, "estimator", inner)
        return _unwrap_estimators(base)
    if hasattr(model, "steps") and model.steps:
        return _unwrap_estimators(model.steps[-1][1])
    if hasattr(model, "estimators_") and model.estimators_:
        leaves: List[Any] = []
        for est in model.estimators_:
            if isinstance(est, tuple):
                est = est[1]
            leaves.extend(_unwrap_estimators(est))
        if leaves:
            return leaves
    if hasattr(model, "estimator"):
        return _unwrap_estimators(model.estimator)
    return [model]


def _extract_importance_and_coef(model: Any, n_features: int) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    leaves = _unwrap_estimators(model)
    importances: List[np.ndarray] = []
    coefs: List[np.ndarray] = []
    for est in leaves:
        if hasattr(est, "feature_importances_"):
            imp = np.asarray(est.feature_importances_, dtype=float)
            if imp.shape[0] == n_features:
                importances.append(imp)
        if hasattr(est, "coef_"):
            coef = np.asarray(est.coef_, dtype=float).reshape(-1)
            if coef.shape[0] == n_features:
                coefs.append(coef)
    avg_imp = np.mean(importances, axis=0) if importances else None
    avg_coef = np.mean(coefs, axis=0) if coefs else None
    return avg_imp, avg_coef


def explain_row(
    model: Any,
    features: Sequence[str],
    row: Dict[str, float],
    top_k: int = 5,
    *,
    baseline_means: Optional[Dict[str, float]] = None,
    baseline_stds: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    values = np.array([float(row[c]) for c in features], dtype=float)
    n = len(features)

    if baseline_means:
        means = np.array([float(baseline_means.get(c, 0.0)) for c in features], dtype=float)
        deltas = values - means
    else:
        deltas = values

    if baseline_stds:
        stds = np.array([max(1e-6, float(baseline_stds.get(c, 1.0))) for c in features], dtype=float)
        z_deltas = deltas / stds
    else:
        z_deltas = deltas

    avg_imp, avg_coef = _extract_importance_and_coef(model, n)
    if avg_coef is not None and avg_imp is None:
        contrib = avg_coef * deltas
    elif avg_imp is not None:
        # Signed baseline-centered standardized importance avoids magnitude bias
        # (e.g. raw `amount=900` drowning out `device_risk=0.95`).
        contrib = avg_imp * (z_deltas if baseline_stds else deltas)
    else:
        contrib = z_deltas

    order = np.argsort(-np.abs(contrib))[:top_k]
    out: List[Dict[str, Any]] = []
    for idx in order:
        i = int(idx)
        c_val = float(contrib[i])
        direction = "increase" if c_val > 1e-9 else "decrease" if c_val < -1e-9 else "neutral"
        out.append(
            {
                "feature": features[i],
                "value": float(values[i]),
                "contribution": c_val,
                "direction": direction,
            }
        )
    return out


def generate_reason_codes(
    row: Dict[str, float],
    triggered_rules: Optional[Sequence[str]] = None,
    max_codes: int = 5,
) -> List[Dict[str, Any]]:
    """Produce concise, human-readable risk reason codes for analysts and downstream systems."""
    codes: List[Dict[str, Any]] = []
    rule_set = set(triggered_rules or ())

    amount = float(row.get("amount", 0.0))
    device_risk = float(row.get("device_risk", 0.0))
    country_high_risk = float(row.get("country_high_risk", 0.0)) >= 0.5
    txn_1h = float(row.get("user_txn_count_1h", 0.0))
    ratio_24h = float(row.get("amount_to_avg_ratio", 1.0))
    night_txn = float(row.get("night_txn", 0.0)) >= 0.5
    merchant_risk = float(row.get("merchant_risk", 0.0))

    if "BLOCKLIST_USER" in rule_set:
        codes.append({"code": "BLOCKLIST_USER", "severity": "high", "message": "User is on the risk blocklist.", "value": None})
    if "EXTREME_VELOCITY_BURST" in rule_set:
        codes.append(
            {
                "code": "VELOCITY_SPIKE",
                "severity": "high",
                "message": "Extreme 1-hour transaction velocity detected.",
                "value": txn_1h,
            }
        )
    elif txn_1h >= 6:
        codes.append(
            {
                "code": "ELEVATED_VELOCITY",
                "severity": "medium",
                "message": "Elevated 1-hour transaction count for this user.",
                "value": txn_1h,
            }
        )

    if device_risk >= 0.7:
        codes.append(
            {
                "code": "HIGH_DEVICE_RISK",
                "severity": "high" if device_risk >= 0.85 else "medium",
                "message": "Device fingerprint shows elevated risk score.",
                "value": round(device_risk, 3),
            }
        )
    if amount >= 750.0:
        codes.append(
            {
                "code": "HIGH_AMOUNT",
                "severity": "high" if amount >= 1500.0 else "medium",
                "message": "Transaction amount is significantly above typical baseline.",
                "value": round(amount, 2),
            }
        )
    if ratio_24h >= 5.0 and amount >= 200.0:
        codes.append(
            {
                "code": "AMOUNT_ANOMALY_VS_24H",
                "severity": "high" if ratio_24h >= 8.0 else "medium",
                "message": "Amount is far above the user's 24-hour average spend.",
                "value": round(ratio_24h, 2),
            }
        )
    if country_high_risk:
        codes.append(
            {
                "code": "HIGH_RISK_COUNTRY",
                "severity": "medium",
                "message": "Transaction originated from a higher-risk geography.",
                "value": 1.0,
            }
        )
    if night_txn:
        codes.append(
            {
                "code": "NIGHT_TRANSACTION",
                "severity": "low",
                "message": "Transaction occurred during late-night hours.",
                "value": 1.0,
            }
        )
    if merchant_risk >= 0.7:
        codes.append(
            {
                "code": "HIGH_RISK_MERCHANT",
                "severity": "low",
                "message": "Merchant category has elevated historical fraud incidence.",
                "value": round(merchant_risk, 2),
            }
        )

    sev_rank = {"high": 0, "medium": 1, "low": 2}
    codes.sort(key=lambda item: sev_rank.get(item["severity"], 3))
    return codes[:max_codes]
