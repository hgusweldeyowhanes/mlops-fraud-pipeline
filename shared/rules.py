"""Hybrid deterministic risk-policy rules overlay for real-time fraud scoring."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from shared.schemas import Decision


@dataclass
class RuleResult:
    rule_score: float
    effective_score: float
    triggered_rules: List[str] = field(default_factory=list)
    decision_override: Optional[Decision] = None


def evaluate_rules(
    user_id: str,
    row: Dict[str, float],
    ml_score: float,
    *,
    allowlist: Optional[Set[str]] = None,
    blocklist: Optional[Set[str]] = None,
) -> RuleResult:
    """Apply policy rules on top of the ML probability score."""
    triggered: List[str] = []
    rule_score = 0.0
    override: Optional[Decision] = None

    if blocklist and user_id in blocklist:
        return RuleResult(
            rule_score=1.0,
            effective_score=1.0,
            triggered_rules=["BLOCKLIST_USER"],
            decision_override="block",
        )

    if allowlist and user_id in allowlist:
        return RuleResult(
            rule_score=0.0,
            effective_score=min(ml_score, 0.10),
            triggered_rules=["ALLOWLIST_USER"],
            decision_override="allow",
        )

    amount = float(row.get("amount", 0.0))
    device_risk = float(row.get("device_risk", 0.0))
    country_high_risk = float(row.get("country_high_risk", 0.0)) >= 0.5
    night_txn = float(row.get("night_txn", 0.0)) >= 0.5
    txn_1h = float(row.get("user_txn_count_1h", 0.0))
    ratio_24h = float(row.get("amount_to_avg_ratio", 1.0))

    if txn_1h >= 12:
        triggered.append("EXTREME_VELOCITY_BURST")
        rule_score = max(rule_score, 0.85)
        override = "block"
    elif txn_1h >= 6 and device_risk >= 0.65:
        triggered.append("HIGH_VELOCITY_ELEVATED_RISK")
        rule_score = max(rule_score, 0.62)

    if amount >= 1500.0 and device_risk >= 0.85:
        triggered.append("HIGH_AMOUNT_HIGH_RISK_DEVICE")
        rule_score = max(rule_score, 0.88)
        override = "block"

    if ratio_24h >= 8.0 and amount >= 500.0:
        triggered.append("ANOMALOUS_SPEND_SPIKE")
        rule_score = max(rule_score, 0.55)

    if country_high_risk and night_txn and amount >= 600.0:
        triggered.append("HIGH_RISK_NIGHT_COMBO")
        rule_score = max(rule_score, 0.60)

    effective_score = max(float(ml_score), rule_score)
    return RuleResult(
        rule_score=float(rule_score),
        effective_score=float(min(1.0, max(0.0, effective_score))),
        triggered_rules=triggered,
        decision_override=override,
    )
