"""Map a fraud probability onto an operational decision and risk tier."""
from __future__ import annotations

from shared.config import settings
from shared.schemas import Decision, RiskTier


def decide(score: float, *, threshold: float | None = None) -> Decision:
    block_at = max(settings.block_threshold, threshold or 0.0)
    review_at = min(settings.review_threshold, block_at)
    if score >= block_at:
        return "block"
    if score >= review_at:
        return "review"
    return "allow"


def risk_tier(score: float, *, threshold: float | None = None) -> RiskTier:
    block_at = max(settings.block_threshold, threshold or 0.0)
    review_at = min(settings.review_threshold, block_at)
    if score >= max(0.85, block_at):
        return "critical"
    if score >= block_at:
        return "high"
    if score >= review_at:
        return "medium"
    return "low"
