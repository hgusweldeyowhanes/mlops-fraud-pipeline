"""Map a fraud probability onto an operational decision."""
from __future__ import annotations

from shared.config import settings
from shared.schemas import Decision


def decide(score: float, *, threshold: float | None = None) -> Decision:
    block_at = max(settings.block_threshold, threshold or 0.0)
    review_at = min(settings.review_threshold, block_at)
    if score >= block_at:
        return "block"
    if score >= review_at:
        return "review"
    return "allow"
