"""Lightweight thread-safe circuit breaker for stream-processor -> serving calls."""
from __future__ import annotations

import time
from typing import Literal

State = Literal["closed", "open", "half_open"]

STATE_CODE = {"closed": 0, "open": 1, "half_open": 2}


class CircuitBreaker:
    def __init__(self, failure_threshold: int = 5, recovery_sec: float = 30.0) -> None:
        self.failure_threshold = max(1, int(failure_threshold))
        self.recovery_sec = max(1.0, float(recovery_sec))
        self.state: State = "closed"
        self.failure_count: int = 0
        self.opened_at: float = 0.0

    def allow_request(self, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else now
        if self.state == "closed":
            return True
        if self.state == "open":
            if (ts - self.opened_at) >= self.recovery_sec:
                self.state = "half_open"
                return True
            return False
        # half_open: allow probe request
        return True

    def record_success(self) -> None:
        self.failure_count = 0
        self.state = "closed"

    def record_failure(self, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else now
        self.failure_count += 1
        if self.state == "half_open" or self.failure_count >= self.failure_threshold:
            self.state = "open"
            self.opened_at = ts

    def state_code(self) -> int:
        return STATE_CODE[self.state]
