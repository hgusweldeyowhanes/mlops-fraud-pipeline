"""Distribution drift helpers: PSI and histogram KS."""
from __future__ import annotations

import math
from typing import List, Sequence


def psi(expected: Sequence[int], actual: Sequence[int]) -> float:
    eps = 1e-6
    e_total = sum(expected) + eps * len(expected)
    a_total = sum(actual) + eps * len(actual)
    total = 0.0
    for e, a in zip(expected, actual):
        e_p = (e + eps) / e_total
        a_p = (a + eps) / a_total
        total += (a_p - e_p) * math.log(a_p / e_p)
    return float(total)


def ks_from_hist(expected: Sequence[int], actual: Sequence[int]) -> float:
    """Approximate two-sample KS from aligned histograms."""
    e_total = max(1, sum(expected))
    a_total = max(1, sum(actual))
    e_cdf = 0.0
    a_cdf = 0.0
    max_gap = 0.0
    for e, a in zip(expected, actual):
        e_cdf += e / e_total
        a_cdf += a / a_total
        max_gap = max(max_gap, abs(e_cdf - a_cdf))
    return float(max_gap)


def hist_for(values: List[float], lo: float, hi: float, bins: int = 10) -> List[int]:
    if hi <= lo:
        hi = lo + 1.0
    hist = [0] * bins
    width = hi - lo
    for v in values:
        idx = min(bins - 1, max(0, int((v - lo) / width * bins)))
        hist[idx] += 1
    return hist
