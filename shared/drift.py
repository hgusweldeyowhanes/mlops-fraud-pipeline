"""Distribution drift (PSI, KS, Jensen-Shannon) and live concept-drift tracking."""
from __future__ import annotations

import math
from collections import deque
from typing import Any, Deque, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

from shared.schemas import DriftSeverity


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


def js_divergence(expected: Sequence[int], actual: Sequence[int]) -> float:
    """Normalized Jensen-Shannon divergence in [0, 1] between two histograms."""
    eps = 1e-9
    e_arr = np.asarray(expected, dtype=float) + eps
    a_arr = np.asarray(actual, dtype=float) + eps
    p = e_arr / e_arr.sum()
    q = a_arr / a_arr.sum()
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(p * np.log2(p / m)))
    kl_qm = float(np.sum(q * np.log2(q / m)))
    return float(max(0.0, min(1.0, 0.5 * (kl_pm + kl_qm))))


def psi_severity(value: float) -> DriftSeverity:
    if value >= 0.25:
        return "severe"
    if value >= 0.10:
        return "moderate"
    return "none"


def hist_for(values: List[float], lo: float, hi: float, bins: int = 10) -> List[int]:
    if hi <= lo:
        hi = lo + 1.0
    hist = [0] * bins
    width = hi - lo
    for v in values:
        idx = min(bins - 1, max(0, int((v - lo) / width * bins)))
        hist[idx] += 1
    return hist


def evaluate_feature_drift(
    reference_features: Dict[str, Dict[str, Any]],
    buffers: Dict[str, Sequence[float]],
    feature_columns: Sequence[str],
    *,
    psi_threshold: float = 0.25,
    psi_max_threshold: float = 0.30,
    ks_threshold: float = 0.20,
    js_threshold: float = 0.15,
    min_drifted_features: int = 2,
) -> Dict[str, Any]:
    """Evaluate per-feature and aggregate drift across PSI, KS, and JS divergence."""
    per_psi: Dict[str, float] = {}
    per_ks: Dict[str, float] = {}
    per_js: Dict[str, float] = {}
    drifted_features: List[str] = []

    for col in feature_columns:
        vals = list(buffers.get(col) or [])
        if not vals:
            continue
        meta = reference_features.get(col) or {}
        expected = meta.get("hist") or [1] * 10
        lo = float(meta.get("lo", 0.0))
        hi = float(meta.get("hi", 1.0))
        actual = hist_for(vals, lo, hi, bins=len(expected))
        f_psi = psi(expected, actual)
        f_ks = ks_from_hist(expected, actual)
        f_js = js_divergence(expected, actual)
        per_psi[col] = f_psi
        per_ks[col] = f_ks
        per_js[col] = f_js
        if f_psi >= psi_max_threshold or f_js >= js_threshold:
            drifted_features.append(col)

    count = max(1, len(per_psi))
    mean_psi = sum(per_psi.values()) / count
    max_psi = max(per_psi.values(), default=0.0)
    mean_ks = sum(per_ks.values()) / count
    max_ks = max(per_ks.values(), default=0.0)
    mean_js = sum(per_js.values()) / count

    reasons: List[str] = []
    if mean_psi >= psi_threshold:
        reasons.append("psi_drift")
    if max_psi >= psi_max_threshold:
        reasons.append("single_feature_psi_drift")
    if len(drifted_features) >= min_drifted_features:
        reasons.append("multi_feature_drift")
    if mean_ks >= ks_threshold:
        reasons.append("ks_drift")
    if mean_js >= js_threshold:
        reasons.append("js_drift")

    severity = psi_severity(max(mean_psi, max_psi * 0.85))
    return {
        "per_feature_psi": per_psi,
        "per_feature_ks": per_ks,
        "per_feature_js": per_js,
        "mean_psi": float(mean_psi),
        "max_psi": float(max_psi),
        "mean_ks": float(mean_ks),
        "max_ks": float(max_ks),
        "mean_js": float(mean_js),
        "drifted_features": drifted_features,
        "severity": severity,
        "drifted": bool(reasons),
        "reasons": reasons,
    }


class ConceptDriftTracker:
    """Sliding-window tracker for live prediction-vs-label performance degradation."""

    def __init__(self, maxlen: int = 500, min_samples: int = 50) -> None:
        self.samples: Deque[Tuple[int, float]] = deque(maxlen=maxlen)
        self.min_samples = min_samples

    def add(self, label: int, score: float) -> None:
        self.samples.append((int(label), float(min(1.0, max(0.0, score)))))

    def metrics(self, threshold: float = 0.5) -> Dict[str, Any]:
        n = len(self.samples)
        if n < self.min_samples:
            return {"n": n, "ready": False, "auc": None, "brier": None, "precision": None, "recall": None, "fpr": None}
        y = np.array([s[0] for s in self.samples], dtype=int)
        p = np.array([s[1] for s in self.samples], dtype=float)
        pred = (p >= threshold).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        has_both = len(np.unique(y)) >= 2
        return {
            "n": n,
            "ready": True,
            "auc": float(roc_auc_score(y, p)) if has_both else None,
            "brier": float(brier_score_loss(y, p)),
            "precision": float(tp / max(1, tp + fp)),
            "recall": float(tp / max(1, tp + fn)),
            "fpr": float(fp / max(1, fp + tn)),
            "fraud_rate": float(y.mean()),
        }

    def is_drifted(
        self,
        *,
        baseline_auc: float | None = None,
        auc_drop: float = 0.08,
        brier_max: float = 0.25,
        threshold: float = 0.5,
    ) -> Tuple[bool, List[str], Dict[str, Any]]:
        m = self.metrics(threshold=threshold)
        if not m["ready"]:
            return False, [], m
        reasons: List[str] = []
        if baseline_auc is not None and m["auc"] is not None:
            if m["auc"] < (baseline_auc - auc_drop):
                reasons.append("concept_drift_auc_drop")
        if m["brier"] is not None and m["brier"] > brier_max:
            reasons.append("concept_drift_brier_spike")
        return bool(reasons), reasons, m
