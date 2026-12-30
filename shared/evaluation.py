"""Model evaluation: calibration (ECE), cost-sensitive thresholds, slices, promotion gates."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def expected_calibration_error(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(proba, dtype=float), 0.0, 1.0)
    if len(y) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        ece += (count / n) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(ece)


def calibration_bins(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> List[Dict[str, Any]]:
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(proba, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: List[Dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        count = int(mask.sum())
        bins.append(
            {
                "bin_lo": round(lo, 2),
                "bin_hi": round(hi, 2),
                "count": count,
                "mean_pred": float(p[mask].mean()) if count else None,
                "frac_pos": float(y[mask].mean()) if count else None,
            }
        )
    return bins


def recall_at_fpr(y_true: np.ndarray, proba: np.ndarray, max_fpr: float = 0.05) -> float:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    if len(np.unique(y)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y, p)
    eligible = tpr[fpr <= max_fpr]
    return float(eligible.max()) if len(eligible) else 0.0


def precision_at_k(y_true: np.ndarray, proba: np.ndarray, k_frac: float = 0.05) -> float:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    if len(y) == 0:
        return 0.0
    k = max(1, int(round(len(y) * k_frac)))
    top_idx = np.argsort(-p)[:k]
    return float(y[top_idx].mean())


def confusion_counts(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> Dict[str, int]:
    y = np.asarray(y_true, dtype=int)
    pred = (np.asarray(proba, dtype=float) >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def optimize_threshold_f1(y_true: np.ndarray, proba: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    best_t = 0.5
    best_f1 = -1.0
    for t in np.linspace(0.2, 0.8, 25):
        score = float(f1_score(y, (p >= t).astype(int), zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return best_t


def optimize_threshold_cost(
    y_true: np.ndarray,
    proba: np.ndarray,
    *,
    fp_cost: float = 5.0,
    fn_cost: float = 100.0,
) -> Tuple[float, float]:
    """Choose threshold minimizing average business cost per transaction."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    n = max(1, len(y))
    best_t = 0.5
    best_cost = float("inf")
    for t in np.linspace(0.05, 0.90, 35):
        pred = (p >= t).astype(int)
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        avg_cost = (fp * fp_cost + fn * fn_cost) / n
        if avg_cost < best_cost:
            best_cost = avg_cost
            best_t = float(t)
    return best_t, float(best_cost)


def compute_metrics(
    y_true: np.ndarray,
    proba: np.ndarray,
    threshold: float,
    *,
    fp_cost: float = 5.0,
    fn_cost: float = 100.0,
) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    pred = (p >= threshold).astype(int)
    n = max(1, len(y))
    cm = confusion_counts(y, p, threshold)
    has_both = len(np.unique(y)) >= 2
    expected_cost = (cm["fp"] * fp_cost + cm["fn"] * fn_cost) / n
    baseline_cost = (int((y == 1).sum()) * fn_cost) / n
    fpr = cm["fp"] / max(1, cm["fp"] + cm["tn"])
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "fpr": float(fpr),
        "roc_auc": float(roc_auc_score(y, p)) if has_both else 0.5,
        "pr_auc": float(average_precision_score(y, p)) if has_both else 0.0,
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "recall_at_1pct_fpr": recall_at_fpr(y, p, 0.01),
        "recall_at_5pct_fpr": recall_at_fpr(y, p, 0.05),
        "precision_at_5pct": precision_at_k(y, p, 0.05),
        "expected_cost_per_txn": float(expected_cost),
        "savings_per_txn": float(baseline_cost - expected_cost),
    }


def slice_metrics(
    X: pd.DataFrame,
    y_true: np.ndarray,
    proba: np.ndarray,
    threshold: float,
) -> Dict[str, Dict[str, Any]]:
    """Compute subgroup/slice metrics to spot blind spots across traffic segments."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    slices: Dict[str, np.ndarray] = {}
    if "country_high_risk" in X.columns:
        flag = X["country_high_risk"].to_numpy() >= 0.5
        slices["high_risk_country"] = flag
        slices["standard_country"] = ~flag
    if "night_txn" in X.columns:
        flag = X["night_txn"].to_numpy() >= 0.5
        slices["night_txn"] = flag
        slices["day_txn"] = ~flag
    if "high_velocity" in X.columns:
        flag = X["high_velocity"].to_numpy() >= 0.5
        slices["high_velocity"] = flag
    for col in ("merchant_electronics", "merchant_travel", "merchant_grocery", "merchant_other"):
        if col in X.columns:
            slices[col] = X[col].to_numpy() >= 0.5

    report: Dict[str, Dict[str, Any]] = {}
    for name, mask in slices.items():
        count = int(mask.sum())
        if count < 10:
            continue
        ys, ps = y[mask], p[mask]
        pred = (ps >= threshold).astype(int)
        cm = confusion_counts(ys, ps, threshold)
        has_both = len(np.unique(ys)) >= 2
        report[name] = {
            "count": count,
            "fraud_rate": float(ys.mean()),
            "precision": float(precision_score(ys, pred, zero_division=0)),
            "recall": float(recall_score(ys, pred, zero_division=0)),
            "fpr": float(cm["fp"] / max(1, cm["fp"] + cm["tn"])),
            "roc_auc": float(roc_auc_score(ys, ps)) if has_both else None,
            "brier": float(brier_score_loss(ys, ps)),
        }
    return report


def evaluate_promotion(
    challenger_metrics: Dict[str, float],
    champion_auc: Optional[float],
    *,
    champion_pr_auc: Optional[float] = None,
    champion_brier: Optional[float] = None,
    auc_tolerance: float = 0.02,
    pr_auc_tolerance: float = 0.03,
    brier_tolerance: float = 0.02,
) -> Tuple[bool, List[str]]:
    """Multi-gate champion/challenger promotion decision."""
    if champion_auc is None:
        return True, ["no_existing_champion"]

    reasons: List[str] = []
    if challenger_metrics.get("roc_auc", 0.0) + 1e-9 < (champion_auc - auc_tolerance):
        reasons.append(
            f"roc_auc_regression:{challenger_metrics.get('roc_auc', 0.0):.4f}<{champion_auc - auc_tolerance:.4f}"
        )
    if champion_pr_auc is not None:
        if challenger_metrics.get("pr_auc", 0.0) + 1e-9 < (champion_pr_auc - pr_auc_tolerance):
            reasons.append(
                f"pr_auc_regression:{challenger_metrics.get('pr_auc', 0.0):.4f}<{champion_pr_auc - pr_auc_tolerance:.4f}"
            )
    if champion_brier is not None:
        if challenger_metrics.get("brier", 1.0) - 1e-9 > (champion_brier + brier_tolerance):
            reasons.append(
                f"brier_regression:{challenger_metrics.get('brier', 1.0):.4f}>{champion_brier + brier_tolerance:.4f}"
            )

    if reasons:
        return False, reasons
    return True, ["passed_all_gates"]
