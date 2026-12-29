"""Local feature attributions for tree and linear fraud models."""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np


def _unwrap(model: Any) -> Any:
    if hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
        inner = model.calibrated_classifiers_[0]
        return getattr(inner, "estimator", inner)
    if hasattr(model, "estimator"):
        return model.estimator
    return model


def explain_row(model: Any, features: Sequence[str], row: Dict[str, float], top_k: int = 5) -> List[Dict[str, float]]:
    values = np.array([float(row[c]) for c in features], dtype=float)
    inner = _unwrap(model)
    weights: np.ndarray
    if hasattr(inner, "feature_importances_"):
        weights = np.asarray(inner.feature_importances_, dtype=float)
        contrib = weights * np.abs(values)
    elif hasattr(inner, "coef_"):
        coef = np.asarray(inner.coef_, dtype=float).reshape(-1)
        if coef.shape[0] != values.shape[0]:
            coef = np.resize(coef, values.shape[0])
        contrib = coef * values
    else:
        contrib = values

    order = np.argsort(-np.abs(contrib))[:top_k]
    out: List[Dict[str, float]] = []
    for idx in order:
        name = features[int(idx)]
        out.append(
            {
                "feature": name,
                "value": float(values[int(idx)]),
                "contribution": float(contrib[int(idx)]),
            }
        )
    return out
