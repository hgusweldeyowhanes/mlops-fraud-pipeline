"""Picklable sklearn estimators shared between trainer and serving."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class ScaledLogisticRegression(ClassifierMixin, BaseEstimator):
    """StandardScaler + LogisticRegression accepting `sample_weight` directly for ensembles."""

    _estimator_type = "classifier"

    def __init__(self, max_iter: int = 500, class_weight: str | None = "balanced", C: float = 1.0) -> None:
        self.max_iter = max_iter
        self.class_weight = class_weight
        self.C = C

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "ScaledLogisticRegression":
        self.scaler_ = StandardScaler()
        Xs = self.scaler_.fit_transform(X)
        self.clf_ = LogisticRegression(
            max_iter=self.max_iter,
            class_weight=self.class_weight,
            C=self.C,
        )
        self.clf_.fit(Xs, y, sample_weight=sample_weight)
        self.classes_ = self.clf_.classes_
        self.coef_ = self.clf_.coef_
        self.intercept_ = self.clf_.intercept_
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.clf_.predict_proba(self.scaler_.transform(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.clf_.predict(self.scaler_.transform(X))
