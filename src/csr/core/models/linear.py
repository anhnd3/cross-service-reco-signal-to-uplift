"""Logistic regression baseline for Track Q (plan M2c): log1p, standardise, L2, C chosen on inner-val.

The transform is fitted on the training rows only: ``log1p(max(x, 0))``, missing values imputed with the training mean
(plus a missing-indicator for every column that has a missing value in training), then z-scored. No class weights; negatives may be
subsampled exactly like for LightGBM (the caller applies the prior correction ``+ ln w`` at export).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

from csr.core.models.lgbm import macro_ap

C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)


@dataclass
class Prep:
    mean: np.ndarray
    std: np.ndarray
    nan_cols: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> Prep:
        xl = np.log1p(np.maximum(x, 0))
        nan_cols = np.flatnonzero(np.isnan(xl).any(0))
        mean = np.nanmean(xl, axis=0)
        mean = np.where(np.isnan(mean), 0.0, mean)
        xi = np.where(np.isnan(xl), mean, xl)
        std = xi.std(0)
        return cls(mean.astype(np.float32), np.where(std > 0, std, 1.0).astype(np.float32), nan_cols)

    def transform(self, x: np.ndarray) -> np.ndarray:
        xl = np.log1p(np.maximum(x, 0))
        miss = np.isnan(xl[:, self.nan_cols]).astype(np.float32)
        xi = np.where(np.isnan(xl), self.mean, xl)
        return np.hstack([((xi - self.mean) / self.std).astype(np.float32), miss])


@dataclass
class LRFit:
    model: LogisticRegression
    prep: Prep
    C: float

    def predict_logit(self, x: np.ndarray) -> np.ndarray:
        return self.model.decision_function(self.prep.transform(x)).astype(np.float64)


def fit(x: np.ndarray, y: np.ndarray, C: float, seed: int = 17, prep: Prep | None = None) -> LRFit:
    prep = prep or Prep.fit(x)
    m = LogisticRegression(C=C, penalty="l2", solver="lbfgs", max_iter=300, tol=1e-5, random_state=seed)
    m.fit(prep.transform(x), y)
    return LRFit(m, prep, C)


def select_C(x_tr, y_tr, x_va, y_va, origin_va, seed: int = 17, grid: tuple[float, ...] = C_GRID) -> tuple[float, float, dict]:
    """Fit on inner-train for every C of the grid; return (best C, its macro AP on inner-val, AP per C). Ties go to the smaller C."""
    prep = Prep.fit(x_tr)
    xv = prep.transform(x_va)
    ap: dict[float, float] = {}
    for c in grid:
        f = fit(x_tr, y_tr, c, seed, prep)
        ap[c] = macro_ap(y_va, f.model.decision_function(xv), origin_va)
    best = max(grid, key=lambda c: (ap[c], -c))
    return best, ap[best], ap
