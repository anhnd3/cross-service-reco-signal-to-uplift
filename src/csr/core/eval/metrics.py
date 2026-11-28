"""Metrics for rare positives. All accept optional sample weights (used by the bootstrap)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def pr_auc(y: np.ndarray, s: np.ndarray, w: np.ndarray | None = None) -> float:
    if y.sum() == 0 or (w is not None and (w * y).sum() == 0):
        return float("nan")
    return float(average_precision_score(y, s, sample_weight=w))


def roc_auc(y: np.ndarray, s: np.ndarray, w: np.ndarray | None = None) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s, sample_weight=w))


def lift_at_k(y: np.ndarray, s: np.ndarray, k: float, w: np.ndarray | None = None) -> float:
    """Positive rate among the top-k fraction (by weight) divided by overall positive rate."""
    w = np.ones_like(s, dtype=float) if w is None else w.astype(float)
    order = np.argsort(-s, kind="stable")
    cw = np.cumsum(w[order])
    top = order[cw <= k * cw[-1]]
    if len(top) == 0:
        top = order[:1]
    base = (w * y).sum() / w.sum()
    return float(((w[top] * y[top]).sum() / w[top].sum()) / base) if base > 0 else float("nan")


def weighted_macro(values: list[float], weights: list[float]) -> float:
    """Macro average over (target, origin) groups, weighted by number of positives."""
    v, wt = np.asarray(values, float), np.asarray(weights, float)
    ok = ~np.isnan(v) & (wt > 0)
    return float((v[ok] * wt[ok]).sum() / wt[ok].sum()) if ok.any() else float("nan")
