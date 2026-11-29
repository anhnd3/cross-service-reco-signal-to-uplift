"""Post-hoc calibration report of exported scores (plan 19.2).

Scores are raw LightGBM log-odds trained on negatives kept with probability ``w``: the prior correction is
``logit + ln(w)``. For each (run, outcome, model) on the pooled val rows we report log loss, Brier score, the calibration
slope (logistic fit of y on the corrected logit), the calibration intercept at slope 1 (calibration-in-the-large) and the
ECE over 10 equal-frequency bins; each is given with and without the correction. No score is changed or refitted here.
"""

from __future__ import annotations

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def logloss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def slope_intercept(y: np.ndarray, z: np.ndarray, iters: int = 25) -> tuple[float, float]:
    """Logistic regression y ~ a + b z by Newton's method (2 parameters)."""
    a, b = 0.0, 1.0
    for _ in range(iters):
        p = _sigmoid(a + b * z)
        w = p * (1 - p) + 1e-12
        g = np.array([np.sum(y - p), np.sum((y - p) * z)])
        h = np.array([[np.sum(w), np.sum(w * z)], [np.sum(w * z), np.sum(w * z * z)]])
        step = np.linalg.solve(h + 1e-9 * np.eye(2), g)
        a, b = a + step[0], b + step[1]
        if np.max(np.abs(step)) < 1e-8:
            break
    return float(b), float(a)


def intercept_at_slope_one(y: np.ndarray, z: np.ndarray, iters: int = 25) -> float:
    a = 0.0
    for _ in range(iters):
        p = _sigmoid(a + z)
        step = np.sum(y - p) / (np.sum(p * (1 - p)) + 1e-12)
        a += step
        if abs(step) < 1e-9:
            break
    return float(a)


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    # Equal-frequency bins, but tied scores always share a bin (otherwise the result would depend on
    # the row order of the ties). Each distinct score is placed by the midpoint of its rank range.
    _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    mid = (np.cumsum(cnt) - cnt / 2.0) / len(y)
    b = np.minimum((mid * bins).astype(np.int64), bins - 1)[inv]
    tot = 0.0
    for k in range(bins):
        m = b == k
        if m.any():
            tot += m.sum() / len(y) * abs(float(p[m].mean()) - float(y[m].mean()))
    return float(tot)


def calib_metrics(y: np.ndarray, logit: np.ndarray, neg_w: float) -> dict:
    y = y.astype(np.float64)
    out = {"n": len(y), "pos": int(y.sum()), "prevalence": float(y.mean())}
    for tag, z in (("raw", logit), ("corrected", logit + np.log(neg_w))):
        p = _sigmoid(z)
        slope, icpt = slope_intercept(y, z)
        out[tag] = {
            "logloss": logloss(y, p),
            "brier": float(np.mean((p - y) ** 2)),
            "slope": slope,
            "intercept_with_slope": icpt,
            "citl": intercept_at_slope_one(y, z),
            "ece": ece(y, p),
            "mean_p": float(p.mean()),
        }
    return out
