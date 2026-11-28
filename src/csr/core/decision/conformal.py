"""D5: conformal selection with FDR control (Jin & Candes, JMLR 2023), binary outcomes.

Select test rows whose unobserved y is 1. With nonconformity V = M*y - score and the test
pseudo-score -score, the conformal p-value of a test row reduces to

    p_j = (1 + #{calibration negatives with score >= s_j}) / (n_cal + 1)

and Benjamini-Hochberg at level alpha on {p_j} controls E[false selections / selections] <= alpha
when calibration and test rows are exchangeable. Time breaks exchangeability, which is what
H-D4 measures. Choosing alpha = 1 - p* makes the show set break even in expectation.
"""
from __future__ import annotations

import numpy as np


def conformal_pvalues(cal_score: np.ndarray, cal_y: np.ndarray, test_score: np.ndarray) -> np.ndarray:
    cal_score, cal_y = np.asarray(cal_score, float), np.asarray(cal_y)
    neg = np.sort(cal_score[cal_y == 0])
    n = len(cal_score)
    count_ge = len(neg) - np.searchsorted(neg, np.asarray(test_score, float), side="left")
    return (1.0 + count_ge) / (n + 1.0)


def benjamini_hochberg(pvals: np.ndarray, alpha: float) -> np.ndarray:
    pvals = np.asarray(pvals, float)
    m = len(pvals)
    order = np.argsort(pvals, kind="stable")
    passed = pvals[order] <= alpha * np.arange(1, m + 1) / m
    out = np.zeros(m, dtype=bool)
    if passed.any():
        k = np.flatnonzero(passed).max()
        out[order[: k + 1]] = True
    return out


def conformal_select(cal_score: np.ndarray, cal_y: np.ndarray, test_score: np.ndarray,
                     alpha: float) -> np.ndarray:
    return benjamini_hochberg(conformal_pvalues(cal_score, cal_y, test_score), alpha)


def fdp(select: np.ndarray, y: np.ndarray) -> float:
    s = np.asarray(select, bool)
    return float(((1 - np.asarray(y)[s]) .sum()) / max(1, s.sum()))
