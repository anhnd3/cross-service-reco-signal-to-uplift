"""Show/no-show rules D0-D3. Every rule returns a boolean mask over decision rows.

Rows are (user, target, origin) pairs. Rules that look at a user's other targets (top-K) or at
a target's other users (top-q%) take the grouping arrays explicitly, so nothing is implicit.
"""
from __future__ import annotations

import numpy as np

from csr.core.decision.utility import best_cut, p_star, threshold_sweep


def bayes_threshold(p: np.ndarray, r: float) -> np.ndarray:
    """D1 on raw sigmoid scores, D2 on calibrated probabilities: show iff p > r / (1 + r)."""
    return np.asarray(p, float) > p_star(r)


def value_threshold(p: np.ndarray, r: float, b_rel: np.ndarray) -> np.ndarray:
    """E2.9: show iff p * b_j > c (1 - p), i.e. p > r / (b_rel + r)."""
    b_rel = np.asarray(b_rel, float)
    return np.asarray(p, float) > r / (b_rel + r)


def _rank_within(score: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """0-based rank of each row inside its key group, highest score first, stable ties."""
    score = np.asarray(score, float)
    order = np.lexsort((-score, keys))
    sorted_keys = keys[order]
    start = np.r_[0, np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1]
    group_start = np.repeat(start, np.diff(np.r_[start, len(order)]))
    ranks = np.empty(len(score), dtype=int)
    ranks[order] = np.arange(len(order)) - group_start
    return ranks


def topk_per_user(score: np.ndarray, user_origin: np.ndarray, k: int) -> np.ndarray:
    """D0a: every (user, origin) gets exactly min(k, #targets) shows, whatever the cost."""
    return _rank_within(score, np.asarray(user_origin)) < k


def topq_per_target(score: np.ndarray, target_origin: np.ndarray, q: float) -> np.ndarray:
    """D0b: within each (target, origin), show the top q fraction of users (campaign style)."""
    keys = np.asarray(target_origin)
    ranks = _rank_within(score, keys)
    _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    return ranks < np.ceil(q * counts[inv])


def tune_threshold(score: np.ndarray, y: np.ndarray, r: float) -> float:
    """D1t: the raw-score cut that maximises utility on validation rows for this r.

    Exact search over every distinct score (threshold_sweep); returns +inf when showing nobody
    is best. Works on any monotone score, so it never needs calibration, only re-tuning per r.
    """
    return best_cut(threshold_sweep(score, y, p_star(r)))


def capacity(p: np.ndarray, r: float, budget: int) -> np.ndarray:
    """D3: among rows above p*, keep the `budget` highest. Unit cost per show, so greedy is optimal."""
    p = np.asarray(p, float)
    ok = p > p_star(r)
    if ok.sum() <= budget:
        return ok
    idx = np.flatnonzero(ok)
    keep = idx[np.argsort(-p[idx], kind="stable")[:budget]]
    out = np.zeros(len(p), dtype=bool)
    out[keep] = True
    return out
