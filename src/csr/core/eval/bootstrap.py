"""Paired cluster bootstrap over users.

Resampling users with replacement is implemented as integer weights per user
(multiplicity), so every replicate scores both models on exactly the same rows.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from csr.core.eval.metrics import pr_auc, weighted_macro


def grouped_ap(df: pl.DataFrame, score: str, weight: np.ndarray | None = None) -> float:
    """PR-AUC per (target, origin), macro-averaged with weights = (weighted) positives."""
    vals, wts = [], []
    w_all = np.ones(df.height) if weight is None else weight
    idx = df.with_row_index("_i").group_by(["target", "origin"]).agg(pl.col("_i"))
    for rows in idx["_i"].to_list():
        rows = np.asarray(rows)
        y = df["y"].to_numpy()[rows]
        w = w_all[rows]
        vals.append(pr_auc(y, df[score].to_numpy()[rows], w))
        wts.append(float((w * y).sum()))
    return weighted_macro(vals, wts)


@dataclass
class PairedResult:
    a: float
    b: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    n_users: int


def paired_bootstrap(
    df: pl.DataFrame, score_a: str, score_b: str, n_boot: int = 1000, seed: int = 0
) -> PairedResult:
    """df needs columns user_id, target, origin, y, score_a, score_b."""
    rng = np.random.default_rng(seed)
    users, inv = np.unique(df["user_id"].to_numpy(), return_inverse=True)
    a0, b0 = grouped_ap(df, score_a), grouped_ap(df, score_b)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        mult = np.bincount(rng.integers(0, len(users), len(users)), minlength=len(users))
        w = mult[inv].astype(float)
        deltas[i] = grouped_ap(df, score_b, w) - grouped_ap(df, score_a, w)
    lo, hi = np.nanpercentile(deltas, [2.5, 97.5])
    p = 2 * min(np.mean(deltas <= 0), np.mean(deltas >= 0))
    return PairedResult(a0, b0, b0 - a0, float(lo), float(hi), float(min(1.0, p)), len(users))


def user_multiplicities(n_users: int, n_boot: int, seed: int = 0) -> np.ndarray:
    """(n_users, n_boot) resampling counts: column b says how often each user appears in replicate b."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_users, (n_boot, n_users))
    out = np.zeros((n_users, n_boot), dtype=np.float32)
    for b in range(n_boot):
        out[:, b] = np.bincount(draws[b], minlength=n_users)
    return out


def paired_from_replicates(a0: float, b0: float, rep_a: np.ndarray, rep_b: np.ndarray,
                           n_users: int) -> PairedResult:
    """Percentile CI and two-sided bootstrap p-value for b - a, from replicates on shared resamples."""
    deltas = np.asarray(rep_b) - np.asarray(rep_a)
    lo, hi = np.nanpercentile(deltas, [2.5, 97.5])
    p = 2 * min(np.nanmean(deltas <= 0), np.nanmean(deltas >= 0))
    return PairedResult(float(a0), float(b0), float(b0 - a0), float(lo), float(hi), float(min(1.0, p)), n_users)
