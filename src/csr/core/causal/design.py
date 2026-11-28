"""Stratified random split shared by every article that touches the same randomized dataset.

Articles 2 and 3 must score Criteo on the same test rows, so the split is a pure function of
(row order, strata, fractions, seed) and lives in core. Row order is the order of the raw file.
One uniform draw per row, then rows are ranked inside each stratum: the result does not depend
on how strata are iterated, and adding a stratum never reshuffles the others.
"""
from __future__ import annotations

import numpy as np

SPLITS = ("train", "val", "test")


def stratified_split(strata: np.ndarray, fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
                     seed: int = 17) -> np.ndarray:
    """Return an array of "train" / "val" / "test" labels, stratified by `strata`."""
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("fractions must sum to 1")
    strata = np.asarray(strata)
    n = len(strata)
    u = np.random.default_rng(seed).random(n)
    order = np.lexsort((u, strata))
    sorted_strata = strata[order]
    start = np.r_[0, np.flatnonzero(sorted_strata[1:] != sorted_strata[:-1]) + 1]
    size = np.diff(np.r_[start, n])
    first = np.repeat(start, size)
    count = np.repeat(size, size)
    frac_rank = np.empty(n)
    frac_rank[order] = (np.arange(n) - first) / count
    edges = np.cumsum(fractions)[:-1]
    return np.asarray(SPLITS, dtype=object)[np.searchsorted(edges, frac_rank, side="right")].astype(str)
