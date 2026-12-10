"""X6 E4: exact Shapley values and the Shapley interaction index of a value function on the 2^5 subsets of 5 units (docs/prereg/a1_x6_signal_ext.md section 9).

``v`` has the last axis of size 32: ``v[..., mask]`` = macro AP of the model that contains the units whose bits are set in ``mask`` (bit i = unit i, U1 .. U5); ``v[..., 0]`` is the base (Q2L).
Works on a single vector or on a stack of bootstrap replicates ``[B, 32]``. The Shapley values sum to ``v[..., 31] - v[..., 0]`` (efficiency; asserted by a test).
"""

from __future__ import annotations

from math import factorial

import numpy as np

N = 5
FULL = (1 << N) - 1


def _bits(mask: int) -> int:
    return bin(mask).count("1")


def shapley(v: np.ndarray, n: int = N) -> np.ndarray:
    """Shapley value of each unit: ``[..., n]``."""
    v = np.asarray(v, dtype=np.float64)
    out = np.zeros((*v.shape[:-1], n))
    for i in range(n):
        for s in range(1 << n):
            if s >> i & 1:
                continue
            k = _bits(s)
            w = factorial(k) * factorial(n - k - 1) / factorial(n)
            out[..., i] += w * (v[..., s | 1 << i] - v[..., s])
    return out


def interaction(v: np.ndarray, n: int = N) -> np.ndarray:
    """Shapley interaction index (Grabisch and Roubens) of each pair: ``[..., n, n]``, symmetric, zero diagonal. Positive = synergy, negative = redundancy."""
    v = np.asarray(v, dtype=np.float64)
    out = np.zeros((*v.shape[:-1], n, n))
    for i in range(n):
        for j in range(i + 1, n):
            acc = np.zeros(v.shape[:-1])
            for s in range(1 << n):
                if s >> i & 1 or s >> j & 1:
                    continue
                k = _bits(s)
                w = factorial(k) * factorial(n - k - 2) / factorial(n - 1)
                acc = acc + w * (v[..., s | 1 << i | 1 << j] - v[..., s | 1 << i] - v[..., s | 1 << j] + v[..., s])
            out[..., i, j] = out[..., j, i] = acc
    return out


def pairwise(v: np.ndarray, n: int = N) -> np.ndarray:
    """Plain pairwise term ``v(ij) - v(i) - v(j) + v(base)``: ``[..., n, n]``."""
    v = np.asarray(v, dtype=np.float64)
    out = np.zeros((*v.shape[:-1], n, n))
    for i in range(n):
        for j in range(i + 1, n):
            out[..., i, j] = out[..., j, i] = v[..., 1 << i | 1 << j] - v[..., 1 << i] - v[..., 1 << j] + v[..., 0]
    return out


def contrasts(v: np.ndarray, n: int = N) -> dict[str, np.ndarray]:
    """The 10 paired contrasts of the registered fallback: ``top_minus_i = v(all) - v(all without i)`` and ``base_plus_i = v({i}) - v(base)``; each ``[...]``."""
    v = np.asarray(v, dtype=np.float64)
    full = (1 << n) - 1
    return {**{f"top_minus_U{i + 1}": v[..., full] - v[..., full ^ (1 << i)] for i in range(n)}, **{f"base_plus_U{i + 1}": v[..., 1 << i] - v[..., 0] for i in range(n)}}


def ci(reps: np.ndarray, lo: float = 2.5, hi: float = 97.5) -> tuple[np.ndarray, np.ndarray]:
    return np.nanpercentile(reps, lo, axis=0), np.nanpercentile(reps, hi, axis=0)


def mask_columns(mask: int) -> str:
    return f"lat{mask:02d}"


def contrast_masks(n: int = N) -> list[int]:
    """The subsets needed by the fallback: base, top, top without each unit, each single unit (12 masks)."""
    full = (1 << n) - 1
    return sorted({0, full, *[full ^ (1 << i) for i in range(n)], *[1 << i for i in range(n)]})
