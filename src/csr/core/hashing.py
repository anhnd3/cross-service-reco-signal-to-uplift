"""Stable, versioned user hash for sub-sampling (S1/S2 tiers).

``uhash_v1(user_id) = splitmix64(user_id) mod 100`` is implemented with explicit 64-bit integer
operations. It does not use ``pl.Expr.hash`` (its output may change between Polars versions) nor
Python's string ``hash``. A golden-value test pins the output. The same user gets the same bucket
in every domain and every stage.
"""
from __future__ import annotations

import polars as pl

VERSION = "uhash_v1"
_MASK = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15
_M1 = 0xBF58476D1CE4E5B9
_M2 = 0x94D049BB133111EB


def splitmix64_py(x: int) -> int:
    """Pure-Python reference (the golden-value test compares the Polars path against it)."""
    z = (x + _GAMMA) & _MASK
    z = ((z ^ (z >> 30)) * _M1) & _MASK
    z = ((z ^ (z >> 27)) * _M2) & _MASK
    return z ^ (z >> 31)


def uhash_v1_py(user_id: int) -> int:
    return splitmix64_py(int(user_id)) % 100


def uhash_v1(user_id: pl.Expr) -> pl.Expr:
    """Polars expression, bucket in 0..99. Arithmetic is on UInt64, which wraps modulo 2**64."""
    z = user_id.cast(pl.UInt64) + pl.lit(_GAMMA, dtype=pl.UInt64)
    z = z.xor(z // (1 << 30)) * pl.lit(_M1, dtype=pl.UInt64)  # a // 2**k == a >> k
    z = z.xor(z // (1 << 27)) * pl.lit(_M2, dtype=pl.UInt64)
    z = z.xor(z // (1 << 31))
    return (z % 100).cast(pl.UInt8).alias(VERSION)
