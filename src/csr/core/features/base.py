"""Point-in-time feature computation.

Feature blocks never see raw events directly: core slices events to
[origin - W, origin - g] *before* calling the block, so a block cannot look ahead
even if written carelessly. Leakage tests only need to check this one function.
"""
from __future__ import annotations

from datetime import datetime
from typing import Protocol

import polars as pl

from csr.core.time.windows import Windows


def history_slice(events: pl.DataFrame, origin: datetime, win: Windows) -> pl.DataFrame:
    """Events usable as features for `origin`: ts in [origin - W, origin - g]."""
    lo, hi = origin - win.W, origin - win.g
    return events.filter((pl.col("ts") >= lo) & (pl.col("ts") <= hi))


class FeatureBlock(Protocol):
    name: str

    def compute(self, hist: pl.DataFrame, origin: datetime) -> pl.DataFrame:
        """Return one row per user_id (plus feature columns) from the history slice."""
        ...


def compute_blocks(
    events: pl.DataFrame,
    origins: list[datetime],
    blocks: list[FeatureBlock],
    win: Windows,
) -> pl.DataFrame:
    """Run every block for every origin; output keyed by (user_id, origin)."""
    frames = []
    for t in origins:
        hist = history_slice(events, t, win)
        joined: pl.DataFrame | None = None
        for b in blocks:
            f = b.compute(hist, t)
            joined = f if joined is None else joined.join(f, on="user_id", how="full", coalesce=True)
        if joined is not None:
            frames.append(joined.with_columns(pl.lit(t).cast(pl.Datetime("ms", "UTC")).alias("origin")))
    out = pl.concat(frames, how="diagonal_relaxed")
    num = [c for c, d in out.schema.items() if c not in ("user_id", "origin") and d.is_numeric()]
    return out.with_columns(pl.col(num).fill_null(0))
