"""Point-in-time feature contract (plan sections 4.1 and 9.1).

A feature block never receives unfiltered data. Core slices the data to the history window
``[c - W, c)`` *before* a block sees it, on both implementation paths:

* ``raw``       reference: filter the **events** to the window, then compute directly;
* ``optimized`` production: read the half-day aggregate tables (``hd``, ``ent``) of the window,
  and, for order-dependent blocks, the day-pruned event partitions.

Because the guard lives here, the leakage canary only needs to exercise this module. Each block
must give identical results on both paths (parity tests).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

import polars as pl

from csr.core.time.windows import DAY_US, Windows


@dataclass(frozen=True)
class Ctx:
    """One prediction origin: day number and window parameters."""

    day: int
    win: Windows

    @property
    def c(self) -> int:
        return self.win.cutoff_us(self.day)

    def bounds(self, k_days: int | None = None) -> tuple[int, int]:
        return self.win.history_us(self.day, k_days)

    def hd_bounds(self, k_days: int | None = None) -> tuple[int, int]:
        return self.win.hd_bounds(self.day, k_days)


@dataclass(frozen=True)
class Source:
    """Unfiltered lazy tables of one data store (users may already be restricted to a tier)."""

    events: pl.LazyFrame  # user_id, ts (us), domain, subdomain, action, item_id (+ hive: day)
    hd: pl.LazyFrame  # user_id, hd, domain, subdomain, action, n, min_ts, max_ts
    ent: pl.LazyFrame  # user_id, hd, domain, item_id (distinct per user, bucket, domain)


def window_events(events: pl.LazyFrame | pl.DataFrame, ctx: Ctx, k_days: int | None = None):
    """Raw-path guard: events with ts in [c - k, c)."""
    lo, hi = ctx.bounds(k_days)
    return events.filter((pl.col("ts") >= lo) & (pl.col("ts") < hi))


def _prune_days(lf: pl.LazyFrame, d_lo: int, d_hi: int) -> pl.LazyFrame:
    """Partition pruning on the hive column ``day`` when the table has one (inclusive bounds)."""
    if "day" in lf.collect_schema().names():
        return lf.filter((pl.col("day") >= d_lo) & (pl.col("day") <= d_hi))
    return lf


def window_tables(src: Source, ctx: Ctx) -> Source:
    """Optimized-path guard: bucket tables and events restricted to [c - W, c)."""
    h_lo, h_hi = ctx.hd_bounds()
    lo, hi = ctx.bounds()
    d_lo, d_hi = lo // DAY_US, (hi - 1) // DAY_US
    inb = (pl.col("hd") >= h_lo) & (pl.col("hd") < h_hi)
    return Source(
        events=_prune_days(src.events, d_lo, d_hi).filter((pl.col("ts") >= lo) & (pl.col("ts") < hi)),
        hd=_prune_days(src.hd, d_lo, d_hi).filter(inb),
        ent=_prune_days(src.ent, d_lo, d_hi).filter(inb),
    )


class FeatureBlock(Protocol):
    name: str
    version: str
    shared: bool  # True: keyed by (user_id, origin); False: depends on the target, keyed with outcome_id

    def columns(self, target: str | None) -> list[str]: ...

    def raw(self, ev: pl.DataFrame, users: pl.DataFrame, ctx: Ctx, target: str | None) -> pl.DataFrame:
        """``ev`` holds only events in [c - W, c); one output row per user in ``users``."""
        ...

    def optimized(self, win: Source, users: pl.DataFrame, ctx: Ctx, target: str | None) -> pl.DataFrame:
        """``win`` is already restricted to [c - W, c); one output row per user in ``users``."""
        ...


def compute_raw(block: FeatureBlock, events: pl.LazyFrame | pl.DataFrame, users: pl.DataFrame,
                ctx: Ctx, target: str | None = None) -> pl.DataFrame:
    ev = window_events(events, ctx)
    ev = ev.collect() if isinstance(ev, pl.LazyFrame) else ev
    return block.raw(ev, users, ctx, target)


def compute_optimized(block: FeatureBlock, src: Source, users: pl.DataFrame, ctx: Ctx,
                      target: str | None = None) -> pl.DataFrame:
    return block.optimized(window_tables(src, ctx), users, ctx, target)


# ---------------------------------------------------------------------------------------------
# Legacy Datetime-frame slice, still used by the sequence builder (Track M).
# ---------------------------------------------------------------------------------------------
def history_slice(events: pl.DataFrame, origin: datetime, win: Windows) -> pl.DataFrame:
    """Events usable as features for ``origin``: ts in the half-open ``[origin - g - W, origin - g)``."""
    c = origin - win.g
    return events.filter((pl.col("ts") >= c - win.W) & (pl.col("ts") < c))
