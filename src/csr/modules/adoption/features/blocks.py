"""Feature blocks for article 1.

ActBlock  -> F_act: activity level, NOT split by domain (how active, not where).
DomainBlock -> per (domain, action, window) counts; per target j we take
    F_tgt = columns of domain j, F_src = columns of every other domain.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import polars as pl


@dataclass
class ActBlock:
    windows_days: tuple[int, ...] = (1, 7, 30, 90)
    name: str = "act"

    def compute(self, hist: pl.DataFrame, origin: datetime) -> pl.DataFrame:
        aggs = [
            (pl.col("ts") >= origin - timedelta(days=w)).sum().alias(f"act__n_{w}d")
            for w in self.windows_days
        ]
        aggs += [
            pl.col("ts").dt.date().n_unique().alias("act__active_days"),
            ((pl.lit(origin) - pl.col("ts").max()).dt.total_hours()).alias("act__recency_h"),
            pl.col("domain").n_unique().alias("act__n_domains"),
        ]
        return hist.group_by("user_id").agg(aggs)


@dataclass
class DomainBlock:
    windows_days: tuple[int, ...] = (7, 30, 90)
    name: str = "dom"

    def compute(self, hist: pl.DataFrame, origin: datetime) -> pl.DataFrame:
        frames = []
        for w in self.windows_days:
            f = (
                hist.filter(pl.col("ts") >= origin - timedelta(days=w))
                .group_by("user_id", "domain", "action")
                .agg(pl.len().alias("n"))
                .with_columns(
                    (pl.lit("d__") + pl.col("domain") + "__" + pl.col("action") + f"__{w}d").alias("k")
                )
                .pivot(on="k", index="user_id", values="n")
            )
            frames.append(f)
        spend = (
            hist.group_by("user_id", "domain")
            .agg(pl.col("value").cast(pl.Float64).fill_null(0).sum().alias("v"))
            .with_columns((pl.lit("d__") + pl.col("domain") + "__value__90d").alias("k"))
            .pivot(on="k", index="user_id", values="v")
        )
        out = spend
        for f in frames:
            out = out.join(f, on="user_id", how="full", coalesce=True)
        return out


def columns_for(all_cols: list[str], target: str, blocks: tuple[str, ...]) -> list[str]:
    """Pick feature columns for a target given blocks among {'act', 'tgt', 'src'}."""
    cols: list[str] = []
    if "act" in blocks:
        cols += [c for c in all_cols if c.startswith("act__")]
    if "tgt" in blocks:
        cols += [c for c in all_cols if c.startswith(f"d__{target}__")]
    if "src" in blocks:
        cols += [c for c in all_cols if c.startswith("d__") and not c.startswith(f"d__{target}__")]
    return cols


def source_columns(all_cols: list[str], target: str, source: str) -> list[str]:
    """F_src restricted to one source domain (for the transfer matrix, E1.2)."""
    assert source != target
    return [c for c in all_cols if c.startswith(f"d__{source}__")]
