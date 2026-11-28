"""Eligibility and first-observed adoption labels (strict / lenient / confirmed).

A sample is (user_id, target, origin). See section 4 of the article-1 deep-dive doc.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import polars as pl

from csr.core.time.windows import Windows


@dataclass(frozen=True)
class LabelDef:
    # domain -> actions that count as a strict positive (order, transaction, partner transition)
    strict: dict[str, tuple[str, ...]]
    # extra actions that make a positive "lenient" (engaged with the target)
    lenient_extra: tuple[str, ...] = ("click", "add_to_cart")
    # confirmed = strict and >= this many strict events in [t, t + H + extra)
    confirmed_min_events: int = 2
    targets: tuple[str, ...] = field(default=())

    def actions(self, target: str, kind: str) -> tuple[str, ...]:
        base = self.strict[target]
        if kind in ("strict", "confirmed"):
            return base
        if kind == "lenient":
            return base + self.lenient_extra
        raise ValueError(kind)


def _positives(events: pl.DataFrame, target: str, actions: tuple[str, ...]) -> pl.DataFrame:
    return events.filter((pl.col("domain") == target) & pl.col("action").is_in(list(actions))).select(
        "user_id", "ts"
    )


def build_samples(
    events: pl.DataFrame,
    origins: list[datetime],
    ldef: LabelDef,
    win: Windows,
    label: str = "strict",
    eligibility_label: str = "lenient",
) -> pl.DataFrame:
    """Return (user_id, target, origin, y) for every eligible user, adopters AND non-adopters."""
    first_seen = events.group_by("user_id").agg(pl.col("ts").min().alias("first_ts"))
    out = []
    for target in ldef.targets:
        elig_pos = (
            _positives(events, target, ldef.actions(target, eligibility_label))
            .group_by("user_id")
            .agg(pl.col("ts").min().alias("first_pos"))
        )
        lab_pos = _positives(events, target, ldef.actions(target, label))
        for t in origins:
            lo, hi = t - win.W, t - win.g
            active = (
                events.filter((pl.col("ts") >= lo) & (pl.col("ts") <= hi))
                .select("user_id")
                .unique()
                .join(first_seen, on="user_id")
                .filter(pl.col("first_ts") <= t - win.B)
                .join(elig_pos, on="user_id", how="left")
                # risk set: never had a positive with this target before t
                .filter(pl.col("first_pos").is_null() | (pl.col("first_pos") >= t))
                .select("user_id")
            )
            in_h = lab_pos.filter((pl.col("ts") >= t) & (pl.col("ts") < t + win.H))
            y = in_h.group_by("user_id").agg(pl.len().alias("n_h"))
            if label == "confirmed":
                conf = (
                    lab_pos.filter((pl.col("ts") >= t) & (pl.col("ts") < t + win.confirm))
                    .group_by("user_id")
                    .agg(pl.len().alias("n_c"))
                )
                y = (
                    y.join(conf, on="user_id", how="inner")
                    .filter(pl.col("n_c") >= ldef.confirmed_min_events)
                    .select("user_id", "n_h")
                )
            s = active.join(y.select("user_id", "n_h"), on="user_id", how="left").select(
                "user_id",
                pl.lit(target).alias("target"),
                pl.lit(t).cast(pl.Datetime("ms", "UTC")).alias("origin"),
                (pl.col("n_h").fill_null(0) > 0).cast(pl.Int8).alias("y"),
            )
            out.append(s)
    return pl.concat(out).sort(["target", "origin", "user_id"])
