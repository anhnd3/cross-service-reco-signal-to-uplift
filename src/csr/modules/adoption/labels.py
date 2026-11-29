"""Eligibility, labels, embargo flag and cohorts for one origin (plan sections 4.2, 4.3, 4.5).

Everything comes from three small inputs, so a sample table costs one scan of the half-day window:

* ``elig``       per-user window counts (features.blocks.Elig): the active set and the cohort inputs;
* ``first_ev``   user_id, first_ts                (index.first_event);
* ``first_out``  user_id, first_ts, second_ts     (index.first_outcome_<scope>) for one outcome.

At origin ``t`` (00:00 of day d), cutoff ``c = t - g``:

    eligible      first_ts < c - B, active in [c - W, c), no qualifying outcome with ts < c
    y_strict      first outcome in [t, t + H)                          (null if t + H > data end)
    embargo       first outcome in [c, t): stays in the population with y = 0 (E-dep, primary);
                  E-retro (sensitivity) drops these users at evaluation time
    y_confirmed   y_strict and a second outcome >= 24 h after the first, before t + H_eff
                  (null for the whole origin if t + H_eff > data end)
    cohort        naive (no target-domain event in W) | aware | highintent (thresholds from train only)
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import polars as pl

from csr.core.time.windows import DAY_US, Windows

COHORTS = ("naive", "aware", "highintent")


@dataclass(frozen=True)
class OutcomeDef:
    id: str  # A1, B1, B2
    task: str  # A (retail) or B (marketplace / offers): reported separately, never pooled
    domain: str
    action: str
    role: str = "primary"
    name: str = ""
    level: str | None = None  # None = event level; A2 (subcategory) is deferred


def label_def_hash(od: OutcomeDef, win: Windows, thresholds: dict, calendar: str) -> str:
    spec = {"outcome": [od.id, od.domain, od.action, od.level], "W": win.W_days, "B": win.B_days, "H": win.H_days,
            "g_hours": win.embargo_hours, "confirm_extra": win.confirm_extra_days, "confirm_gap_h": win.confirm_gap_hours,
            "thresholds": thresholds, "calendar": calendar, "version": "labels_v2"}
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]


def cohort_expr(od: OutcomeDef, click_threshold: int) -> pl.Expr:
    d = od.domain
    if d == "retail":
        high = (pl.col("atc_30_retail") > 0) | (pl.col("clk_30_retail") >= click_threshold)
    else:
        high = (pl.col(f"clk_30_{d}") >= click_threshold) | (pl.col(f"like_30_{d}") > 0)
    return (
        pl.when(pl.col(f"n_{d}") == 0).then(pl.lit("naive"))
        .when(high).then(pl.lit("highintent"))
        .otherwise(pl.lit("aware"))
    ).alias("cohort")


def build_samples(elig: pl.DataFrame, first_ev: pl.DataFrame, first_out: pl.DataFrame, od: OutcomeDef,
                  day: int, win: Windows, data_end_day: int, click_threshold: int, split: str) -> pl.DataFrame:
    t, c = win.origin_us(day), win.cutoff_us(day)
    if c > data_end_day * DAY_US:
        raise PermissionError(
            f"origin {day}: information cutoff is beyond day {data_end_day}; the locked-test window needs the full "
            "index, which requires the frozen pre-registration (tag a1-prereg)")
    end = data_end_day * DAY_US
    h_us, h_eff_us = win.H_days * DAY_US, win.h_eff_days * DAY_US
    x = (
        elig.join(first_ev.select("user_id", "first_ts"), on="user_id", how="inner")
        .filter(pl.col("first_ts") < win.burn_in_us(day))  # burn-in; active is implied by the window table
        .join(first_out.select("user_id", pl.col("first_ts").alias("fo_ts"), pl.col("second_ts").alias("so_ts")),
              on="user_id", how="left")
        .filter(pl.col("fo_ts").is_null() | (pl.col("fo_ts") >= c))  # no qualifying outcome before c
    )
    fo, so = pl.col("fo_ts"), pl.col("so_ts")
    pos = (fo >= t) & (fo < t + h_us)
    strict_ok, conf_ok = t + h_us <= end, t + h_eff_us <= end
    return x.select(
        pl.col("user_id").cast(pl.Int64),
        pl.lit(od.id).alias("outcome_id"),
        pl.lit(day, dtype=pl.Int32).alias("origin"),
        cohort_expr(od, click_threshold),
        (pos.fill_null(False).cast(pl.Int8) if strict_ok else pl.lit(None, dtype=pl.Int8)).alias("y_strict"),
        ((pos & (so < t + h_eff_us)).fill_null(False).cast(pl.Int8) if conf_ok else pl.lit(None, dtype=pl.Int8)).alias("y_confirmed"),
        ((fo >= c) & (fo < t)).fill_null(False).cast(pl.Int8).alias("embargo_outcome"),
        pl.lit(split).alias("split"),
    ).sort("user_id")
