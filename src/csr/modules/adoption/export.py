"""Article-1 export consumed by article 2 (contract checked by `csr decision check-inputs`).

artifacts/runs/<run_id>/preds.parquet   one row per (user, target, origin, model, seed):
    user_id i64, target str, origin datetime, split {val, gap, test}, model str, seed i32,
    logit f64 (LightGBM raw_score), label_strict i8, label_confirmed i8, neg_w f64 in (0, 1]
artifacts/runs/<run_id>/value_ref.parquet   target, median_spend_30d, n_adopters (train period only)
"""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import polars as pl

from csr.core.time.split import TemporalSplit
from csr.core.time.windows import Windows
from csr.modules.adoption.labels import LabelDef

SPEND_DAYS = 30


def value_ref(events: pl.DataFrame, ldef: LabelDef, split: TemporalSplit, win: Windows) -> pl.DataFrame:
    """Median target-domain spend in the 30 days after first strict adoption.

    Uses train-period adopters only, and only those whose 30-day spend window closes
    before the first val origin, so no val/test information reaches article 2's E2.9.
    First adoption must follow >= B days of observed history, as in eligibility.
    """
    lo, hi = min(split.train), min(split.val) - timedelta(days=SPEND_DAYS)
    first_seen = events.group_by("user_id").agg(pl.col("ts").min().alias("first_ts"))
    rows = []
    for target in ldef.targets:
        dom = events.filter(pl.col("domain") == target)
        firsts = (
            dom.filter(pl.col("action").is_in(list(ldef.actions(target, "strict"))))
            .group_by("user_id").agg(pl.col("ts").min().alias("t0"))
            .join(first_seen, on="user_id")
            .filter((pl.col("t0") >= lo) & (pl.col("t0") < hi)
                    & (pl.col("first_ts") <= pl.col("t0") - win.B))
        )
        spend = (
            dom.join(firsts.select("user_id", "t0"), on="user_id")
            .filter((pl.col("ts") >= pl.col("t0"))
                    & (pl.col("ts") < pl.col("t0") + timedelta(days=SPEND_DAYS)))
            .group_by("user_id").agg(pl.col("value").cast(pl.Float64).fill_null(0).sum().alias("s"))
        )
        rows.append({"target": target, "median_spend_30d": spend["s"].median() if spend.height else None,
                     "n_adopters": firsts.height})
    return pl.DataFrame(rows, schema={"target": pl.Utf8, "median_spend_30d": pl.Float64,
                                      "n_adopters": pl.Int64})


def write_export(run_dir: Path, preds: pl.DataFrame, vref: pl.DataFrame) -> None:
    preds.write_parquet(run_dir / "preds.parquet")
    vref.write_parquet(run_dir / "value_ref.parquet")
