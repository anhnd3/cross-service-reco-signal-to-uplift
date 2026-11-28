"""T-ECD raw parquet -> canonical events (csr.core.schema).

Column names below follow the dataset card; the timestamp column name and unit
are NOT documented there. Fill TS_COL / TS_UNIT after profiling check P1 (M0).
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from csr.core.schema import EVENT_SCHEMA

DOMAINS = ("marketplace", "retail", "offers", "payments")
TS_COL = "timestamp"  # TODO(P1): confirm name
TS_UNIT = "ms"        # TODO(P1): confirm unit / resolution (if day-only, embargo becomes 1 day)


def scan_domain(root: Path, domain: str, days: range | None = None) -> pl.LazyFrame:
    """Lazy scan of <root>/<domain>/events/{day:05d}.pq mapped to the canonical schema."""
    ev_dir = root / domain / "events"
    files = (
        [ev_dir / f"{d:05d}.pq" for d in days] if days is not None else sorted(ev_dir.glob("*.pq"))
    )
    lf = pl.scan_parquet([str(f) for f in files if f.exists()])
    names = lf.collect_schema().names()
    value = (pl.col("price") * pl.col("count").fill_null(1)) if "price" in names else pl.lit(None)
    return lf.select(
        pl.col("user_id").cast(EVENT_SCHEMA["user_id"]),
        pl.from_epoch(pl.col(TS_COL), time_unit=TS_UNIT).dt.replace_time_zone("UTC")
        .cast(EVENT_SCHEMA["ts"]).alias("ts"),
        pl.lit(domain).alias("domain"),
        pl.col("action_type").cast(pl.Utf8).alias("action"),
        (pl.col("item_id") if "item_id" in names else pl.lit(None)).cast(pl.Int64).alias("item_id"),
        pl.col("brand_id").cast(pl.Int64),
        value.cast(pl.Float32).alias("value"),
    )


def dev_subset(lf: pl.LazyFrame, keep_lt: int = 5, mod: int = 100) -> pl.LazyFrame:
    """Same users in every domain: keep users whose hash % mod < keep_lt."""
    return lf.filter(pl.col("user_id").hash(seed=0) % mod < keep_lt)
