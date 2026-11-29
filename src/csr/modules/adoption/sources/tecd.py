"""T-ECD raw parquet -> canonical events (csr.core.schema).

Facts established by profiling P1 on the real files (docs/dataset_cards/tecd_profile.md):

* ``timestamp`` is ``Duration[us]`` since an undisclosed origin; its whole-day part equals the
  day number in the file name (``events/01082.pq`` -> 1082d ...). There is no wall-clock date, so
  we map it to ``EPOCH + duration`` (a fixed, arbitrary origin). Only relative time is meaningful.
  Resolution is microseconds, so a 12h embargo is representable (Q1).
* ``item_id`` is a prefixed string (``fmcg_292242``, ``nfmcg_14777696``, ``offer_83661``); the
  canonical Int64 id is the numeric suffix (unique inside a domain).
* events carry no ``brand_id``; it comes from ``<domain>/items.pq`` (retail, marketplace, offers).
* retail/marketplace events have ``subdomain``; offers has none; reviews has no ``action_type``.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import polars as pl

from csr.core.hashing import uhash_v1
from csr.core.schema import EVENT_SCHEMA

DOMAINS = ("marketplace", "retail", "offers")  # payments only exists in Full
TS_COL = "timestamp"
TS_UNIT = "us"
EPOCH = datetime(2000, 1, 1)  # arbitrary anchor for the anonymised Duration timestamps


def day_files(root: Path, domain: str, days: range | None = None) -> list[Path]:
    """Daily event files of a domain; reviews has no ``events/`` sub-folder."""
    ev_dir = root / domain if domain == "reviews" else root / domain / "events"
    if days is None:
        return sorted(ev_dir.glob("*.pq"))
    return [f for f in (ev_dir / f"{d:05d}.pq" for d in days) if f.exists()]


def scan_domain(
    root: Path, domain: str, days: range | None = None, with_brand: bool = False
) -> pl.LazyFrame:
    """Lazy scan of one domain mapped to the canonical schema.

    ``root`` is ``data/raw/tecd/dataset/small``. With ``with_brand`` the brand of each item is
    joined from ``<domain>/items.pq`` (only ``item_id`` and ``brand_id`` columns are read).
    """
    files = day_files(root, domain, days)
    if not files:
        raise FileNotFoundError(f"no event files for {domain} under {root}")
    lf = pl.scan_parquet([str(f) for f in files])
    names = lf.collect_schema().names()
    if with_brand and "item_id" in names:
        items = pl.scan_parquet(root / domain / "items.pq").select("item_id", "brand_id")
        lf = lf.join(items, on="item_id", how="left")
        names = lf.collect_schema().names()
    item = (
        pl.col("item_id").str.extract(r"(\d+)$").cast(pl.Int64)
        if "item_id" in names
        else pl.lit(None, dtype=pl.Int64)
    )
    brand = pl.col("brand_id") if "brand_id" in names else pl.lit(None, dtype=pl.Int64)
    action = pl.col("action_type") if "action_type" in names else pl.lit("review")
    return lf.select(
        pl.col("user_id").cast(EVENT_SCHEMA["user_id"]),
        (pl.lit(EPOCH) + pl.col(TS_COL)).dt.replace_time_zone("UTC").cast(EVENT_SCHEMA["ts"]).alias("ts"),
        pl.lit(domain).alias("domain"),
        action.cast(pl.Utf8).alias("action"),
        item.alias("item_id"),
        brand.cast(pl.Int64).alias("brand_id"),
        pl.lit(None, dtype=pl.Float32).alias("value"),
    )


def dev_subset(lf: pl.LazyFrame, keep_lt: int = 5) -> pl.LazyFrame:
    """Same users in every domain and stage: keep users whose ``uhash_v1`` bucket is < keep_lt."""
    return lf.filter(uhash_v1(pl.col("user_id")) < keep_lt)
