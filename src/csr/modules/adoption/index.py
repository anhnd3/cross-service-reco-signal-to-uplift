"""User-level indexes built once from the interim events (plan sections 9.1 and 10).

``first_event.parquet``            user_id, first_ts   first observed event over retail/marketplace/offers
``first_outcome_<scope>.parquet``  outcome_id, user_id, first_ts, first_item_id, second_ts

``second_ts`` is the earliest outcome event at least 24 h after the first one (null if none); it
defines the ``confirmed`` label without reading any per-origin data.

**Locked-test guard.** ``scope="dev"`` reads outcome events of days < 1264 only (the label window of
the locked test starts there), so no outcome statistic can see test labels. ``scope="full"``
reads everything and is refused unless the pre-registration is frozen (``prereg_frozen``).
"""
from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from csr.core.time.windows import DAY_US
from csr.modules.adoption.store import Store


def prereg_frozen(repo: Path) -> bool:
    """G3a: the pre-registration is frozen when git tag ``a1-prereg`` exists."""
    import subprocess

    try:
        out = subprocess.check_output(["git", "-C", str(repo), "tag", "--list", "a1-prereg"], text=True)
    except Exception:
        return False
    return "a1-prereg" in out.split()


def build_first_event(store: Store) -> pl.DataFrame:
    df = (
        store.events().group_by("user_id").agg(pl.col("ts").min().alias("first_ts"),
                                              pl.col("uhash").first())
        .sort("uhash", "user_id").collect(engine="streaming")
    )
    store.index_dir.mkdir(parents=True, exist_ok=True)
    df.write_parquet(store.index_dir / "first_event.parquet", compression="zstd")
    return df


def build_first_outcome(store: Store, outcomes: dict[str, tuple[str, str]], scope: str,
                        repo: Path | None = None, confirm_gap_us: int = DAY_US, end_day: int = 1264) -> pl.DataFrame:
    """``outcomes``: outcome_id -> (domain, action). ``end_day``: exclusive end of the scope (dev: 1264, full: 1309)."""
    if scope not in ("dev", "full"):
        raise ValueError(scope)
    if scope == "full" and not (repo and prereg_frozen(repo)):
        raise PermissionError("full outcome index reads the locked-test label window; tag `a1-prereg` is missing")
    end = end_day
    parts = []
    for oid, (dom, action) in outcomes.items():
        ev = (
            store.events(day_hi=end - 1).filter((pl.col("domain") == dom) & (pl.col("action") == action))
            .select("uhash", "user_id", "ts", "item_id").collect(engine="streaming")
        )
        assert ev.height == 0 or int(ev["ts"].max()) < end * DAY_US
        first = (
            ev.sort("user_id", "ts").group_by("user_id", maintain_order=True)
            .agg(pl.col("uhash").first(), pl.col("ts").first().alias("first_ts"), pl.col("item_id").first().alias("first_item_id"))
        )
        second = (
            ev.join(first.select("user_id", "first_ts"), on="user_id")
            .filter(pl.col("ts") >= pl.col("first_ts") + confirm_gap_us)
            .group_by("user_id").agg(pl.col("ts").min().alias("second_ts"))
        )
        parts.append(first.join(second, on="user_id", how="left").with_columns(pl.lit(oid).alias("outcome_id")))
    df = pl.concat(parts).select("outcome_id", "uhash", "user_id", "first_ts", "first_item_id", "second_ts") \
        .sort("outcome_id", "uhash", "user_id")
    store.index_dir.mkdir(parents=True, exist_ok=True)
    df.write_parquet(store.index_dir / f"first_outcome_{scope}.parquet", compression="zstd")
    (store.index_dir / f"first_outcome_{scope}.json").write_text(
        json.dumps({"scope": scope, "events_before_day": end, "outcomes": {k: list(v) for k, v in outcomes.items()}}))
    return df
