"""Half-day aggregate tables from the interim events (plan section 9.1).

``halfday``         (user_id, hd, subdomain, action): n, min_ts, max_ts   (additive counts, min/max)
``halfday_entity``  (user_id, hd, item_id)                                (distinct item counts)

``hd = ts // 43.2e9``: an hd bucket lies inside one day (``day = hd // 2``) and every window
``[c - k, c)`` of the plan is a union of whole buckets. Both tables carry ``uhash`` and are sorted
by ``(uhash, user_id, hd)``; ``domain`` and ``day`` are Hive path columns.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from csr.core.time.windows import HD_US
from csr.modules.adoption.store import Store, part_path


def build_halfday(store: Store, days: range, domains: tuple[str, ...]) -> int:
    """Resumable: a (domain, day) whose half-day file exists is skipped. Returns files written."""
    written = 0
    for dom in domains:
        for d in days:
            dst_hd, dst_en = part_path(store.hd_dir, dom, d), part_path(store.ent_dir, dom, d)
            if dst_hd.exists() and dst_en.exists():
                continue
            ev = pl.read_parquet(part_path(store.events_dir, dom, d))
            ev = ev.with_columns((pl.col("ts") // HD_US).alias("hd"))
            hd = (
                ev.group_by("uhash", "user_id", "hd", "subdomain", "action")
                .agg(pl.len().cast(pl.UInt32).alias("n"), pl.col("ts").min().alias("min_ts"), pl.col("ts").max().alias("max_ts"))
                .sort("uhash", "user_id", "hd", "subdomain", "action")
            )
            en = ev.select("uhash", "user_id", "hd", "item_id").unique().sort("uhash", "user_id", "hd", "item_id")
            for df, dst in ((hd, dst_hd), (en, dst_en)):
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = Path(str(dst) + ".tmp")
                df.write_parquet(tmp, compression="zstd", row_group_size=100_000)
                tmp.rename(dst)
            written += 1
    return written
