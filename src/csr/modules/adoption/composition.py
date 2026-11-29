"""Eligible-population composition by first appearance (plan 17.1 / 18.2).

Reads only ``first_event`` and the half-day event tables: no outcome. A user is counted when active in
[c - W, c) and ``first_ts < c - B`` (the prior-outcome filter needs outcome events and is not applied, so the
same definition holds at every origin, test included). Groups: first_ts < ``split_day`` (old) and >= ``split_day`` (new).
"""
from __future__ import annotations

import polars as pl

from csr.core.features.base import Ctx, compute_optimized
from csr.core.time.windows import DAY_US
from csr.modules.adoption.config_a1 import A1Config
from csr.modules.adoption.features import registry as R
from csr.modules.adoption.store import TIERS, Store


def composition(store: Store, cfg: A1Config, tier: str, origins: list[int], split_day: int = 1196) -> pl.DataFrame:
    lt = TIERS[tier]
    first_ev = pl.read_parquet(store.index_dir / "first_event.parquet").filter(pl.col("uhash") < lt)
    elig_block = R.build_blocks(cfg.vocab, cfg.win)["elig"]
    src = store.source(lt)
    rows = []
    for d in origins:
        elig = compute_optimized(elig_block, src, None, Ctx(d, cfg.win))
        x = elig.join(first_ev.select("user_id", "first_ts"), on="user_id", how="inner").filter(
            pl.col("first_ts") < cfg.win.burn_in_us(d))
        new = x["first_ts"] >= split_day * DAY_US
        n, n_new = x.height, int(new.sum())
        rows.append({"origin": d, "split": cfg.split_of(d), "eligible_noprior": n, "new": n_new,
                     "share_new": n_new / n if n else 0.0})
    return pl.DataFrame(rows)
