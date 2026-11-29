"""Orchestration of the A1 pipeline stages after the interim store exists (plan section 9).

    samples   per origin and outcome: eligible users, labels, embargo flag, cohort
    features  per origin: shared blocks for all eligible users, target blocks per outcome
    matrix    join samples with the blocks of an arm -> float32 matrix

Tiers (S1/S2/S3) are ``uhash < k`` filters of the all-user tables. Origins whose information
cutoff lies beyond the dev scope (days >= 1264) are refused unless the full index exists.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from csr.core.features.base import Ctx, compute_optimized
from csr.modules.adoption.config_a1 import A1Config
from csr.modules.adoption.features import registry as R
from csr.modules.adoption.features.blocks import ntv
from csr.modules.adoption.labels import build_samples
from csr.modules.adoption.store import TIERS, Store

META = ("user_id", "outcome_id", "origin", "cohort", "y_strict", "y_confirmed", "embargo_outcome", "split")


def origins_for(cfg: A1Config, scope: str, splits: tuple[str, ...] = ("train", "val")) -> list[int]:
    end = cfg.scope_end(scope)
    return [o for o in cfg.cal.all if cfg.split_of(o) in splits and cfg.win.cutoff_us(o) <= end * 86_400_000_000]


def sample_path(store: Store, tier: str, cfg: A1Config, oid: str, day: int) -> Path:
    return store.tier_dir(tier) / "samples" / cfg.label_hash(oid) / f"outcome={oid}" / f"origin={day}" / "part.pq"


def feature_path(store: Store, tier: str, cfg: A1Config, block: str, day: int, oid: str | None = None) -> Path:
    reg = R.registry_hash(cfg.vocab, cfg.win)
    base = store.tier_dir(tier) / "features" / reg
    sub = "shared" if oid is None else f"outcome={oid}"
    return base / sub / block / f"origin={day}" / "part.pq"


def _write(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path, compression="zstd")


def run_samples(store: Store, cfg: A1Config, tier: str, origins: list[int], scope: str = "dev") -> list[dict]:
    lt = TIERS[tier]
    blocks = R.build_blocks(cfg.vocab, cfg.win)
    first_ev = pl.read_parquet(store.index_dir / "first_event.parquet").filter(pl.col("uhash") < lt)
    first_out = pl.read_parquet(store.index_dir / f"first_outcome_{scope}.parquet").filter(pl.col("uhash") < lt)
    src = store.source(lt)
    stats = []
    for d in origins:
        ctx = Ctx(d, cfg.win)
        elig = compute_optimized(blocks["elig"], src, None, ctx)
        for oid, od in cfg.outcomes.items():
            s = build_samples(elig, first_ev, first_out.filter(pl.col("outcome_id") == oid), od, d, cfg.win,
                              cfg.scope_end(scope), cfg.click_threshold[oid], cfg.split_of(d))
            _write(s, sample_path(store, tier, cfg, oid, d))
            stats.append({"outcome": oid, "origin": d, "active": elig.height, "eligible": s.height,
                          "pos": int(s["y_strict"].sum() or 0), "embargo": int(s["embargo_outcome"].sum())})
    return stats


def run_features(store: Store, cfg: A1Config, tier: str, origins: list[int], blocks_only: tuple[str, ...] | None = None) -> list[dict]:
    lt = TIERS[tier]
    blocks = R.build_blocks(cfg.vocab, cfg.win)
    src = store.source(lt)
    stats = []
    for d in origins:
        ctx = Ctx(d, cfg.win)
        per_oid = {oid: pl.read_parquet(sample_path(store, tier, cfg, oid, d), columns=["user_id"]) for oid in cfg.outcomes}
        union = pl.concat(per_oid.values()).unique("user_id").sort("user_id")
        for name in R.SHARED:
            if blocks_only and name not in blocks_only:
                continue
            df = compute_optimized(blocks[name], src, union, ctx)
            _write(df, feature_path(store, tier, cfg, name, d))
            stats.append({"origin": d, "block": name, "rows": df.height, "cols": df.width - 1})
        for oid, od in cfg.outcomes.items():
            for name in R.PER_OUTCOME:
                if blocks_only and name not in blocks_only:
                    continue
                df = compute_optimized(blocks[name], src, per_oid[oid], ctx, od.domain)
                _write(df, feature_path(store, tier, cfg, name, d, oid))
                stats.append({"origin": d, "outcome": oid, "block": name, "rows": df.height, "cols": df.width - 1})
    return stats


def load_arm(store: Store, cfg: A1Config, tier: str, oid: str, origins: list[int], arm: str,
             extra_meta: tuple[str, ...] = ()) -> tuple[pl.DataFrame, np.ndarray, list[str]]:
    """Join samples with the blocks of ``arm`` for the given origins. Returns (meta, X float32, columns)."""
    names = R.ARMS[arm]
    for n in names:
        if n in R.NOT_BUILT:
            raise NotImplementedError(f"{arm}: {R.NOT_BUILT[n]}")
    metas, mats = [], []
    cols: list[str] = []
    for d in origins:
        s = pl.read_parquet(sample_path(store, tier, cfg, oid, d))
        frames = {}
        for n in names:
            if n == "ntv":
                continue
            p = feature_path(store, tier, cfg, n, d, None if n in R.SHARED else oid)
            frames[n] = pl.read_parquet(p)
        if "ntv" in names:
            frames["ntv"] = ntv(frames["act"], frames["tgt"], cfg.win.feature_days)
        x = s.select(*META, *extra_meta) if extra_meta else s.select(*META)
        for n in names:
            x = x.join(frames[n], on="user_id", how="left")
        cols = [c for c in x.columns if c not in META and c not in extra_meta]
        metas.append(x.select(*META, *extra_meta))
        mats.append(x.select(cols).to_numpy(order="c").astype(np.float32, copy=False))
    return pl.concat(metas), np.concatenate(mats), cols
