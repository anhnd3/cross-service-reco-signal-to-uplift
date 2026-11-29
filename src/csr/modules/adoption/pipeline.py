"""Orchestration of the A1 pipeline stages after the interim store exists (plan section 9).

    samples   per origin and outcome: eligible users, labels, embargo flag, cohort
    features  per origin: shared blocks for all eligible users, target blocks per outcome
    matrix    join samples with the blocks of an arm -> float32 matrix

Tiers (S1/S2/S3) are ``uhash < k`` filters of the all-user tables. Origins whose information
cutoff lies beyond the dev scope (days >= 1264) are refused unless the full index exists.
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import polars as pl

from csr.core.features.base import Ctx, compute_optimized
from csr.core.hashing import uhash_v1
from csr.modules.adoption.config_a1 import A1Config
from csr.modules.adoption.features import registry as R
from csr.modules.adoption.features.blocks import ntv
from csr.modules.adoption.labels import build_samples
from csr.modules.adoption.store import TIERS, Store

CHUNK_BUCKETS = 5  # features are built per slice of 5 uhash buckets (= S1 size): peak memory does not grow with the tier
META = ("user_id", "outcome_id", "origin", "cohort", "y_strict", "y_confirmed", "embargo_outcome", "split")


def origins_for(cfg: A1Config, scope: str, splits: tuple[str, ...] = ("train", "val")) -> list[int]:
    end = cfg.scope_end(scope)
    return [o for o in cfg.cal.all if cfg.split_of(o) in splits and cfg.win.cutoff_us(o) <= end * 86_400_000_000]


def sample_path(store: Store, tier: str, cfg: A1Config, oid: str, day: int) -> Path:
    return store.tier_dir(tier) / "samples" / cfg.label_hash(oid) / f"outcome={oid}" / f"origin={day}" / "part.pq"


def feature_path(store: Store, tier: str, cfg: A1Config, block: str, day: int, oid: str | None = None) -> Path:
    reg = R.storage_hash(cfg.vocab, cfg.win)
    base = store.tier_dir(tier) / "features" / reg
    sub = "shared" if oid is None else f"outcome={oid}"
    return base / sub / block / f"origin={day}"  # a directory of part-<first bucket>.pq slices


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


def run_features(store: Store, cfg: A1Config, tier: str, origins: list[int], blocks_only: tuple[str, ...] | None = None,
                 chunk: int = CHUNK_BUCKETS) -> list[dict]:
    """Per origin and slice of ``chunk`` uhash buckets, compute every block for the slice's users and write one part file."""
    lt = TIERS[tier]
    blocks = R.build_blocks(cfg.vocab, cfg.win)
    stats = []
    for d in origins:
        ctx = Ctx(d, cfg.win)
        per_oid = {oid: pl.read_parquet(sample_path(store, tier, cfg, oid, d), columns=["user_id"]).with_columns(
            uhash_v1(pl.col("user_id")).alias("_h")) for oid in cfg.outcomes}
        counts: dict[tuple, int] = {}
        for lo in range(0, lt, chunk):
            hi = min(lo + chunk, lt)
            src = store.source(hi, uhash_lo=lo)
            sel = {oid: u.filter((pl.col("_h") >= lo) & (pl.col("_h") < hi)).select("user_id") for oid, u in per_oid.items()}
            union = pl.concat(sel.values()).unique("user_id").sort("user_id")
            for name in R.SHARED:
                if blocks_only and name not in blocks_only:
                    continue
                df = compute_optimized(blocks[name], src, union, ctx)
                _write(df, feature_path(store, tier, cfg, name, d) / f"part-{lo:03d}.pq")
                counts[(name, None)] = counts.get((name, None), 0) + df.height
            for oid, od in cfg.outcomes.items():
                for name in R.PER_OUTCOME:
                    if blocks_only and name not in blocks_only:
                        continue
                    df = compute_optimized(blocks[name], src, sel[oid], ctx, od.domain)
                    _write(df, feature_path(store, tier, cfg, name, d, oid) / f"part-{lo:03d}.pq")
                    counts[(name, oid)] = counts.get((name, oid), 0) + df.height
        stats += [{"origin": d, "block": n, "outcome": o, "rows": r} for (n, o), r in counts.items()]
    return stats


def load_arm(store: Store, cfg: A1Config, tier: str, oid: str, origins: list[int], arm: str,
             neg_w: float = 1.0, seed: int = 17, full_origins: tuple[int, ...] = (),
             apply_drop: bool = True) -> tuple[pl.DataFrame, np.ndarray, list[str]]:
    """Join samples with the blocks of ``arm`` for the given origins. Returns (meta, X float32, columns).

    ``neg_w < 1`` keeps every positive and each negative with probability ``neg_w`` *before* the features are joined, so
    the full train matrix is never materialised (origins in ``full_origins`` are loaded whole: inner-val for early stopping).
    """
    names = R.arm_blocks(arm)
    for n in names:
        if n in R.NOT_BUILT:
            raise NotImplementedError(f"{arm}: {R.NOT_BUILT[n]}")
    metas, mats = [], []
    cols: list[str] = []
    for d in origins:
        s = pl.read_parquet(sample_path(store, tier, cfg, oid, d))
        if neg_w < 1.0 and d not in full_origins:
            rng = np.random.default_rng([seed, d, zlib.crc32(oid.encode()) % 10_000])
            keep = (s["y_strict"].to_numpy() == 1) | (rng.random(s.height) < neg_w)
            s = s.filter(pl.Series(keep))
        frames = {}
        for n in names:
            if n == "ntv":
                continue
            frames[n] = pl.read_parquet(feature_path(store, tier, cfg, n, d, None if n in R.SHARED else oid) / "*.pq")
        if "ntv" in names:
            frames["ntv"] = ntv(frames["act"], frames["tgt"], cfg.win.feature_days)
        x = s.select(*META)
        for n in names:
            x = x.join(frames[n], on="user_id", how="left")
        drop = set(R.drop_columns(oid)) if ("trans" in names and apply_drop) else set()
        cols = [c for c in x.columns if c not in META and c not in drop and R.column_keep(arm, c)]
        metas.append(x.select(*META))
        mats.append(x.select(cols).to_numpy(order="c").astype(np.float32, copy=False))
    return pl.concat(metas), np.concatenate(mats), cols
