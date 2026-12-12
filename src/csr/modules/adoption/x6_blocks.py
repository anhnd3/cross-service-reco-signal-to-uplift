"""X6 feature blocks (docs/prereg/a1_x6_signal_ext.md section 4), all outside the core registry (the storage hash of the core features is unchanged, a test asserts it).

* **V** ``rev_v1``  reviews in W (29 columns), windows 7 / 30 / 60 (no 1-day window).
* **L** ``long_v1`` lookback outside W (50 columns): retail, marketplace, reviews [c-180d, c-60d) and [c-365d, c-180d); offers [c-120d, c-60d). Range guard: hi <= c and no overlap with W.
* **R** ``rcpt_v1`` receipts in W (55 columns) and **R_nocat** ``rcpt_v1_nocat`` (26 columns, catalogue-matched rows removed).
* **S** ``sec_v1`` pseudo-sectors of brands (65 columns): spherical k-means K = 32 seed 17 on the brand embeddings, stored assignment with sha256.

Every block has its own ``spec.json`` under ``data/processed/a1/<tier>/features/<registry>/shared/<version>/`` and the loader refuses a block whose spec differs from the registered one.
Missing rule everywhere: 0 for counts and sums, NaN (null) for means, ratios, shares and recency, flag 0. All columns float32.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from csr.core.features.base import Ctx, window_events
from csr.core.hashing import uhash_v1
from csr.core.time.windows import DAY_US, HOUR_US
from csr.modules.adoption import x6_data as D

ROOT = D.ROOT
V_WINDOWS = (7, 30, 60)
R_WINDOWS = (7, 30, 60)
SENTINEL = "55cc577396e77d0e"
VERSIONS = {"V": "rev_v1", "L": "long_v1", "R": "rcpt_v1", "R_nocat": "rcpt_v1_nocat", "S": "sec_v1"}
CFG_DIR = ROOT / "configs" / "x6"
CAT_JSON, SETS_JSON, CLUSTER_JSON = CFG_DIR / "receipt_categories.json", CFG_DIR / "receipt_item_sets.json", CFG_DIR / "brand_clusters.json"
CLUSTER_PQ = ROOT / "data" / "processed" / "a1" / "brand_clusters_k32.parquet"
FULL_BRANDS = ROOT / "data" / "raw" / "tecd_full" / "dataset" / "full" / "brands.pq"
DUP_BRANDS = (37799, 60434, 65693, 146468, 185133, 240838)
K_CLUSTERS, KM_SEED, KM_ITERS = 32, 17, 100
HOURS = HOUR_US


def sha_list(x) -> str:
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ storage (spec per block, refuse on mismatch)
def block_dir(store, tier: str, reg: str, version: str) -> Path:
    return store.tier_dir(tier) / "features" / reg / "shared" / version


def origin_dir(store, tier: str, reg: str, version: str, day: int) -> Path:
    return block_dir(store, tier, reg, version) / f"origin={day}"


def ensure_spec(base: Path, spec: dict) -> None:
    base.mkdir(parents=True, exist_ok=True)
    meta = base / "spec.json"
    want = json.loads(json.dumps(spec))
    if meta.exists():
        assert json.loads(meta.read_text()) == want, f"the registered block on disk differs from the registered spec ({meta})"
    else:
        meta.write_text(json.dumps(want, indent=1))


def _write(df: pl.DataFrame, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    df.write_parquet(tmp, compression="zstd")
    tmp.rename(dst)


def load_block(store, cfg, tier: str, origins: list[int], version: str, spec: dict, columns: list[str] | None = None) -> pl.DataFrame:
    """The block of the given origins: ``user_id``, ``origin`` and the columns (``columns``: a subset). Refuses a block whose ``spec.json`` differs from ``spec``."""
    from csr.modules.adoption.features import registry as R

    reg = R.storage_hash(cfg.vocab, cfg.win)
    base = block_dir(store, tier, reg, version)
    meta = base / "spec.json"
    if not meta.exists():
        raise FileNotFoundError(f"{meta} missing: block {version} is not built for tier {tier}")
    assert json.loads(meta.read_text()) == json.loads(json.dumps(spec)), f"block {version}: the spec on disk differs from the registered one: refused"
    parts = []
    for d in origins:
        p = origin_dir(store, tier, reg, version, d)
        if not list(p.glob("*.pq")):
            raise FileNotFoundError(f"block {version}: origin {d} not built for tier {tier}")
        parts.append(pl.read_parquet(p / "*.pq", columns=None if columns is None else ["user_id", *columns]).with_columns(pl.lit(d, dtype=pl.Int64).alias("origin")))
    return pl.concat(parts)


def run_block(store, cfg, tier: str, origins: list[int], version: str, spec: dict, compute: Callable[[Ctx, pl.DataFrame, int, int], pl.DataFrame], chunk: int | None = None,
              stat_fn: Callable[[pl.DataFrame], dict] | None = None, log: Callable[[str], None] = lambda s: None, pre: Callable[[Ctx], None] | None = None) -> list[dict]:
    """Per origin and slice of ``chunk`` uhash buckets (``None``: the whole tier in one slice): ``compute(ctx, users, lo_bucket, hi_bucket)`` for the union of the sample users of all outcomes.
    Resumable per (origin, slice); ``pre(ctx)`` runs before an origin that has work to do (coverage asserts). Writes ``coverage/origin=<d>.json`` when ``stat_fn`` is given."""
    from csr.modules.adoption.features import registry as R
    from csr.modules.adoption.pipeline import sample_path
    from csr.modules.adoption.store import TIERS

    reg = R.storage_hash(cfg.vocab, cfg.win)
    lt = TIERS[tier]
    chunk = chunk or lt
    base = block_dir(store, tier, reg, version)
    ensure_spec(base, spec)
    stats = []
    for d in origins:
        ctx = Ctx(d, cfg.win)
        dsts = {lo: origin_dir(store, tier, reg, version, d) / f"part-{lo:03d}.pq" for lo in range(0, lt, chunk)}
        if all(p.exists() for p in dsts.values()):
            continue
        if pre is not None:
            pre(ctx)
        us = pl.concat([pl.read_parquet(sample_path(store, tier, cfg, oid, d), columns=["user_id"]) for oid in cfg.outcomes]).unique("user_id").with_columns(uhash_v1(pl.col("user_id")).alias("_h"))
        rows, agg, t0 = 0, {}, time.perf_counter()
        for lo, dst in dsts.items():
            if dst.exists():
                continue
            hi = min(lo + chunk, lt)
            u = us.filter((pl.col("_h") >= lo) & (pl.col("_h") < hi)).select("user_id").sort("user_id")
            df = compute(ctx, u, lo, hi)
            assert df.height == u.height and df["user_id"].equals(u["user_id"]), f"{version} origin {d}: the block must have exactly one row per sample user"
            _write(df, dst)
            rows += df.height
            if stat_fn is not None:
                for k, v in stat_fn(df).items():
                    agg[k] = agg.get(k, 0) + v
        if stat_fn is not None and agg:
            D.write_json(base / "coverage" / f"origin={d}.json", {"origin": d, "tier": tier, **agg})
        stats.append({"origin": d, "tier": tier, "rows_written": rows, "wall_s": round(time.perf_counter() - t0, 1)})
        log(f"{version} {tier} origin {d}: {rows} rows written in {stats[-1]['wall_s']} s")
    return stats


def _fin(agg: pl.DataFrame, users: pl.DataFrame, cols: list[str], zero: list[str]) -> pl.DataFrame:
    out = users.select("user_id").join(agg, on="user_id", how="left", maintain_order="left").with_columns(pl.col(zero).fill_null(0))
    return out.select("user_id", *[pl.col(c).cast(pl.Float32) for c in cols])


def _agg(ev: pl.DataFrame | pl.LazyFrame, users: pl.DataFrame, ex: list[pl.Expr]) -> pl.DataFrame:
    return ev.lazy().join(users.select("user_id").lazy(), on="user_id", how="semi").group_by("user_id").agg(ex).collect(engine="streaming")


# ------------------------------------------------------------------------------------------------ V: reviews in W
def v_windows(win) -> tuple[int, ...]:
    return tuple(k for k in V_WINDOWS if k <= win.W_days)


def v_columns(ws: tuple[int, ...]) -> list[str]:
    cols: list[str] = []
    for k in ws:
        cols += [f"rev__{n}_{k}d" for n in ("n", "n_r12", "n_r3", "n_r4", "n_r5", "rating_mean", "n_text", "n_brands", "active_days")]
    return cols + ["rev__recency_h", "rev__has_rev"]


V_ZERO = ("n", "n_r12", "n_r3", "n_r4", "n_r5", "n_text", "n_brands", "active_days")


def v_block(ev: pl.DataFrame | pl.LazyFrame, users: pl.DataFrame, ctx: Ctx, ws: tuple[int, ...]) -> pl.DataFrame:
    """``ev``: reviews with ts in [c - W, c) (columns user_id, ts, rating, brand_id, has_text)."""
    c = ctx.c
    r = pl.col("rating")
    ex: list[pl.Expr] = []
    for k in ws:
        w = pl.col("ts") >= c - k * DAY_US
        ex += [pl.col("ts").filter(w).len().alias(f"rev__n_{k}d"), pl.col("ts").filter(w & (r <= 2)).len().alias(f"rev__n_r12_{k}d"), pl.col("ts").filter(w & (r == 3)).len().alias(f"rev__n_r3_{k}d"),
               pl.col("ts").filter(w & (r == 4)).len().alias(f"rev__n_r4_{k}d"), pl.col("ts").filter(w & (r == 5)).len().alias(f"rev__n_r5_{k}d"),
               r.filter(w).cast(pl.Float64).mean().alias(f"rev__rating_mean_{k}d"), pl.col("ts").filter(w & pl.col("has_text")).len().alias(f"rev__n_text_{k}d"),
               pl.col("brand_id").filter(w).n_unique().alias(f"rev__n_brands_{k}d"), (pl.col("ts") // DAY_US).filter(w).n_unique().alias(f"rev__active_days_{k}d")]
    ex += [((c - pl.col("ts").max()) / HOURS).cast(pl.Float64).alias("rev__recency_h"), (pl.col("ts").len() > 0).cast(pl.Float64).alias("rev__has_rev")]
    zero = [f"rev__{n}_{k}d" for k in ws for n in V_ZERO] + ["rev__has_rev"]
    return _fin(_agg(ev, users, ex), users, v_columns(ws), zero)


def v_spec(win) -> dict:
    ws = v_windows(win)
    return {"version": VERSIONS["V"], "windows": list(ws), "W": win.W_days, "g_hours": win.embargo_hours, "columns": v_columns(ws), "zero_filled": list(V_ZERO), "source": "reviews",
            "uses": ["rating", "brand_id (distinct count only)", "text is not null"]}


def run_rev_features(lay: D.Layout, cfg, tier: str, origins: list[int], log=lambda s: None) -> list[dict]:
    ws = v_windows(cfg.win)

    def compute(ctx: Ctx, u: pl.DataFrame, lo: int, hi: int) -> pl.DataFrame:
        lo_us, hi_us = ctx.bounds()
        D.check_days(lay, "reviews", lo_us // DAY_US, (hi_us - 1) // DAY_US)
        ev = window_events(D.scan_events(lay, "reviews", lo_us, hi_us, u), ctx)  # the core guard: ts in [c - W, c)
        return v_block(ev.collect(engine="streaming"), u, ctx, ws)

    def stat(df: pl.DataFrame) -> dict:
        k = f"rev__n_{ws[-1]}d"
        return {"rows": int(df[k].sum()), "users_with_rows": int((df[k] > 0).sum()), "sample_users": df.height}

    return run_block(lay.store, cfg, tier, origins, VERSIONS["V"], v_spec(cfg.win), compute, None, stat, log)


# ------------------------------------------------------------------------------------------------ L: long lookback outside W
@dataclass(frozen=True)
class LSpec:
    """Windows of block L as ``(tag, lo_days, hi_days)`` = ``[c - lo, c - hi)`` per domain; ``w_days``: every ``hi`` must be >= W (no overlap with W)."""

    windows: dict = field(default_factory=lambda: {
        "retail": (("60_180d", 180, 60), ("180_365d", 365, 180)), "marketplace": (("60_180d", 180, 60), ("180_365d", 365, 180)), "reviews": (("60_180d", 180, 60), ("180_365d", 365, 180)),
        "offers": (("60_120d", 120, 60),)})
    w_days: int = 60

    def domains(self) -> tuple[str, ...]:
        return tuple(self.windows)

    def span(self, domain: str) -> tuple[int, int]:
        """(max lo, min hi) in days: the whole covered range [c - max_lo, c - min_hi) of the domain."""
        ws = self.windows[domain]
        return max(w[1] for w in ws), min(w[2] for w in ws)

    def to_json(self) -> dict:
        return {"windows": {d: [list(w) for w in ws] for d, ws in self.windows.items()}, "w_days": self.w_days}


LSPEC = LSpec()
L_ACTIONS = {"retail": ("view", "click", "added_to_cart", "order"), "marketplace": ("view", "click", "clickout", "like"), "offers": ("view", "click", "clickout", "like"), "reviews": ("r12", "r3", "r4", "r5")}


def l_columns_domain(lspec: LSpec, domain: str) -> list[str]:
    cols: list[str] = []
    for tag, _, _ in lspec.windows[domain]:
        cols += [f"lng__{domain}__{a}__{tag}" for a in L_ACTIONS[domain]] + [f"lng__{domain}__n_{tag}", f"lng__{domain}__active_days_{tag}"]
    return cols + [f"lng__{domain}__any", f"lng__{domain}__recency_h"]


def l_columns(lspec: LSpec = LSPEC) -> list[str]:
    return [c for d in ("retail", "marketplace", "offers", "reviews") if d in lspec.windows for c in l_columns_domain(lspec, d)]


def l_tgt_columns(lspec: LSpec, domain: str) -> list[str]:
    """L_tgt: the columns of the target's own domain."""
    return l_columns_domain(lspec, domain)


def l_src_columns(lspec: LSpec, domain: str) -> list[str]:
    """L_src: the columns of the two other interaction domains and the reviews columns (reviews is never the target)."""
    return [c for d in ("retail", "marketplace", "offers", "reviews") if d != domain and d in lspec.windows for c in l_columns_domain(lspec, d)]


def range_events(lf, ctx: Ctx, lo_days: int, hi_days: int, w_days: int | None = None):
    """Range variant of the window guard: ts in ``[c - lo_days, c - hi_days)``. Asserts ``hi <= c`` and, for block L (``w_days`` given), no overlap with W = [c - W, c)."""
    assert 0 <= hi_days < lo_days, f"empty or inverted range window ({lo_days}, {hi_days})"
    lo, hi = ctx.c - lo_days * DAY_US, ctx.c - hi_days * DAY_US
    assert hi <= ctx.c, "range window ends after the information cutoff c"
    if w_days is not None:
        assert hi_days >= w_days, f"long window [c-{lo_days}d, c-{hi_days}d) overlaps W = [c-{w_days}d, c)"
    return lf.filter((pl.col("ts") >= lo) & (pl.col("ts") < hi))


def l_range_us(ctx: Ctx, lspec: LSpec, domain: str) -> tuple[int, int]:
    mx, mn = lspec.span(domain)
    return ctx.c - mx * DAY_US, ctx.c - mn * DAY_US


def assert_long_coverage(lay: D.Layout, ctx: Ctx, lspec: LSpec = LSPEC) -> dict:
    """Coverage at one origin (the first train origin 1150 for the registration): the first needed day of every window must be >= the first history day of the domain, and every day file of
    the covered range must exist; otherwise ``CoverageError`` (no silent truncation)."""
    out = {}
    for dom in lspec.domains():
        lo_us, hi_us = l_range_us(ctx, lspec, dom)
        d_lo, d_hi = lo_us // DAY_US, (hi_us - 1) // DAY_US
        if d_lo < lay.hist_first[dom]:
            raise D.CoverageError(f"block L, {dom}: the window starts at day {d_lo}, the history starts at day {lay.hist_first[dom]}")
        out[dom] = {"first_day_needed": int(d_lo), "last_day_needed": int(d_hi), "first_history_day": lay.hist_first[dom], "days": D.check_days(lay, dom, d_lo, d_hi)}
    return out


def l_domain_block(ev: pl.DataFrame | pl.LazyFrame, users: pl.DataFrame, ctx: Ctx, domain: str, lspec: LSpec) -> pl.DataFrame:
    """``ev``: events of ``domain`` inside the covered range (from ``range_events``); columns of ``l_columns_domain``."""
    c = ctx.c
    ex: list[pl.Expr] = []
    zero: list[str] = []
    for tag, lo, hi in lspec.windows[domain]:
        w = (pl.col("ts") >= c - lo * DAY_US) & (pl.col("ts") < c - hi * DAY_US)
        if domain == "reviews":
            r = pl.col("rating")
            conds = {"r12": r <= 2, "r3": r == 3, "r4": r == 4, "r5": r == 5}
        else:
            conds = {a: pl.col("action") == a for a in L_ACTIONS[domain]}
        for a, cond in conds.items():
            ex.append(pl.col("ts").filter(w & cond).len().alias(f"lng__{domain}__{a}__{tag}"))
        ex += [pl.col("ts").filter(w).len().alias(f"lng__{domain}__n_{tag}"), (pl.col("ts") // DAY_US).filter(w).n_unique().alias(f"lng__{domain}__active_days_{tag}")]
        zero += [f"lng__{domain}__{a}__{tag}" for a in conds] + [f"lng__{domain}__n_{tag}", f"lng__{domain}__active_days_{tag}"]
    ex += [(pl.col("ts").len() > 0).cast(pl.Float64).alias(f"lng__{domain}__any"), ((c - pl.col("ts").max()) / HOURS).cast(pl.Float64).alias(f"lng__{domain}__recency_h")]
    zero.append(f"lng__{domain}__any")
    return _fin(_agg(ev, users, ex), users, l_columns_domain(lspec, domain), zero)


def l_spec(win, lspec: LSpec = LSPEC) -> dict:
    return {"version": VERSIONS["L"], "lspec": lspec.to_json(), "W": win.W_days, "g_hours": win.embargo_hours, "columns": l_columns(lspec),
            "sources": {"history": "data/interim/history_small (days before 1082)", "small": "interim events from day 1082 (reviews: raw Small reviews)"}}


L_CHUNK = 25  # uhash buckets per slice: the whole tier S3 (all Small users, up to ~300 M event rows for the 305-day retail / marketplace range) in one slice would hold the collected events in RAM


def run_long_features(lay: D.Layout, cfg, tier: str, origins: list[int], lspec: LSpec = LSPEC, log=lambda s: None, chunk: int | None = L_CHUNK) -> list[dict]:
    assert lspec.w_days == cfg.win.W_days, "block L is defined relative to W"

    def compute(ctx: Ctx, u: pl.DataFrame, lo: int, hi: int) -> pl.DataFrame:
        frames = []
        for dom in lspec.domains():
            lo_us, hi_us = l_range_us(ctx, lspec, dom)
            lf = D.scan_events(lay, dom, lo_us, hi_us, u)
            mx, mn = lspec.span(dom)
            ev = range_events(lf, ctx, mx, mn, lspec.w_days)  # the range guard: hi <= c, no overlap with W
            frames.append(l_domain_block(ev.collect(engine="streaming"), u, ctx, dom, lspec))
        out = frames[0]
        for f in frames[1:]:
            out = out.join(f, on="user_id", how="left")
        return out.select("user_id", *l_columns(lspec))

    def stat(df: pl.DataFrame) -> dict:
        st: dict = {"sample_users": df.height}
        for dom in lspec.domains():
            for tag, _, _ in lspec.windows[dom]:
                n = df[f"lng__{dom}__n_{tag}"]
                st[f"rows__{dom}__{tag}"], st[f"users__{dom}__{tag}"] = int(n.sum()), int((n > 0).sum())
        return st

    return run_block(lay.store, cfg, tier, origins, VERSIONS["L"], l_spec(cfg.win, lspec), compute, chunk, stat, log, pre=lambda ctx: assert_long_coverage(lay, ctx, lspec))


# ------------------------------------------------------------------------------------------------ R: receipts
def r_windows(win) -> tuple[int, ...]:
    return tuple(k for k in R_WINDOWS if k <= win.W_days)


R_STATS = ("n", "n_rcpt", "abs_price", "n_fmcg", "n_nfmcg", "fmcg_share", "count", "n_m_retail", "n_m_mkt", "active_days")
R_ZERO = ("n", "n_rcpt", "abs_price", "n_fmcg", "n_nfmcg", "count", "n_m_retail", "n_m_mkt", "active_days")
CAT_WINDOW = 30


def r_columns(ws: tuple[int, ...], n_cat: int, nocat: bool) -> list[str]:
    cols: list[str] = []
    for k in ws:
        cols += [f"rcpt__{s}_{k}d" for s in R_STATS if not (nocat and s in ("n_m_retail", "n_m_mkt"))]
    cols += ["rcpt__recency_h", "rcpt__has_rcpt"]
    return cols if nocat else cols + [f"rcpt__cat{j:02d}_share_30d" for j in range(n_cat)]


def r_block(ev: pl.DataFrame | pl.LazyFrame, users: pl.DataFrame, ctx: Ctx, ws: tuple[int, ...], n_cat: int, nocat: bool) -> pl.DataFrame:
    """``ev``: receipt rows with ts in [c - W, c): user_id, ts, count, price, transaction_hash, is_fmcg, is_nfmcg, m_retail, m_mkt, cat (u8, null without a category). Sentinel rows count as rows,
    ``count`` and price sums, not as distinct receipts."""
    c = ctx.c
    ex: list[pl.Expr] = []
    for k in ws:
        w = pl.col("ts") >= c - k * DAY_US
        n = pl.col("ts").filter(w).len()
        n_f = pl.col("ts").filter(w & pl.col("is_fmcg")).len()
        ex += [n.alias(f"rcpt__n_{k}d"), pl.col("transaction_hash").filter(w & (pl.col("transaction_hash") != SENTINEL)).n_unique().alias(f"rcpt__n_rcpt_{k}d"),
               pl.col("price").abs().filter(w).sum().alias(f"rcpt__abs_price_{k}d"), n_f.alias(f"rcpt__n_fmcg_{k}d"), pl.col("ts").filter(w & pl.col("is_nfmcg")).len().alias(f"rcpt__n_nfmcg_{k}d"),
               pl.when(n > 0).then(n_f / n).otherwise(None).alias(f"rcpt__fmcg_share_{k}d"), pl.col("count").filter(w).sum().alias(f"rcpt__count_{k}d"),
               (pl.col("ts") // DAY_US).filter(w).n_unique().alias(f"rcpt__active_days_{k}d")]
        if not nocat:
            ex += [pl.col("ts").filter(w & pl.col("m_retail")).len().alias(f"rcpt__n_m_retail_{k}d"), pl.col("ts").filter(w & pl.col("m_mkt")).len().alias(f"rcpt__n_m_mkt_{k}d")]
    ex += [((c - pl.col("ts").max()) / HOURS).cast(pl.Float64).alias("rcpt__recency_h"), (pl.col("ts").len() > 0).cast(pl.Float64).alias("rcpt__has_rcpt")]
    if not nocat:
        w30 = pl.col("ts") >= c - CAT_WINDOW * DAY_US
        tot = pl.col("ts").filter(w30 & pl.col("cat").is_not_null()).len()
        ex += [pl.when(tot > 0).then(pl.col("ts").filter(w30 & (pl.col("cat") == j)).len() / tot).otherwise(None).alias(f"rcpt__cat{j:02d}_share_30d") for j in range(n_cat)]
    zero = [f"rcpt__{s}_{k}d" for k in ws for s in R_ZERO if not (nocat and s in ("n_m_retail", "n_m_mkt"))] + ["rcpt__has_rcpt"]
    return _fin(_agg(ev, users, ex), users, r_columns(ws, n_cat, nocat), zero)


def build_receipt_configs(small: Path | None = None) -> tuple[dict, dict]:
    """The category list (union of the ``category`` levels of the Small retail and marketplace ``items.pq``, sorted, null excluded) and the sorted item-id lists with their sha256. Catalogue files
    only (no event, no label)."""
    small = small or D.ROOT / "data" / "raw" / "tecd" / "dataset" / "small"
    items = {d: pl.read_parquet(small / d / "items.pq", columns=["item_id", "category"]) for d in ("retail", "marketplace")}
    cats = sorted(set(pl.concat(list(items.values()))["category"].drop_nulls().unique().to_list()))
    cat_json = {"categories": cats, "n": len(cats), "sha256": sha_list(cats), "rule": "sorted union of the non-null `category` levels of the Small retail and marketplace items.pq; category index = position in this list"}
    sets_json = {d: {"n": f.height, "sha256": sha_list(sorted(f["item_id"].to_list())), "source": f"data/raw/tecd/dataset/small/{d}/items.pq"} for d, f in items.items()}
    return cat_json, sets_json


def load_receipt_catalog(small: Path, cat_json: dict, sets_json: dict) -> pl.DataFrame:
    """``item_id`` (string, as in ``approximate_item_id``), ``m_retail``, ``m_mkt``, ``cat`` (u8 or null). Rebuilt from the ``items.pq`` files and checked against the stored sha256 values."""
    cats = cat_json["categories"]
    assert sha_list(cats) == cat_json["sha256"], "receipt_categories.json was modified"
    frames = []
    for d, (mr, mm) in (("retail", (True, False)), ("marketplace", (False, True))):
        f = pl.read_parquet(small / d / "items.pq", columns=["item_id", "category"])
        assert sha_list(sorted(f["item_id"].to_list())) == sets_json[d]["sha256"], f"the {d} item-id list differs from the registered one (configs/x6/receipt_item_sets.json)"
        frames.append(f.select("item_id", pl.lit(mr).alias("m_retail"), pl.lit(mm).alias("m_mkt"), pl.col("category").replace_strict(cats, list(range(len(cats))), default=None, return_dtype=pl.UInt8).alias("cat")))
    # one row per item id: a duplicated id (inside or across the two catalogues) would duplicate receipt rows in the left join; the flags of a duplicated id are OR-ed, the category is the first
    # non-null one (no effect when the ids are unique, which the registered lists are expected to be)
    cat = pl.concat(frames).group_by("item_id", maintain_order=True).agg(pl.col("m_retail").any(), pl.col("m_mkt").any(), pl.col("cat").drop_nulls().first().alias("cat"))
    return cat.with_columns(pl.col("cat").cast(pl.UInt8))


def r_spec(win, nocat: bool, cat_json: dict, sets_json: dict) -> dict:
    ws = r_windows(win)
    return {"version": VERSIONS["R_nocat" if nocat else "R"], "variant": "R_nocat" if nocat else "R", "windows": list(ws), "W": win.W_days, "g_hours": win.embargo_hours,
            "columns": r_columns(ws, cat_json["n"], nocat), "zero_filled": list(R_ZERO), "sentinel": SENTINEL, "categories_sha256": cat_json["sha256"],
            "item_sets_sha256": {d: sets_json[d]["sha256"] for d in ("retail", "marketplace")}, "cat_window_days": CAT_WINDOW}


def rcpt_file(root: Path, day: int) -> Path:
    return root / f"{day:05d}.parquet"


def check_rcpt_days(root: Path, lo: int, hi: int) -> int:
    missing = [d for d in range(lo, hi + 1) if not rcpt_file(root, d).exists()]
    if missing:
        raise D.CoverageError(f"receipts_small is incomplete: {len(missing)} days missing in {lo}..{hi}, first {missing[:5]}")
    return hi - lo + 1


def read_receipt_rows(root: Path, ctx: Ctx, lo_b: int, hi_b: int, catalog: pl.DataFrame, nocat: bool) -> pl.DataFrame:
    """Receipt rows of the users with uhash in [lo_b, hi_b) and ts in [c - W, c) (the core guard), with the catalogue flags. ``nocat``: rows matched to either catalogue removed."""
    lo, hi = ctx.bounds()
    d_lo, d_hi = lo // DAY_US, (hi - 1) // DAY_US
    check_rcpt_days(root, d_lo, d_hi)
    lf = (pl.scan_parquet([str(rcpt_file(root, d)) for d in range(d_lo, d_hi + 1)]).filter((pl.col("uhash") >= lo_b) & (pl.col("uhash") < hi_b))
          .select(pl.col("user_id").cast(pl.Int64), pl.col("timestamp").dt.total_microseconds().alias("ts"), pl.col("count").cast(pl.Float64), pl.col("price").cast(pl.Float64), "transaction_hash",
                  "approximate_item_id", pl.col("approximate_item_id").str.starts_with("fmcg_").alias("is_fmcg"), pl.col("approximate_item_id").str.starts_with("nfmcg_").alias("is_nfmcg")))
    ev = window_events(lf, ctx).join(catalog.lazy(), left_on="approximate_item_id", right_on="item_id", how="left").with_columns(pl.col("m_retail", "m_mkt").fill_null(False))
    if nocat:
        ev = ev.filter(~(pl.col("m_retail") | pl.col("m_mkt")))
    return ev.drop("approximate_item_id").collect(engine="streaming")


def thin_days(root: Path, lo: int, hi: int, frac: float = 0.25) -> list[int]:
    """Days of ``[lo, hi]`` whose row count is below ``frac`` of the median day (manifest.jsonl rows of the receipts store)."""
    man = root / "manifest.jsonl"
    if not man.exists():
        return []
    rows = {int(e["day"]): int(e["rows"]) for e in (json.loads(x) for x in man.read_text().splitlines() if x.strip())}
    med = float(np.median(list(rows.values())))
    return [d for d in range(lo, hi + 1) if d in rows and rows[d] < frac * med]


def run_rcpt_features(lay: D.Layout, cfg, tier: str, origins: list[int], nocat: bool, cat_json: dict, sets_json: dict, chunk: int = 5, log=lambda s: None) -> list[dict]:
    ws = r_windows(cfg.win)
    catalog = load_receipt_catalog(lay.small, cat_json, sets_json)
    cols = r_columns(ws, cat_json["n"], nocat)

    def compute(ctx: Ctx, u: pl.DataFrame, lo: int, hi: int) -> pl.DataFrame:
        return r_block(read_receipt_rows(lay.rcpt, ctx, lo, hi, catalog, nocat), u, ctx, ws, cat_json["n"], nocat)

    def stat(df: pl.DataFrame) -> dict:
        k = f"rcpt__n_{ws[-1]}d"
        return {"rows": int(df[k].sum()), "users_with_rows": int((df[k] > 0).sum()), "sample_users": df.height}

    def pre(ctx: Ctx) -> None:
        lo, hi = ctx.bounds()
        check_rcpt_days(lay.rcpt, lo // DAY_US, (hi - 1) // DAY_US)

    done = run_block(lay.store, cfg, tier, origins, VERSIONS["R_nocat" if nocat else "R"], r_spec(cfg.win, nocat, cat_json, sets_json), compute, chunk, stat, log, pre)
    assert cols == r_columns(ws, cat_json["n"], nocat)
    return done


# ------------------------------------------------------------------------------------------------ S: pseudo-sectors
def spherical_kmeans(x: np.ndarray, k: int = K_CLUSTERS, seed: int = KM_SEED, iters: int = KM_ITERS, device: str = "cuda") -> tuple[np.ndarray, np.ndarray, dict]:
    """Spherical k-means (cosine on unit-norm rows), k-means++ initialisation, at most ``iters`` Lloyd iterations, on ``device`` (the registered stage uses CUDA; ``cpu`` is for tests only).
    Returns (assignment [n] int64, centres [k, d] float32, info)."""
    import torch

    dev = torch.device(device)
    if device == "cuda":
        assert torch.cuda.is_available(), "the registered k-means stage needs CUDA"
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    xt = torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev)
    xt = xt / xt.norm(dim=1, keepdim=True).clamp_min(1e-12)
    n = xt.shape[0]
    first = int(torch.randint(0, n, (1,), generator=g, device=dev))
    cen = [xt[first]]
    d2 = (2 - 2 * (xt @ cen[0])).clamp_min(0)
    for _ in range(1, k):  # k-means++: next centre with probability proportional to the squared distance (1 - cos) to the nearest centre
        j = int(torch.multinomial(d2.double() + 1e-12, 1, generator=g))
        cen.append(xt[j])
        d2 = torch.minimum(d2, (2 - 2 * (xt @ xt[j])).clamp_min(0))
    c = torch.stack(cen)
    assign = torch.full((n,), -1, dtype=torch.long, device=dev)
    it = 0
    for it in range(1, iters + 1):
        new = (xt @ c.T).argmax(1)
        if bool((new == assign).all()):
            break
        assign = new
        c = torch.zeros_like(c).index_add_(0, assign, xt)
        norm = c.norm(dim=1, keepdim=True)
        empty = (norm.squeeze(1) < 1e-12)
        if bool(empty.any()):  # an empty cluster takes the point farthest from its centre
            far = (xt @ c.T).max(1).values.argsort()[: int(empty.sum())]
            c[empty] = xt[far]
            norm = c.norm(dim=1, keepdim=True)
        c = c / norm.clamp_min(1e-12)
    assign = (xt @ c.T).argmax(1)
    sizes = torch.bincount(assign, minlength=k).cpu().numpy()
    return assign.cpu().numpy().astype(np.int64), c.cpu().numpy(), {"iterations": it, "sizes": sizes.tolist(), "device": device, "n": int(n), "dim": int(xt.shape[1])}


def cluster_brands(brands_pq: Path, out_pq: Path, cfg_json: Path, device: str = "cuda", k: int = K_CLUSTERS) -> dict:
    """The registered clustering: brands of the (Full) ``brands.pq`` with a non-null embedding, the duplicated ids excluded entirely, K = 32, seed 17. Written once with its sha256; refuses a
    stored assignment whose hash differs and never recomputes an existing one."""
    from csr.core.runs import file_sha256

    if out_pq.exists() or cfg_json.exists():
        return check_clusters(out_pq, cfg_json)
    df = pl.read_parquet(brands_pq)
    dup = df.group_by("brand_id").len().filter(pl.col("len") > 1)["brand_id"].to_list()
    df = df.filter(~pl.col("brand_id").is_in(dup) & pl.col("embedding").is_not_null())
    x = df["embedding"].to_numpy()
    assign, _, info = spherical_kmeans(x, k, KM_SEED, KM_ITERS, device)
    out = pl.DataFrame({"brand_id": df["brand_id"].cast(pl.UInt32), "cluster": pl.Series(assign).cast(pl.UInt8)}).sort("brand_id")
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(out_pq, compression="zstd")
    meta = {"file": str(out_pq.relative_to(D.ROOT)) if out_pq.is_relative_to(D.ROOT) else str(out_pq), "sha256": file_sha256(out_pq), "k": k, "seed": KM_SEED, "max_iter": KM_ITERS, "n_brands": out.height,
            "duplicated_ids_excluded": sorted(int(b) for b in dup), "source": str(brands_pq.name), "source_sha256": file_sha256(brands_pq), "kmeans": info,
            "rule": "spherical k-means, k-means++ init, brands with an embedding, duplicated ids excluded entirely"}
    cfg_json.parent.mkdir(parents=True, exist_ok=True)
    cfg_json.write_text(json.dumps(meta, indent=1))
    return meta


def check_clusters(out_pq: Path, cfg_json: Path) -> dict:
    from csr.core.runs import file_sha256

    if not out_pq.exists() or not cfg_json.exists():
        raise FileNotFoundError("the stored brand-cluster assignment or its config is missing")
    meta = json.loads(cfg_json.read_text())
    assert file_sha256(out_pq) == meta["sha256"], "the stored brand-cluster assignment was modified (sha256 mismatch): refused"
    return meta


def sec_columns(ws: tuple[int, ...] = (CAT_WINDOW,), k: int = K_CLUSTERS) -> list[str]:
    return [f"sec__n_{j}_30d" for j in range(k)] + [f"sec__abs_{j}_30d" for j in range(k)] + ["sec__emb_share_30d"]


def sec_block(ev: pl.DataFrame | pl.LazyFrame, assign: pl.DataFrame, users: pl.DataFrame, ctx: Ctx, k: int = K_CLUSTERS) -> pl.DataFrame:
    """``ev``: payment rows with ts in [c - W, c) (X5 ingestion: user_id, ts, brand_id, price). 30-day window: payment rows and sum of |price| per cluster; ``sec__emb_share_30d`` = share of the
    30-day rows with an embedded (clustered) brand, NaN without rows."""
    c = ctx.c
    w30 = pl.col("ts") >= c - CAT_WINDOW * DAY_US
    j = ev.lazy().filter(w30).join(assign.lazy(), on="brand_id", how="left").with_columns(pl.col("price").cast(pl.Float64).abs().alias("_a"))
    ex = ([pl.col("ts").filter(pl.col("cluster") == i).len().alias(f"sec__n_{i}_30d") for i in range(k)] + [pl.col("_a").filter(pl.col("cluster") == i).sum().alias(f"sec__abs_{i}_30d") for i in range(k)]
          + [pl.when(pl.col("ts").len() > 0).then(pl.col("cluster").is_not_null().sum() / pl.col("ts").len()).otherwise(None).alias("sec__emb_share_30d")])
    agg = j.join(users.select("user_id").lazy(), on="user_id", how="semi").group_by("user_id").agg(ex).collect(engine="streaming")
    zero = [f"sec__n_{i}_30d" for i in range(k)] + [f"sec__abs_{i}_30d" for i in range(k)]
    return _fin(agg, users, sec_columns(k=k), zero)


def s_spec(win, cluster_meta: dict, k: int = K_CLUSTERS) -> dict:
    return {"version": VERSIONS["S"], "window_days": CAT_WINDOW, "W": win.W_days, "g_hours": win.embargo_hours, "k": k, "columns": sec_columns(k=k), "clusters_sha256": cluster_meta["sha256"],
            "source": "payments_small (X5 ingestion)", "zero_filled": ["n_j", "abs_j"]}


def run_sec_features(store, cfg, tier: str, origins: list[int], pay_root: Path, assign: pl.DataFrame, cluster_meta: dict, chunk: int = 5, log=lambda s: None) -> list[dict]:
    from csr.modules.adoption import payments as P

    k = int(cluster_meta["k"])
    a = assign.select(pl.col("brand_id").cast(pl.UInt32), pl.col("cluster").cast(pl.UInt8))

    def compute(ctx: Ctx, u: pl.DataFrame, lo: int, hi: int) -> pl.DataFrame:
        return sec_block(P.read_window_rows(pay_root, ctx, lo, hi), a, u, ctx, k)

    def stat(df: pl.DataFrame) -> dict:
        return {"users_with_rows": int((df["sec__emb_share_30d"].is_not_null()).sum()), "sample_users": df.height}

    return run_block(store, cfg, tier, origins, VERSIONS["S"], s_spec(cfg.win, cluster_meta, k), compute, chunk, stat, log)
