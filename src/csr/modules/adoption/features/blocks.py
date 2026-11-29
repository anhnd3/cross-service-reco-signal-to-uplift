"""Feature blocks of article 1 (plan sections 5.1 and 9.1). Every block has two implementations:

* ``raw(ev, ...)``        the reference: events already filtered to ``[c - W, c)``, counted directly;
* ``optimized(win, ...)`` the production path: half-day tables (``hd`` / ``ent``) of the window.

Both build the same expressions from a ``Basis`` (what a row is and how a window is cut), so the
only thing that differs is the data they read. Parity tests compare them on fixtures with events at
the exact window edges and against hand-computed numbers; ``tests/unit/test_features_parity.py``.

Main benchmark = event-derived information only (M1b): counts per (domain, subdomain, action,
window), distinct items, ratios, recency. Static attributes (region, socdem, category, brand) are
F_static (sensitivity) and are not here. Reviews are dropped. ``os`` is not additive over buckets and
is not used.

Blocks and their keys:
    elig   (internal) per-user counts that define the active set and the cohorts
    act    F_act           shared by all targets
    tgt    F_tgt           target domain j
    srcvol F_src_volume    domains != j, totals per window
    srcsem F_src_semantic  domains != j, cell counts, distinct items, click ratios
    trans  F_transition    shared; ordered events of the last 30 days (sessions of 30 min)
    ntv    derived at matrix assembly: act total - target total per window (Q3 redundancy audit)
"""
from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from csr.core.features.base import Ctx, Source
from csr.core.time.windows import DAY_US, HOUR_US
from csr.modules.adoption.vocab import Vocab

SESSION_GAP_US = 30 * 60 * 1_000_000
TRANS_DAYS = 30
ITEM_WINDOWS = (7, 30, 60)  # distinct-item windows (days)


# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Basis:
    """Raw event rows (``ts``) or half-day bucket rows (``hd``, ``n``, ``max_ts``)."""

    kind: str  # "raw" | "hd"
    ctx: Ctx

    def win(self, k: int) -> pl.Expr:
        """Rows inside ``[c - k days, c)``; the upper bound is enforced by the core guard."""
        if self.kind == "raw":
            return pl.col("ts") >= self.ctx.c - k * DAY_US
        return pl.col("hd") >= self.ctx.hd_bounds()[1] - 2 * k

    def count(self, pred: pl.Expr | None = None) -> pl.Expr:
        if self.kind == "raw":
            return (pl.col("ts") if pred is None else pl.col("ts").filter(pred)).len()
        return (pl.col("n") if pred is None else pl.col("n").filter(pred)).sum()

    def last_ts(self, pred: pl.Expr | None = None) -> pl.Expr:
        c = pl.col("ts") if self.kind == "raw" else pl.col("max_ts")
        return (c if pred is None else c.filter(pred)).max()

    def day(self) -> pl.Expr:
        return pl.col("ts") // DAY_US if self.kind == "raw" else pl.col("hd") // 2

    def recency_h(self, pred: pl.Expr | None = None) -> pl.Expr:
        return ((self.ctx.c - self.last_ts(pred)) / HOUR_US).cast(pl.Float64)


def _cell(d: str, s: str, a: str) -> pl.Expr:
    return (pl.col("domain") == d) & (pl.col("subdomain") == s) & (pl.col("action") == a)


def _ratio(num: pl.Expr, den: pl.Expr) -> pl.Expr:
    return pl.when(den > 0).then(num.cast(pl.Float64) / den.cast(pl.Float64)).otherwise(None)


def _finish(agg: pl.DataFrame | pl.LazyFrame, users: pl.DataFrame | None, cols: list[str], zero: list[str]) -> pl.DataFrame:
    """Left-join onto ``users``, zero-fill count columns, fixed column order, Float32."""
    agg = agg.collect(engine="streaming") if isinstance(agg, pl.LazyFrame) else agg
    out = agg if users is None else users.select("user_id").join(agg, on="user_id", how="left")
    return out.with_columns(pl.col(zero).fill_null(0)).select("user_id", *[pl.col(c).cast(pl.Float32) for c in cols])


def _semi(lf: pl.LazyFrame, users: pl.DataFrame | None) -> pl.LazyFrame:
    return lf if users is None else lf.join(users.select("user_id").lazy(), on="user_id", how="semi")


def _grouped(frame: pl.DataFrame | pl.LazyFrame, users, exprs: list[pl.Expr]) -> pl.LazyFrame:
    lf = frame.lazy() if isinstance(frame, pl.DataFrame) else frame
    return _semi(lf, users).group_by("user_id").agg(exprs)


def _distinct(basis_ent: Basis, ent_frame, users, domain: str, tag: str) -> tuple[pl.LazyFrame, list[str]]:
    """Distinct items of a domain per window. ``ent_frame`` = raw events or the entity table."""
    exprs, cols = [], []
    for k in ITEM_WINDOWS:
        if k > basis_ent.ctx.win.W_days:
            continue
        col = f"{tag}__n_items_{k}d"
        exprs.append(pl.col("item_id").filter((pl.col("domain") == domain) & basis_ent.win(k)).n_unique().alias(col))
        cols.append(col)
    return _grouped(ent_frame, users, exprs), cols


# ---------------------------------------------------------------------------------------------
class Block:
    name = ""
    version = "1"
    shared = False

    def __init__(self, vocab: Vocab):
        self.vocab = vocab

    def columns(self, tdom: str | None) -> list[str]:
        raise NotImplementedError

    def _compute(self, basis: Basis, frame, ent, ent_basis: Basis, users, tdom) -> pl.DataFrame:
        raise NotImplementedError

    def raw(self, ev: pl.DataFrame, users, ctx: Ctx, tdom: str | None = None) -> pl.DataFrame:
        b = Basis("raw", ctx)
        return self._compute(b, ev, ev, b, users, tdom)

    def optimized(self, win: Source, users, ctx: Ctx, tdom: str | None = None) -> pl.DataFrame:
        return self._compute(Basis("hd", ctx), win.hd, win.ent, Basis("hd", ctx), users, tdom)

    def _windows(self, ctx_win) -> tuple[int, ...]:
        return ctx_win.feature_days


class Elig(Block):
    """Per-user counts over W (and 30 d) that define the active set and the cohorts. ``users=None``: all active users."""

    name = "elig"

    def columns(self, tdom=None) -> list[str]:
        v = self.vocab
        cols = [f"n_{d}" for d in v.domains]
        for d in v.domains:
            cols.append(f"clk_30_{d}")
            if "like" in v.actions_of(d):
                cols.append(f"like_30_{d}")
            if "added_to_cart" in v.actions_of(d):
                cols.append(f"atc_30_{d}")
        return cols

    def _compute(self, basis, frame, ent, eb, users, tdom):
        v, w30 = self.vocab, basis.win(30)
        exprs = [basis.count(pl.col("domain") == d).alias(f"n_{d}") for d in v.domains]
        for d in v.domains:
            dm = pl.col("domain") == d
            exprs.append(basis.count(dm & (pl.col("action") == "click") & w30).alias(f"clk_30_{d}"))
            if "like" in v.actions_of(d):
                exprs.append(basis.count(dm & (pl.col("action") == "like") & w30).alias(f"like_30_{d}"))
            if "added_to_cart" in v.actions_of(d):
                exprs.append(basis.count(dm & (pl.col("action") == "added_to_cart") & w30).alias(f"atc_30_{d}"))
        cols = self.columns()
        return _finish(_grouped(frame, users, exprs), users, cols, cols)


class Act(Block):
    name, shared = "act", True

    def columns(self, tdom=None) -> list[str]:
        return [f"act__n_{k}d" for k in self._ks] + ["act__active_days", "act__recency_h", "act__n_domains"]

    def __init__(self, vocab: Vocab, windows: tuple[int, ...]):
        super().__init__(vocab)
        self._ks = windows

    def _compute(self, basis, frame, ent, eb, users, tdom):
        exprs = [basis.count(basis.win(k)).alias(f"act__n_{k}d") for k in self._ks]
        exprs += [
            basis.day().n_unique().alias("act__active_days"),
            basis.recency_h().alias("act__recency_h"),
            pl.col("domain").n_unique().alias("act__n_domains"),
        ]
        cols = self.columns()
        return _finish(_grouped(frame, users, exprs), users, cols, [c for c in cols if c != "act__recency_h"])


class Tgt(Block):
    name = "tgt"

    def __init__(self, vocab: Vocab, windows: tuple[int, ...]):
        super().__init__(vocab)
        self._ks = windows

    def columns(self, tdom) -> list[str]:
        cols = [f"tgt__{s}__{a}__{k}d" for s, a in self.vocab.cells_of(tdom) for k in self._ks]
        cols += [f"tgt__n_{k}d" for k in self._ks] + ["tgt__recency_h"]
        return cols + [f"tgt__n_items_{k}d" for k in ITEM_WINDOWS if k <= max(self._ks)]

    def _compute(self, basis, frame, ent, eb, users, tdom):
        dm = pl.col("domain") == tdom
        exprs = [basis.count(_cell(tdom, s, a) & basis.win(k)).alias(f"tgt__{s}__{a}__{k}d")
                 for s, a in self.vocab.cells_of(tdom) for k in self._ks]
        exprs += [basis.count(dm & basis.win(k)).alias(f"tgt__n_{k}d") for k in self._ks]
        exprs.append(basis.recency_h(dm).alias("tgt__recency_h"))
        agg = _grouped(frame, users, exprs)
        dist, _ = _distinct(eb, ent, users, tdom, "tgt")
        agg = agg.join(dist, on="user_id", how="full", coalesce=True)
        cols = self.columns(tdom)
        return _finish(agg, users, cols, [c for c in cols if c != "tgt__recency_h"])


class SrcVol(Block):
    name = "srcvol"

    def __init__(self, vocab: Vocab, windows: tuple[int, ...]):
        super().__init__(vocab)
        self._ks = windows

    def columns(self, tdom) -> list[str]:
        return [f"srcvol__{d}__n_{k}d" for d in self.vocab.domains if d != tdom for k in self._ks]

    def _compute(self, basis, frame, ent, eb, users, tdom):
        exprs = [basis.count((pl.col("domain") == d) & basis.win(k)).alias(f"srcvol__{d}__n_{k}d")
                 for d in self.vocab.domains if d != tdom for k in self._ks]
        cols = self.columns(tdom)
        return _finish(_grouped(frame, users, exprs), users, cols, cols)


class SrcSem(Block):
    name = "srcsem"

    def __init__(self, vocab: Vocab, windows: tuple[int, ...]):
        super().__init__(vocab)
        self._ks = windows

    def _src(self, tdom):
        return [d for d in self.vocab.domains if d != tdom]

    def _ratios(self, tdom) -> list[tuple[str, str, str]]:
        out = []
        for d in self._src(tdom):
            acts = self.vocab.actions_of(d)
            if "view" in acts and "click" in acts:
                out.append((d, "click", "view"))
            if "click" in acts and "clickout" in acts:
                out.append((d, "clickout", "click"))
        return out

    def columns(self, tdom) -> list[str]:
        cols = [f"src__{d}__{s}__{a}__{k}d" for d in self._src(tdom) for s, a in self.vocab.cells_of(d) for k in self._ks]
        cols += [f"src__{d}__n_items_{k}d" for d in self._src(tdom) for k in ITEM_WINDOWS if k <= max(self._ks)]
        return cols + [f"src__{d}__{n}_per_{m}_30d" for d, n, m in self._ratios(tdom)]

    def _compute(self, basis, frame, ent, eb, users, tdom):
        w30 = basis.win(30)
        exprs, zero = [], []
        for d in self._src(tdom):
            for s, a in self.vocab.cells_of(d):
                for k in self._ks:
                    exprs.append(basis.count(_cell(d, s, a) & basis.win(k)).alias(f"src__{d}__{s}__{a}__{k}d"))
                    zero.append(exprs[-1].meta.output_name())
        for d, n, m in self._ratios(tdom):
            def c(act, d=d):
                return basis.count((pl.col("domain") == d) & (pl.col("action") == act) & w30)
            exprs.append(_ratio(c(n), c(m)).alias(f"src__{d}__{n}_per_{m}_30d"))
        agg = _grouped(frame, users, exprs)
        for d in self._src(tdom):
            dist, dcols = _distinct(eb, ent, users, d, f"src__{d}")
            agg = agg.join(dist, on="user_id", how="full", coalesce=True)
            zero += dcols
        return _finish(agg, users, self.columns(tdom), zero)


class Trans(Block):
    """Label-free transitions over the last 30 days: domain-to-domain counts, switches, sessions, gaps."""

    name, shared = "trans", True

    def columns(self, tdom=None) -> list[str]:
        ds = self.vocab.domains
        return [f"trn__{a}_to_{b}" for a in ds for b in ds] + [
            "trn__n_switch", "trn__n_sessions", "trn__since_switch_h",
            "trn__dt_mean_s", "trn__dt_std_s", "trn__dt_p50_s", "trn__dt_p90_s",
        ]

    def _from_events(self, ev: pl.LazyFrame | pl.DataFrame, users, ctx: Ctx) -> pl.DataFrame:
        lo = ctx.c - TRANS_DAYS * DAY_US
        lf = (ev.lazy() if isinstance(ev, pl.DataFrame) else ev)
        lf = _semi(lf.filter(pl.col("ts") >= lo), users)
        lf = lf.select("user_id", "ts", "domain", "subdomain", "action", "item_id").sort(
            ["user_id", "ts", "domain", "subdomain", "action", "item_id"])
        lf = lf.with_columns(
            pl.col("domain").shift(1).over("user_id").alias("pd"),
            (pl.col("ts") - pl.col("ts").shift(1).over("user_id")).alias("dt"),
        )
        sw = pl.col("pd").is_not_null() & (pl.col("pd") != pl.col("domain"))
        dts = pl.col("dt") / 1e6
        exprs = [
            (pl.col("pd").is_not_null() & (pl.col("pd") == a) & (pl.col("domain") == b)).sum().alias(f"trn__{a}_to_{b}")
            for a in self.vocab.domains for b in self.vocab.domains
        ]
        exprs += [
            sw.sum().alias("trn__n_switch"),
            (1 + (pl.col("dt") > SESSION_GAP_US).sum()).alias("trn__n_sessions"),
            ((ctx.c - pl.col("ts").filter(sw).max()) / HOUR_US).cast(pl.Float64).alias("trn__since_switch_h"),
            dts.mean().alias("trn__dt_mean_s"), dts.std().alias("trn__dt_std_s"),
            dts.quantile(0.5, "lower").alias("trn__dt_p50_s"), dts.quantile(0.9, "lower").alias("trn__dt_p90_s"),
        ]
        cols = self.columns()
        nullable = {"trn__since_switch_h", "trn__dt_mean_s", "trn__dt_std_s", "trn__dt_p50_s", "trn__dt_p90_s"}
        return _finish(lf.group_by("user_id").agg(exprs), users, cols, [c for c in cols if c not in nullable])

    def raw(self, ev, users, ctx, tdom=None):
        return self._from_events(ev, users, ctx)

    def optimized(self, win: Source, users, ctx, tdom=None):
        return self._from_events(win.events, users, ctx)


def ntv(act: pl.DataFrame, tgt: pl.DataFrame, windows: tuple[int, ...]) -> pl.DataFrame:
    """Q3 redundancy audit: total non-target volume per window = act total - target total (exactly linear)."""
    j = act.select("user_id", *[f"act__n_{k}d" for k in windows]).join(
        tgt.select("user_id", *[f"tgt__n_{k}d" for k in windows]), on="user_id", how="left")
    return j.select("user_id", *[(pl.col(f"act__n_{k}d") - pl.col(f"tgt__n_{k}d").fill_null(0)).alias(f"ntv__n_{k}d") for k in windows])
