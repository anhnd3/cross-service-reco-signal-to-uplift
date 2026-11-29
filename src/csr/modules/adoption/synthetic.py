"""Synthetic T-ECD-shaped raw files with a *planted* cross-domain signal (for tests and `csr adoption smoke`).

Writes the same layout as the real raw data (``<domain>/events/<day>.pq`` with ``timestamp`` Duration,
``item_id`` strings, ``action_type``, ``subdomain``; ``items.pq``; ``users.pq``), so the whole pipeline
(interim -> catalog -> halfday -> index -> samples -> features -> ladder -> export) runs on it unchanged.

Latent user traits: activity ``a`` (scales events everywhere) and ``z``.
* B1 (marketplace clickout): hazard ``0.004 sqrt(a) exp(z)``; ``z`` also raises the *offers* click rate
  before adoption, so offers behaviour carries information that activity alone does not (cross-domain gain).
* A1 (retail order) and B2 (offers clickout): hazard depends on ``a`` only (expected cross-domain gain ~ 0).
* In the 10 days before adoption the target-domain click rate doubles (leading indicator for F_tgt).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from csr.core.time.split import DayCalendar
from csr.core.time.windows import DAY_US, Windows
from csr.modules.adoption.labels import OutcomeDef

DAY_LO, N_DAYS = 100, 130
WIN = Windows(W_days=30, B_days=14, H_days=7, embargo_hours=12, confirm_extra_days=7, feature_days=(1, 7, 30))
CAL = DayCalendar(name="synthetic", train=(131, 138, 145, 152, 159), val=(167, 174), test=(188, 195, 202),
                  inner_train=(131, 138), inner_val=(152,), W=30, B=14, H=7, g=0.5, conf_extra=7,
                  t_start=DAY_LO, t_end=DAY_LO + N_DAYS)
DEV_END = 188  # first test origin: the label window of the locked test starts here
OUTCOMES = {
    "A1": OutcomeDef("A1", "A", "retail", "order", "primary", "first_observed_retail_purchase_event"),
    "B1": OutcomeDef("B1", "B", "marketplace", "clickout", "secondary"),
    "B2": OutcomeDef("B2", "B", "offers", "clickout", "secondary"),
}
CLICK_THRESHOLD = {"A1": 5, "B1": 3, "B2": 3}
N_ITEMS = 400


def generate_raw(root: Path, n_users: int = 2000, seed: int = 7) -> pl.DataFrame:
    """Write raw-format files under ``root``; returns the latent table (user_id, hazards)."""
    rng = np.random.default_rng(seed)
    uid = (rng.permutation(n_users).astype(np.int64) * 7919 + 1000)  # spread ids over the hash buckets
    a = rng.lognormal(0.0, 0.6, n_users)
    z = rng.normal(0, 1, n_users)
    haz = {"A1": 0.004 * a, "B1": 0.004 * np.sqrt(a) * np.exp(z), "B2": 0.004 * a}
    t_adopt = {k: rng.exponential(1 / h) for k, h in haz.items()}  # days since DAY_LO
    days = np.arange(N_DAYS)

    def pre(k):  # 1 on the 10 days before adoption (leading indicator), else 0
        return ((days[None, :] >= t_adopt[k][:, None] - 10) & (days[None, :] < t_adopt[k][:, None])).astype(float)

    rows: dict[str, list[pl.DataFrame]] = {"retail": [], "marketplace": [], "offers": []}

    def emit(domain, sub, act, rate, prefix, item_off):
        lam = rate  # (n_users, n_days)
        n = rng.poisson(lam)
        u_idx, d_idx = np.nonzero(n)
        cnt = n[u_idx, d_idx]
        u_rep, d_rep = np.repeat(u_idx, cnt), np.repeat(d_idx, cnt)
        ts = (DAY_LO + d_rep).astype(np.int64) * DAY_US + rng.integers(0, DAY_US, len(d_rep))
        items = item_off + np.minimum(rng.zipf(1.6, len(d_rep)), N_ITEMS) - 1
        rows[domain].append(pl.DataFrame({
            "timestamp": pl.Series(ts).cast(pl.Duration("us")), "user_id": pl.Series(uid[u_rep]).cast(pl.UInt64),
            "item_id": [f"{prefix}_{i}" for i in items], "subdomain": pl.Series([sub] * len(ts), dtype=pl.Utf8),
            "action_type": act, "os": "android"}))

    ones = np.ones((n_users, N_DAYS))
    ar = a[:, None] * ones
    # offers: everyone; z raises the click rate (planted source signal for B1); everyone has a few events
    emit("offers", "-", "view", 0.8 * ar, "offer", 0)
    emit("offers", "-", "click", 0.06 * ar * np.exp(0.8 * z)[:, None] * (1 + pre("B2")), "offer", 0)
    emit("offers", "-", "like", 0.01 * ar, "offer", 0)
    # marketplace: smaller population
    mp_user = (rng.random(n_users) < 0.5)[:, None] * ones
    emit("marketplace", "catalog", "view", 0.30 * ar * mp_user, "mp", 0)
    emit("marketplace", "catalog", "click", 0.04 * ar * mp_user * (1 + pre("B1")), "mp", 0)
    emit("marketplace", None, "like", 0.01 * ar * mp_user, "mp", 0)
    # retail
    rt_user = (rng.random(n_users) < 0.6)[:, None] * ones
    emit("retail", "catalog", "view", 0.40 * ar * rt_user, "fmcg", 0)
    emit("retail", "catalog", "click", 0.06 * ar * rt_user * (1 + pre("A1")), "fmcg", 0)
    emit("retail", "search", "added_to_cart", 0.02 * ar * rt_user * (1 + pre("A1")), "nfmcg", N_ITEMS)
    # outcomes: first event at the continuous adoption time, then a few repeat events per day
    for key, dom, sub, act, prefix in (("A1", "retail", "other", "order", "fmcg"), ("B1", "marketplace", "catalog", "clickout", "mp"),
                                       ("B2", "offers", "-", "clickout", "offer")):
        ta = t_adopt[key]
        ok = ta < N_DAYS
        first_ts = (DAY_LO * DAY_US + (ta[ok] * DAY_US)).astype(np.int64)
        rows[dom].append(pl.DataFrame({
            "timestamp": pl.Series(first_ts).cast(pl.Duration("us")), "user_id": pl.Series(uid[ok]).cast(pl.UInt64),
            "item_id": [f"{prefix}_{i}" for i in rng.integers(0, N_ITEMS, ok.sum())],
            "subdomain": pl.Series([sub] * int(ok.sum()), dtype=pl.Utf8), "action_type": act, "os": "ios"}))
        after = np.where(days[None, :] > ta[:, None], 0.25 * np.sqrt(a)[:, None], 0.0)
        emit(dom, sub, act, after, prefix, 0)
    for dom, frames in rows.items():
        df = pl.concat(frames)
        (root / dom / "events").mkdir(parents=True, exist_ok=True)
        day = df["timestamp"].dt.total_days()
        for d in range(DAY_LO, DAY_LO + N_DAYS):
            part = df.filter(day == d)
            if dom == "offers":
                part = part.drop("subdomain", "os")
            if part.height == 0:  # keep one dummy-free file: skip, the pipeline tolerates empty days only via real data
                raise RuntimeError(f"synthetic day {d} of {dom} is empty; raise n_users")
            part.write_parquet(root / dom / "events" / f"{d:05d}.pq")
        lo = {"nfmcg": N_ITEMS}
        prefixes = sorted({x.split("_")[0] for x in df["item_id"].unique()})
        cat = pl.DataFrame({
            "item_id": [f"{p}_{i}" for p in prefixes for i in range(lo.get(p, 0), lo.get(p, 0) + N_ITEMS)],
        }).with_columns(pl.col("item_id").str.extract(r"(\d+)$").cast(pl.Int64).alias("n"))
        cat = cat.with_columns(
            (pl.col("n") % 17).cast(pl.UInt64).alias("brand_id"),
            pl.when(pl.col("n") % 5 == 0).then(None).otherwise(pl.lit("cat") + (pl.col("n") % 7).cast(pl.Utf8)).alias("category"),
            (10.0 + pl.col("n").cast(pl.Float64)).alias("price"),
        ).drop("n")
        cat.unique("item_id").write_parquet(root / dom / "items.pq")
    users = pl.DataFrame({"user_id": pl.Series(uid).cast(pl.UInt64), "socdem_cluster": pl.Series(rng.integers(0, 5, n_users)).cast(pl.UInt8),
                          "region": pl.Series(rng.integers(0, 4, n_users)).cast(pl.UInt8)})
    users.write_parquet(root / "users.pq")
    return pl.DataFrame({"user_id": uid, **{f"hazard_{k}": v for k, v in haz.items()}})


def oracle_scores(samples: pl.DataFrame, latent: pl.DataFrame, horizon_days: int) -> pl.DataFrame:
    """True P(first outcome in [t, t + H) | eligible) = 1 - exp(-h H); the PG1 oracle on synthetic data."""
    long = latent.unpivot(index="user_id", variable_name="outcome_id", value_name="h").with_columns(
        pl.col("outcome_id").str.replace("hazard_", ""))
    return samples.join(long, on=["user_id", "outcome_id"], how="left").with_columns(
        (1 - (-pl.col("h") * horizon_days).exp()).alias("s_oracle")).drop("h")


def synthetic_config():
    """A1Config for the synthetic data (small windows; dev scope ends at the first test origin)."""
    from csr.modules.adoption.config_a1 import A1Config

    return A1Config(raw={"synthetic": True, "eval": {"seeds": [17]}}, win=WIN, cal=CAL, outcomes=OUTCOMES,
                    click_threshold=CLICK_THRESHOLD, dev_end=DEV_END, t_end=CAL.t_end)


def build_synthetic_store(tmp: Path, n_users: int = 2000, seed: int = 7):
    """Run raw -> interim -> catalog -> halfday -> index on synthetic data; returns (store, cfg, latent, raw_root)."""
    from csr.modules.adoption.halfday import build_halfday
    from csr.modules.adoption.index import build_first_event, build_first_outcome
    from csr.modules.adoption.sources.tecd import write_catalog, write_interim
    from csr.modules.adoption.store import Store
    from csr.modules.adoption.vocab import TECD

    raw = tmp / "raw"
    latent = generate_raw(raw, n_users, seed)
    store, cfg = Store(tmp / "interim", tmp / "processed"), synthetic_config()
    days = range(DAY_LO, DAY_LO + N_DAYS)
    write_interim(raw, store.interim, TECD, days)
    write_catalog(raw, store.catalog_dir, store.events_dir)
    build_halfday(store, days, TECD.domains)
    build_first_event(store)
    build_first_outcome(store, {k: (o.domain, o.action) for k, o in cfg.outcomes.items()}, "dev", end_day=cfg.dev_end)
    return store, cfg, latent, raw
