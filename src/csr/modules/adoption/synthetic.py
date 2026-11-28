"""Synthetic events with a *planted* cross-domain signal, for smoke tests.

Each user has activity a (drives event volume everywhere) and a hidden trait z.
z raises both the share of 'order' actions in retail and the hazard of adopting
marketplace. So retail behaviour carries information about marketplace adoption
that activity alone does not. Offers adoption depends on activity only, so the
expected cross-domain gain for target 'offers' is ~0.
"""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

T0 = datetime(2025, 1, 1, tzinfo=UTC)


def generate(
    n_users: int = 3000, n_days: int = 212, seed: int = 7, return_latent: bool = False
):
    rng = np.random.default_rng(seed)
    a = rng.lognormal(0.0, 0.6, n_users)
    z = rng.normal(0, 1, n_users)
    p_order = 1 / (1 + np.exp(-(-1.0 + 1.5 * z)))
    # adoption day of marketplace (hazard depends on a mildly and z strongly)
    h_mp = 0.004 * np.sqrt(a) * np.exp(1.0 * z)
    d_mp = rng.exponential(1 / h_mp)
    h_of = 0.004 * a
    d_of = rng.exponential(1 / h_of)
    rows_u, rows_t, rows_d, rows_a, rows_v = [], [], [], [], []

    def emit(u: int, day: int, dom: str, act: str, n: int) -> None:
        if n <= 0:
            return
        secs = rng.integers(0, 86400, n)
        rows_u.extend([u] * n)
        rows_t.extend((day * 86400 + secs).tolist())
        rows_d.extend([dom] * n)
        rows_a.extend([act] * n)
        rows_v.extend(rng.gamma(2.0, 10.0, n).tolist())

    for u in range(n_users):
        for day in range(n_days):
            n_r = rng.poisson(0.3 * a[u])
            k = rng.binomial(n_r, p_order[u])
            emit(u, day, "retail", "order", k)
            emit(u, day, "retail", "view", n_r - k)
            if day >= d_mp[u]:
                emit(u, day, "marketplace", "order", rng.poisson(0.15 * a[u]))
            else:
                emit(u, day, "marketplace", "view", rng.poisson(0.01 * a[u]))
            if day >= d_of[u]:
                emit(u, day, "offers", "transition", rng.poisson(0.1 * a[u]))
            else:
                emit(u, day, "offers", "view", rng.poisson(0.03 * a[u]))
    ts = np.array(rows_t, dtype="int64") * 1000 + int(T0.timestamp() * 1000)
    events = pl.DataFrame(
        {
            "user_id": np.array(rows_u, dtype="int64"),
            "ts": pl.Series(ts).cast(pl.Datetime("ms", "UTC")),
            "domain": rows_d,
            "action": rows_a,
            "value": np.array(rows_v, dtype="float32"),
        }
    )
    if not return_latent:
        return events
    latent = pl.DataFrame({
        "user_id": np.arange(n_users, dtype="int64"),
        "hazard_marketplace": h_mp, "hazard_offers": h_of,
    })
    return events, latent


def oracle_scores(samples: pl.DataFrame, latent: pl.DataFrame, horizon_days: int) -> pl.DataFrame:
    """True P(adopt within H | eligible) = 1 - exp(-h * H); the PG1 oracle on synthetic data."""
    long = latent.unpivot(index="user_id", variable_name="target", value_name="h").with_columns(
        pl.col("target").str.replace("hazard_", "")
    )
    return samples.join(long, on=["user_id", "target"], how="left").with_columns(
        (1 - (-pl.col("h") * horizon_days).exp()).alias("s_oracle")
    ).drop("h")


def day(d: int) -> datetime:
    return T0 + timedelta(days=d)
