from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from csr.core.time.windows import HD_US
from csr.modules.adoption.halfday import build_halfday
from csr.modules.adoption.store import Store, part_path
from csr.modules.adoption.vocab import TECD

T0 = datetime(2025, 1, 1, tzinfo=UTC)


def day(d: int) -> datetime:
    return T0 + timedelta(days=d)


@pytest.fixture(scope="session")
def events():
    """Legacy Datetime event frame for the sequence builder (Track M): 400 users, 212 days."""
    rng = np.random.default_rng(3)
    n_users, n_days = 400, 212
    a = rng.lognormal(0.0, 0.6, n_users)
    rows = []
    for dom, act, rate in (("retail", "view", 0.5), ("retail", "order", 0.05), ("marketplace", "view", 0.2),
                           ("marketplace", "order", 0.03), ("offers", "view", 0.1), ("offers", "transition", 0.02)):
        n = rng.poisson(rate * a[:, None] * np.ones((n_users, n_days)))
        u, d = np.nonzero(n)
        c = n[u, d]
        u, d = np.repeat(u, c), np.repeat(d, c)
        ts = d.astype(np.int64) * 86_400_000 + rng.integers(0, 86_400_000, len(d)) + int(T0.timestamp() * 1000)
        rows.append(pl.DataFrame({"user_id": u.astype(np.int64), "ts": pl.Series(ts).cast(pl.Datetime("ms", "UTC")),
                                  "domain": dom, "action": act, "value": pl.Series(np.ones(len(d)), dtype=pl.Float32)}))
    return pl.concat(rows).sort(["user_id", "ts"])


def make_store(tmp: Path, ev: pl.DataFrame, vocab=TECD) -> Store:
    """Interim-format events (user_id, ts, domain, subdomain, action, item_id, uhash) -> events + half-day tables."""
    from csr.core.hashing import uhash_v1

    store = Store(tmp / "interim", tmp / "processed")
    ev = ev.with_columns(uhash_v1(pl.col("user_id")).alias("uhash"), (pl.col("ts") // (2 * HD_US)).alias("day"))
    for (dom, d), part in ev.partition_by(["domain", "day"], as_dict=True).items():
        p = part_path(store.events_dir, dom, d)
        p.parent.mkdir(parents=True, exist_ok=True)
        part.drop("domain", "day").sort("uhash", "user_id", "ts", "action", "subdomain", "item_id").write_parquet(p)
    days = range(int(ev["day"].min()), int(ev["day"].max()) + 1)
    # build_halfday skips missing (domain, day) files: create empty ones so that every day exists
    for dom in vocab.domains:
        for d in days:
            p = part_path(store.events_dir, dom, d)
            if not p.exists():
                p.parent.mkdir(parents=True, exist_ok=True)
                ev.clear().drop("domain", "day").write_parquet(p)
    build_halfday(store, days, vocab.domains)
    return store


@pytest.fixture(scope="session")
def synthetic(tmp_path_factory):
    """Raw synthetic T-ECD-shaped files run through the real interim/catalog/halfday/index stages."""
    from csr.modules.adoption.synthetic import build_synthetic_store

    store, cfg, latent, raw = build_synthetic_store(tmp_path_factory.mktemp("syn"), n_users=6000, seed=11)
    return store, cfg, latent, raw
