"""Leakage canary through BOTH paths (plan section 10, hard failure): events with ts >= c must never move a feature.

Poison = events at c, c + 1 us, 11 h later, t - 1 us, t, t + H, in every domain and many cells, for many users
(including users that have no history). Features, eligibility counts and samples must be identical.
"""
import polars as pl
from polars.testing import assert_frame_equal

from csr.core.features.base import Ctx, compute_optimized, compute_raw
from csr.core.time.windows import DAY_US, Windows
from csr.modules.adoption.features import registry as R
from csr.modules.adoption.vocab import TECD
from tests.conftest import make_store
from tests.unit.test_features_parity import WIN, D, fixture_events

CTX = Ctx(D, WIN)
BLOCKS = R.build_blocks(TECD, WIN)


def _poison(c: int, n_users: int = 6) -> pl.DataFrame:
    rows = []
    for u in range(1, n_users + 1):
        for off in (0, 1, 11 * 3_600_000_000, DAY_US // 2 - 1, DAY_US // 2, 7 * DAY_US):
            for dom, sub, act in (("retail", "other", "order"), ("marketplace", "catalog", "clickout"), ("offers", "-", "clickout"),
                                  ("retail", "catalog", "view")):
                rows.append({"user_id": u, "ts": c + off, "domain": dom, "subdomain": sub, "action": act, "item_id": 900 + off % 7})
    return pl.DataFrame(rows).with_columns(pl.col("user_id").cast(pl.Int64), pl.col("item_id").cast(pl.Int64))


def _features(store, users):
    out = {}
    src = store.source()
    for name, b in BLOCKS.items():
        u = None if name == "elig" else users
        out[(name, "raw")] = compute_raw(b, src.events, u, CTX, "retail").sort("user_id")
        out[(name, "opt")] = compute_optimized(b, src, u, CTX, "retail").sort("user_id")
    return out


def test_future_events_do_not_move_features_on_either_path(tmp_path):
    users = pl.DataFrame({"user_id": [1, 2, 3, 4, 5, 6]}, schema={"user_id": pl.Int64})
    base = _features(make_store(tmp_path / "a", fixture_events()), users)
    poisoned = _features(make_store(tmp_path / "b", pl.concat([fixture_events(), _poison(WIN.cutoff_us(D))])), users)
    for key, df in base.items():
        if key[0] == "elig":  # users 5, 6 only exist in the poison; compare on the original users
            assert_frame_equal(df, poisoned[key].filter(pl.col("user_id").is_in(df["user_id"].implode())), check_exact=False, rel_tol=1e-9)
            assert not set(poisoned[key]["user_id"]) - set(df["user_id"]), f"{key}: poison made new users active"
        else:
            assert_frame_equal(df, poisoned[key], check_exact=False, rel_tol=1e-9)


def test_canary_detects_a_broken_embargo(tmp_path):
    """Sanity check of the canary itself: with g = 0 the event at t - 1 us is inside the window and must show."""
    win0 = Windows(W_days=30, B_days=14, H_days=7, embargo_hours=0, confirm_extra_days=7, feature_days=(1, 7, 30))
    ctx0, c0 = Ctx(D, win0), win0.cutoff_us(D)
    users = pl.DataFrame({"user_id": [1]}, schema={"user_id": pl.Int64})
    act = R.build_blocks(TECD, win0)["act"]
    a = compute_optimized(act, make_store(tmp_path / "a", fixture_events()).source(), users, ctx0)
    extra = pl.DataFrame([{"user_id": 1, "ts": c0 - 1, "domain": "retail", "subdomain": "catalog", "action": "view", "item_id": 1}]
                         ).with_columns(pl.col("user_id").cast(pl.Int64), pl.col("item_id").cast(pl.Int64))
    b = compute_optimized(act, make_store(tmp_path / "b", pl.concat([fixture_events(), extra])).source(), users, ctx0)
    assert b["act__n_1d"][0] == a["act__n_1d"][0] + 1


def test_guard_rejects_a_misaligned_window():
    import pytest

    with pytest.raises(ValueError, match="multiple of 12 h"):
        Windows(embargo_hours=5)
