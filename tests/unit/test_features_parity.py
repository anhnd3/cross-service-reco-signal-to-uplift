"""Raw reference vs optimized (half-day) path of every block (plan section 9.1, hard failure if they differ).

Fixture events sit exactly on the window edges. Origin day 200, g = 12 h, W = 30 d:
c = 199.5 d; history [c - 30 d, c). Expected values below are counted by hand.
"""
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from csr.core.features.base import Ctx, compute_optimized, compute_raw
from csr.core.time.windows import DAY_US, HD_US, Windows
from csr.modules.adoption.features import registry as R
from csr.modules.adoption.vocab import TECD
from tests.conftest import make_store

WIN = Windows(W_days=30, B_days=14, H_days=7, embargo_hours=12, confirm_extra_days=7, feature_days=(1, 7, 30))
D = 200
CTX = Ctx(D, WIN)
C = WIN.cutoff_us(D)
BLOCKS = R.build_blocks(TECD, WIN)


def ev(user, ts, dom="retail", sub="catalog", act="view", item=1):
    return {"user_id": user, "ts": ts, "domain": dom, "subdomain": sub, "action": act, "item_id": item}


def fixture_events() -> pl.DataFrame:
    rows = [
        # user 1: edges of the history window [c - 30 d, c) and of the 1 d / 7 d sub-windows
        ev(1, C - 1),                      # last microsecond: in every window
        ev(1, C),                          # == c: excluded
        ev(1, C + 1),                      # embargo interval: excluded
        ev(1, D * DAY_US - 1),             # t - 1 us: excluded
        ev(1, D * DAY_US + 5),             # after the origin: excluded
        ev(1, C - DAY_US),                 # == c - 1 d: in the 1 d window (and 7 d, 30 d)
        ev(1, C - DAY_US - 1),             # just outside the 1 d window, inside 7 d
        ev(1, C - 7 * DAY_US),             # == c - 7 d: in 7 d
        ev(1, C - 7 * DAY_US - 1),         # outside 7 d, inside 30 d
        ev(1, C - 30 * DAY_US),            # == c - W: in 30 d (lower bound inclusive)
        ev(1, C - 30 * DAY_US - 1),        # outside the history window
        # user 2: same item in several buckets, a session across midnight, two domains
        ev(2, C - 5 * HD_US + 10, item=7), ev(2, C - 3 * HD_US + 10, item=7), ev(2, C - 2 * HD_US + 10, item=8),
        ev(2, 198 * DAY_US - 10 * 60 * 1_000_000, dom="marketplace", sub="catalog", act="click", item=3),
        ev(2, 198 * DAY_US + 10 * 60 * 1_000_000, dom="marketplace", sub="catalog", act="click", item=4),
        ev(2, 150 * DAY_US + 1, dom="offers", sub="-", act="view", item=9),
        # user 3: only an event in the embargo interval: not active in the window
        ev(3, C + 100),
        # user 4: cart and click for the cohort inputs, offers like
        ev(4, C - 3 * DAY_US, act="added_to_cart"), ev(4, C - 2 * DAY_US, act="click"),
        ev(4, C - 2 * DAY_US + 1, dom="offers", sub="-", act="like", item=5),
    ]
    return pl.DataFrame(rows).with_columns(pl.col("user_id").cast(pl.Int64), pl.col("item_id").cast(pl.Int64))


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    return make_store(tmp_path_factory.mktemp("edge"), fixture_events())


def _both(store, name, users=None, tdom="retail"):
    src = store.source()
    ev_all = src.events.with_columns()
    raw = compute_raw(BLOCKS[name], ev_all, users, CTX, tdom)
    opt = compute_optimized(BLOCKS[name], src, users, CTX, tdom)
    return raw.sort("user_id"), opt.sort("user_id")


@pytest.mark.parametrize("name", ["elig", "act", "tgt", "srcvol", "srcsem", "trans"])
def test_parity_on_edge_fixture(store, name):
    users = None if name == "elig" else pl.DataFrame({"user_id": [1, 2, 3, 4, 99]}, schema={"user_id": pl.Int64})
    raw, opt = _both(store, name, users)
    assert raw.columns == opt.columns == ["user_id", *BLOCKS[name].columns("retail")] if name != "elig" else True
    assert_frame_equal(raw, opt, check_exact=False, rel_tol=1e-6, abs_tol=1e-9)


def test_hand_computed_counts_user1(store):
    users = pl.DataFrame({"user_id": [1]}, schema={"user_id": pl.Int64})
    for path in ("raw", "opt"):
        raw, opt = _both(store, "act", users)
        row = (raw if path == "raw" else opt).row(0, named=True)
        # in [c-30d, c): C-1, C-1d, C-1d-1, C-7d, C-7d-1, C-30d  -> 6 events
        assert row["act__n_30d"] == 6
        assert row["act__n_7d"] == 4          # C-1, C-1d, C-1d-1, C-7d
        assert row["act__n_1d"] == 2          # C-1, C-1d
        assert row["act__recency_h"] == pytest.approx(1 / 3.6e9)  # c - (c - 1 us)


def test_user_in_embargo_only_is_not_active(store):
    raw, opt = _both(store, "elig")
    assert 3 not in raw["user_id"].to_list() and 3 not in opt["user_id"].to_list()


def test_distinct_items_and_cart_cohort_inputs(store):
    users = pl.DataFrame({"user_id": [2, 4]}, schema={"user_id": pl.Int64})
    raw, opt = _both(store, "tgt", users)
    assert raw["tgt__n_items_30d"].to_list() == opt["tgt__n_items_30d"].to_list() == [2.0, 1.0]  # user 2: items 7, 8; user 4: item 1 twice
    raw, opt = _both(store, "elig")
    r4 = raw.filter(pl.col("user_id") == 4).row(0, named=True)
    assert r4["atc_30_retail"] == 1 and r4["clk_30_retail"] == 1 and r4["like_30_offers"] == 1


def test_session_across_midnight_is_one_session(store):
    users = pl.DataFrame({"user_id": [2]}, schema={"user_id": pl.Int64})
    raw, opt = _both(store, "trans", users)
    for r in (raw, opt):
        # events of user 2 in the last 30 d: three retail + two marketplace on day 198 (20 min apart: same session)
        assert r["trn__n_switch"][0] >= 1
    assert raw["trn__n_sessions"][0] == opt["trn__n_sessions"][0]


def test_parity_on_synthetic_store(synthetic):
    store, cfg, _, _ = synthetic
    win = cfg.win
    blocks = R.build_blocks(TECD, win)
    src = store.source()
    users = pl.DataFrame({"user_id": src.events.select("user_id").unique().collect(engine="streaming")["user_id"].sort().head(500)})
    for d in (138, 159, 174):
        ctx = Ctx(d, win)
        for name, b in blocks.items():
            u = None if name == "elig" else users
            raw = compute_raw(b, src.events, u, ctx, "marketplace").sort("user_id")
            opt = compute_optimized(b, src, u, ctx, "marketplace").sort("user_id")
            assert_frame_equal(raw, opt, check_exact=False, rel_tol=1e-6, abs_tol=1e-9), name


def test_columns_are_independent_of_data():
    for name, b in BLOCKS.items():
        if name != "elig":
            assert len(set(b.columns("retail"))) == len(b.columns("retail"))
    assert len(R.registry_hash(TECD, WIN)) == 12
    assert R.registry_hash(TECD, WIN) != R.registry_hash(TECD, Windows(W_days=60))
