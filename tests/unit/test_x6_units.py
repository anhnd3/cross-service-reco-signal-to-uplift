"""X6 units on hand-built (synthetic) frames: column counts, window edges and leakage of the blocks, missing rules, the lattice maths, k-means, the decision rule, the guards and the E0 re-analysis."""

import json
import subprocess
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from csr.core.features.base import Ctx, window_events
from csr.core.time.windows import DAY_US, HOUR_US, Windows
from csr.modules.adoption import x6_blocks as B
from csr.modules.adoption import x6_lattice as LAT

WIN = Windows()  # W = 60, g = 12 h, as registered
CTX = Ctx(1150, WIN)
C = CTX.c  # 1149.5 d
D = DAY_US
H = HOUR_US


# ------------------------------------------------------------------------------------------------ registry and column counts
def test_registered_column_counts_and_names():
    assert len(B.v_columns(B.v_windows(WIN))) == 29 and B.v_windows(WIN) == (7, 30, 60)
    assert len(B.l_columns()) == 50 and [len(B.l_columns_domain(B.LSPEC, d)) for d in ("retail", "marketplace", "reviews", "offers")] == [14, 14, 14, 8]
    assert len(B.r_columns(B.r_windows(WIN), 23, False)) == 55 and len(B.r_columns(B.r_windows(WIN), 23, True)) == 26
    assert len(B.sec_columns()) == 65
    r, rn = B.r_columns((7, 30, 60), 23, False), B.r_columns((7, 30, 60), 23, True)
    assert set(rn) <= set(r) and set(r) - set(rn) == {f"rcpt__n_m_{k}_{w}d" for k in ("retail", "mkt") for w in (7, 30, 60)} | {f"rcpt__cat{j:02d}_share_30d" for j in range(23)}
    cols = B.l_columns()
    assert len(cols) == len(set(cols)) and "lng__retail__order__60_180d" in cols and "lng__offers__recency_h" in cols and "lng__reviews__r12__180_365d" in cols
    assert not [c for c in cols if c.startswith("lng__offers__") and "365" in c]  # no 365-day window for offers
    assert not [c for c in B.v_columns((7, 30, 60)) + B.r_columns((7, 30, 60), 23, False) if c.endswith("_1d")]  # no 1-day window in V and R
    assert len(B.l_tgt_columns(B.LSPEC, "retail")) == 14 and len(B.l_src_columns(B.LSPEC, "retail")) == 14 + 8 + 14 and len(B.l_src_columns(B.LSPEC, "offers")) == 14 + 14 + 14


def test_core_registry_hash_is_unchanged_and_the_source_split_passes_on_the_registered_config():
    from csr.modules.adoption import x6_arms as A
    from csr.modules.adoption.config_a1 import a1_config
    from csr.modules.adoption.features import registry as R

    cfg = a1_config(Path(__file__).resolve().parents[2] / "configs" / "experiments" / "a1" / "e1_1_ladder.yaml")
    assert R.storage_hash(cfg.vocab, cfg.win) == "649ba0f353a1"
    out = A.registry_check(cfg)
    for oid, t in out["targets"].items():
        assert t["base"] + t["U1"] + t["U2"] == t["n_q5"] and t["U1"] > 0 and t["U2"] > 0
    assert {t["target_domain"] for t in out["targets"].values()} == {"retail", "marketplace", "offers"} and out["targets"]["A1"]["base"] == 67 and out["targets"]["B2"]["act_in_base"] == 7
    assert A.unit_of("lng__retail__n_60_180d", "retail") == "base" and A.unit_of("lng__retail__n_60_180d", "offers") == "U1" and A.unit_of("lng__reviews__any", "offers") == "U3"
    assert A.unit_of("rev__has_rev", "retail") == "U3" and A.unit_of("pay__n_7d", "retail") == "U4" and A.unit_of("rcpt__has_rcpt", "retail") == "U5"
    with pytest.raises(KeyError):
        A.unit_of("mystery__x", "retail")
    with pytest.raises(AssertionError, match="registered"):
        A.registry_check(cfg, expected_hash="000000000000")


# ------------------------------------------------------------------------------------------------ block V
def rev_ev(rows):
    """rows: (user_id, ts, rating, brand_id, has_text)."""
    return pl.DataFrame({"user_id": [r[0] for r in rows], "ts": [r[1] for r in rows], "rating": [r[2] for r in rows], "brand_id": [r[3] for r in rows], "has_text": [r[4] for r in rows]},
                        schema={"user_id": pl.Int64, "ts": pl.Int64, "rating": pl.Int64, "brand_id": pl.Int64, "has_text": pl.Boolean})


def test_block_v_values_edges_missing_rules_and_the_cutoff():
    users = pl.DataFrame({"user_id": [1, 2, 3]})
    rows = [(1, C - 1, 5, 10, True), (1, C - 6 * D, 3, 10, False), (1, C - 20 * D, 1, 11, False), (1, C - 59 * D, 4, 12, True), (1, C - 60 * D, 5, 13, False),  # the last one is at c - W: inside [c-W, c)
            (2, C - 61 * D, 5, 10, True)]  # outside W
    ev = window_events(rev_ev(rows).lazy(), CTX).collect()
    b = B.v_block(ev, users, CTX, B.v_windows(WIN))
    assert b.columns == ["user_id", *B.v_columns((7, 30, 60))] and all(t == pl.Float32 for t in b.schema.values() if t != b.schema["user_id"])
    u1 = b.filter(pl.col("user_id") == 1).row(0, named=True)
    assert (u1["rev__n_7d"], u1["rev__n_30d"], u1["rev__n_60d"]) == (2, 3, 5) and u1["rev__n_r12_30d"] == 1 and u1["rev__n_r3_7d"] == 1 and u1["rev__n_r5_60d"] == 2 and u1["rev__n_r4_60d"] == 1
    assert u1["rev__n_text_60d"] == 2 and u1["rev__n_brands_60d"] == 4 and u1["rev__n_brands_30d"] == 2 and u1["rev__active_days_60d"] == 5 and u1["rev__rating_mean_30d"] == pytest.approx(3.0)
    assert u1["rev__recency_h"] == pytest.approx(1 / H) and u1["rev__has_rev"] == 1
    for uid in (2, 3):  # no review in W: zeros, NaN for the mean and the recency, flag 0
        u = b.filter(pl.col("user_id") == uid).row(0, named=True)
        assert u["rev__n_60d"] == 0 and u["rev__n_brands_60d"] == 0 and u["rev__active_days_7d"] == 0 and u["rev__has_rev"] == 0
        assert u["rev__rating_mean_30d"] is None or np.isnan(u["rev__rating_mean_30d"])
        assert u["rev__recency_h"] is None or np.isnan(u["rev__recency_h"])
    after = rev_ev([*rows, (1, C, 1, 99, True), (1, C + 3 * D, 5, 98, True), (3, C + 1, 2, 97, False)])  # events at or after c never change the block
    b2 = B.v_block(window_events(after.lazy(), CTX).collect(), users, CTX, B.v_windows(WIN))
    assert b2.equals(b)


# ------------------------------------------------------------------------------------------------ block L
def l_ev(rows):
    return pl.DataFrame({"user_id": [r[0] for r in rows], "ts": [r[1] for r in rows], "action": [r[2] for r in rows]}, schema={"user_id": pl.Int64, "ts": pl.Int64, "action": pl.Utf8})


def test_long_windows_never_overlap_w_and_the_guard_asserts_hi_le_c():
    for dom, ws in B.LSPEC.windows.items():
        for tag, lo, hi in ws:
            assert hi >= WIN.W_days and lo > hi, (dom, tag)  # ends at c - 60 d at the latest
    ev = l_ev([(1, C - 59 * D, "view"), (1, C - 60 * D, "view"), (1, C - 61 * D, "view"), (1, C - 180 * D, "view"), (1, C - 181 * D, "view"), (1, C + D, "view")])
    got = B.range_events(ev.lazy(), CTX, 180, 60, 60).collect()["ts"].to_list()
    assert sorted(got) == sorted([C - 61 * D, C - 180 * D])  # [c-180d, c-60d): the lower bound is inclusive, c - 60 d belongs to W
    with pytest.raises(AssertionError, match="overlaps W"):
        B.range_events(ev.lazy(), CTX, 180, 59, 60)
    with pytest.raises(AssertionError):
        B.range_events(ev.lazy(), CTX, 60, 180, 60)
    with pytest.raises(AssertionError, match="range window"):
        B.range_events(ev.lazy(), CTX, 10, -1)


def test_block_l_values_missing_rules_and_independence_of_later_events():
    users = pl.DataFrame({"user_id": [1, 2, 3]})
    L = B.LSPEC
    rows = [(1, C - 61 * D, "view"), (1, C - 100 * D, "order"), (1, C - 100 * D + 5, "order"), (1, C - 179 * D, "click"), (1, C - 200 * D, "view"), (1, C - 364 * D, "added_to_cart"),
            (2, C - 400 * D, "view")]  # outside every window
    full = rows + [(1, C - 30 * D, "order"), (1, C, "order"), (3, C + 5 * D, "view")]  # inside W and after c: never inside a long window
    mx, mn = L.span("retail")
    assert (mx, mn) == (365, 60)

    def blk(r):
        return B.l_domain_block(B.range_events(l_ev(r).lazy(), CTX, mx, mn, 60).collect(), users, CTX, "retail", L)

    b = blk(rows)
    assert b.columns == ["user_id", *B.l_columns_domain(L, "retail")]
    u1 = b.filter(pl.col("user_id") == 1).row(0, named=True)
    assert (u1["lng__retail__view__60_180d"], u1["lng__retail__order__60_180d"], u1["lng__retail__click__60_180d"], u1["lng__retail__n_60_180d"], u1["lng__retail__active_days_60_180d"]) == (1, 2, 1, 4, 3)
    assert u1["lng__retail__view__180_365d"] == 1 and u1["lng__retail__added_to_cart__180_365d"] == 1 and u1["lng__retail__n_180_365d"] == 2 and u1["lng__retail__any"] == 1
    assert u1["lng__retail__recency_h"] == pytest.approx((61 * D) / H)  # last event before c - 60 d
    for uid in (2, 3):
        u = b.filter(pl.col("user_id") == uid).row(0, named=True)
        assert u["lng__retail__n_60_180d"] == 0 and u["lng__retail__any"] == 0 and u["lng__retail__active_days_180_365d"] == 0 and (u["lng__retail__recency_h"] is None or np.isnan(u["lng__retail__recency_h"]))
    assert blk(full).equals(b)  # events in W and at or after c do not change the block
    # offers: only the 60-120 day window, 8 columns
    o = B.l_domain_block(B.range_events(l_ev([(1, C - 100 * D, "clickout"), (1, C - 130 * D, "clickout")]).lazy(), CTX, 120, 60, 60).collect(), users, CTX, "offers", L)
    assert o.width == 1 + 8 and o.filter(pl.col("user_id") == 1)["lng__offers__clickout__60_120d"].item() == 1


def test_block_l_reviews_use_rating_bands_and_coverage_is_asserted(tmp_path):
    users = pl.DataFrame({"user_id": [1]})
    ev = pl.DataFrame({"user_id": [1, 1, 1, 1], "ts": [C - 70 * D, C - 71 * D, C - 72 * D, C - 73 * D], "rating": [1, 3, 4, 5], "brand_id": [1, 2, 3, 4], "has_text": [False] * 4})
    b = B.l_domain_block(B.range_events(ev.lazy(), CTX, 365, 60, 60).collect(), users, CTX, "reviews", B.LSPEC).row(0, named=True)
    assert (b["lng__reviews__r12__60_180d"], b["lng__reviews__r3__60_180d"], b["lng__reviews__r4__60_180d"], b["lng__reviews__r5__60_180d"], b["lng__reviews__n_60_180d"]) == (1, 1, 1, 1, 4)
    from types import SimpleNamespace

    from csr.modules.adoption import x6_data as D6

    lay = D6.Layout(store=SimpleNamespace(events_dir=tmp_path / "ev"), hist=tmp_path / "h", small_lo=1082)  # an empty history: the first needed day of retail (784) is covered by the registered first day only
    with pytest.raises(D6.CoverageError, match="history starts"):
        B.assert_long_coverage(D6.Layout(store=None, hist=tmp_path / "h", hist_first={"retail": 800, "marketplace": 516, "offers": 1022, "reviews": 0}), CTX, B.LSPEC)
    with pytest.raises(D6.CoverageError, match="missing"):
        B.assert_long_coverage(lay, CTX, B.LSPEC)  # first day is covered, the day files are not there


# ------------------------------------------------------------------------------------------------ block R
def rc_ev(rows):
    """rows: (user_id, ts, count, price, hash, fmcg, nfmcg, m_retail, m_mkt, cat)."""
    cols = ["user_id", "ts", "count", "price", "transaction_hash", "is_fmcg", "is_nfmcg", "m_retail", "m_mkt", "cat"]
    return pl.DataFrame({c: [r[i] for r in rows] for i, c in enumerate(cols)}, schema={"user_id": pl.Int64, "ts": pl.Int64, "count": pl.Float64, "price": pl.Float64, "transaction_hash": pl.Utf8,
                                                                                         "is_fmcg": pl.Boolean, "is_nfmcg": pl.Boolean, "m_retail": pl.Boolean, "m_mkt": pl.Boolean, "cat": pl.UInt8})


def test_block_r_values_sentinel_nocat_and_the_cutoff():
    users = pl.DataFrame({"user_id": [1, 2]})
    S = B.SENTINEL
    rows = [(1, C - 1 * D, 2.0, -3.0, "a", True, False, True, False, 0), (1, C - 2 * D, 1.0, None, S, False, True, False, True, 1), (1, C - 3 * D, 1.0, 1.5, S, True, False, False, False, None),
            (1, C - 10 * D, 1.0, -1.0, "b", False, True, False, True, 1), (1, C - 40 * D, 4.0, 2.0, "a", True, False, True, False, 0)]
    ev = lambda r: window_events(rc_ev(r).lazy(), CTX).collect()
    b = B.r_block(ev(rows), users, CTX, (7, 30, 60), 3, False)
    assert b.columns == ["user_id", *B.r_columns((7, 30, 60), 3, False)]
    u = b.filter(pl.col("user_id") == 1).row(0, named=True)
    assert u["rcpt__n_7d"] == 3 and u["rcpt__n_rcpt_7d"] == 1 and u["rcpt__abs_price_7d"] == pytest.approx(4.5) and u["rcpt__n_fmcg_7d"] == 2 and u["rcpt__n_nfmcg_7d"] == 1  # sentinel rows count as rows, not as receipts
    assert u["rcpt__fmcg_share_7d"] == pytest.approx(2 / 3) and u["rcpt__count_7d"] == pytest.approx(4.0) and u["rcpt__n_m_retail_7d"] == 1 and u["rcpt__n_m_mkt_7d"] == 1
    assert u["rcpt__n_30d"] == 4 and u["rcpt__n_rcpt_30d"] == 2 and u["rcpt__n_60d"] == 5 and u["rcpt__n_rcpt_60d"] == 2 and u["rcpt__active_days_60d"] == 5
    assert u["rcpt__cat00_share_30d"] == pytest.approx(1 / 3) and u["rcpt__cat01_share_30d"] == pytest.approx(2 / 3) and u["rcpt__cat02_share_30d"] == pytest.approx(0.0)  # categorised matched rows of 30 d: 3 of 4
    assert u["rcpt__recency_h"] == pytest.approx(24.0) and u["rcpt__has_rcpt"] == 1
    e = b.filter(pl.col("user_id") == 2).row(0, named=True)
    assert e["rcpt__n_60d"] == 0 and e["rcpt__has_rcpt"] == 0 and e["rcpt__abs_price_30d"] == 0
    assert all(e[c] is None or np.isnan(e[c]) for c in ("rcpt__fmcg_share_30d", "rcpt__recency_h", "rcpt__cat00_share_30d"))
    nb = B.r_block(ev([r for r in rows if not (r[7] or r[8])]), users, CTX, (7, 30, 60), 3, True)  # R_nocat: the matched rows were removed upstream, no n_m_* and no category columns
    assert nb.columns == ["user_id", *B.r_columns((7, 30, 60), 3, True)] and nb.filter(pl.col("user_id") == 1)["rcpt__n_60d"].item() == 1
    later = rows + [(1, C, 1.0, 1.0, "z", True, False, True, False, 0), (2, C + D, 1.0, 1.0, "y", True, False, False, False, None)]
    assert B.r_block(ev(later), users, CTX, (7, 30, 60), 3, False).equals(b)  # events at or after c never change the block


def test_receipt_catalog_checks_the_registered_hashes(tmp_path):
    small = tmp_path / "small"
    for d, p in (("retail", "fmcg"), ("marketplace", "nfmcg")):
        (small / d).mkdir(parents=True)
        pl.DataFrame({"item_id": [f"{p}_{i}" for i in range(5)], "category": ["A", None, "B", "A", "C"]}).write_parquet(small / d / "items.pq")
    cat, sets = B.build_receipt_configs(small)
    assert cat["categories"] == ["A", "B", "C"] and cat["n"] == 3 and sets["retail"]["n"] == 5
    c = B.load_receipt_catalog(small, cat, sets)
    assert c.height == 10 and c.filter(pl.col("m_retail"))["item_id"].str.starts_with("fmcg_").all() and c.filter(pl.col("cat").is_null()).height == 2
    sets["retail"]["sha256"] = "0" * 64
    with pytest.raises(AssertionError, match="registered"):
        B.load_receipt_catalog(small, cat, sets)
    # a duplicated item id in a catalogue must not duplicate receipt rows in the join (one catalogue row per id)
    pl.DataFrame({"item_id": ["fmcg_0", "fmcg_0", "fmcg_1"], "category": [None, "B", "A"]}).write_parquet(small / "retail" / "items.pq")
    cat2, sets2 = B.build_receipt_configs(small)
    c2 = B.load_receipt_catalog(small, cat2, sets2)
    assert c2["item_id"].n_unique() == c2.height and c2.filter(pl.col("item_id") == "fmcg_0")["m_retail"].item() and c2.filter(pl.col("item_id") == "fmcg_0")["cat"].item() is not None
    rc = pl.DataFrame({"approximate_item_id": ["fmcg_0", "fmcg_1", "nfmcg_3"]})
    assert rc.join(c2, left_on="approximate_item_id", right_on="item_id", how="left").height == 3


# ------------------------------------------------------------------------------------------------ block S, k-means
def test_spherical_kmeans_is_deterministic_and_clusters_by_direction():
    rng = np.random.default_rng(0)
    dirs = np.eye(8)[:4]
    x = np.concatenate([d + 0.05 * rng.normal(size=(60, 8)) for d in dirs]) * rng.uniform(0.5, 3, (240, 1))  # the norm must not matter
    a1, c1, info = B.spherical_kmeans(x, 4, 17, 100, "cpu")
    a2, _, _ = B.spherical_kmeans(x, 4, 17, 100, "cpu")
    assert (a1 == a2).all() and len(set(a1)) == 4 and info["iterations"] <= 100 and sum(info["sizes"]) == 240
    assert all(len(set(a1[i * 60 : (i + 1) * 60])) == 1 for i in range(4))  # each blob is one cluster
    assert np.allclose(np.linalg.norm(c1, axis=1), 1.0, atol=1e-5)


def test_cluster_brands_drops_duplicated_ids_stores_the_hash_and_refuses_a_modified_file(tmp_path):
    rng = np.random.default_rng(1)
    emb = rng.normal(size=(12, 5)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    brands = pl.DataFrame({"brand_id": [1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11], "embedding": [list(v) if i != 5 else None for i, v in enumerate(emb)]},
                          schema={"brand_id": pl.UInt64, "embedding": pl.Array(pl.Float32, 5)})
    src, pq, js = tmp_path / "brands.pq", tmp_path / "clusters.parquet", tmp_path / "clusters.json"
    brands.write_parquet(src)
    m = B.cluster_brands(src, pq, js, "cpu", k=3)
    got = pl.read_parquet(pq)
    assert m["duplicated_ids_excluded"] == [3] and 3 not in got["brand_id"].to_list() and got.height == 12 - 2 - 1 and m["k"] == 3 and set(got["cluster"].to_list()) <= {0, 1, 2}  # 2 duplicated rows, 1 null embedding
    assert B.cluster_brands(src, pq, js, "cpu", k=3) == m  # an existing assignment is never recomputed
    got.with_columns(pl.lit(0, dtype=pl.UInt8).alias("cluster")).write_parquet(pq)
    with pytest.raises(AssertionError, match="sha256 mismatch"):
        B.check_clusters(pq, js)
    with pytest.raises(AssertionError, match="sha256 mismatch"):
        B.cluster_brands(src, pq, js, "cpu", k=3)


def test_block_s_values_and_the_cutoff():
    users = pl.DataFrame({"user_id": [1, 2]})
    assign = pl.DataFrame({"brand_id": [10, 11, 12], "cluster": [0, 1, 1]}, schema={"brand_id": pl.UInt32, "cluster": pl.UInt8})
    rows = [(1, C - 1 * D, 10, -2.0), (1, C - 2 * D, 11, 3.0), (1, C - 3 * D, 12, -1.0), (1, C - 4 * D, 99, 5.0), (1, C - 5 * D, None, 1.0), (1, C - 40 * D, 10, -9.0)]  # the last one is outside the 30-day window

    def ev(r):
        return window_events(pl.DataFrame({"user_id": [x[0] for x in r], "ts": [x[1] for x in r], "brand_id": [x[2] for x in r], "price": [x[3] for x in r]},
                                          schema={"user_id": pl.Int64, "ts": pl.Int64, "brand_id": pl.UInt32, "price": pl.Float32}).lazy(), CTX).collect()

    b = B.sec_block(ev(rows), assign, users, CTX, 2)
    assert b.columns == ["user_id", *B.sec_columns(k=2)]
    u = b.filter(pl.col("user_id") == 1).row(0, named=True)
    assert (u["sec__n_0_30d"], u["sec__n_1_30d"], u["sec__abs_0_30d"], u["sec__abs_1_30d"]) == (1, 2, 2.0, 4.0) and u["sec__emb_share_30d"] == pytest.approx(3 / 5)  # brand 99 and the null brand are not embedded
    e = b.filter(pl.col("user_id") == 2).row(0, named=True)
    assert e["sec__n_0_30d"] == 0 and e["sec__abs_1_30d"] == 0 and (e["sec__emb_share_30d"] is None or np.isnan(e["sec__emb_share_30d"]))
    assert B.sec_block(ev([*rows, (1, C, 10, 1.0), (1, C + D, 11, 1.0)]), assign, users, CTX, 2).equals(b)


# ------------------------------------------------------------------------------------------------ lattice (E4)
def test_shapley_values_sum_to_the_total_and_interactions_have_the_right_sign():
    rng = np.random.default_rng(3)
    v = rng.normal(size=32)
    s = LAT.shapley(v)
    assert s.sum() == pytest.approx(v[31] - v[0], abs=1e-12)  # efficiency
    reps = rng.normal(size=(7, 32))
    assert np.allclose(LAT.shapley(reps).sum(axis=-1), reps[:, 31] - reps[:, 0])
    add = np.array([sum(w[i] for i in range(5) if m >> i & 1) for w in [np.array([1.0, 2.0, 3.0, 4.0, 5.0])] for m in range(32)]) + 7.0  # additive game: Shapley = weights, no interaction
    assert np.allclose(LAT.shapley(add), [1, 2, 3, 4, 5]) and np.allclose(LAT.interaction(add), 0) and np.allclose(LAT.pairwise(add), 0)
    syn = add.copy()
    both = [m for m in range(32) if m & 1 and m & 2]
    syn[both] += 10.0  # units 0 and 1 are synergistic
    red = add.copy()
    red[both] -= 10.0  # redundant
    assert LAT.interaction(syn)[0, 1] > 0 > LAT.interaction(red)[0, 1] and LAT.pairwise(syn)[0, 1] == pytest.approx(10.0) and LAT.pairwise(red)[0, 1] == pytest.approx(-10.0)
    assert LAT.interaction(syn)[0, 1] == LAT.interaction(syn)[1, 0] and LAT.interaction(syn)[2, 3] == pytest.approx(0)
    assert LAT.shapley(syn)[0] == pytest.approx(1 + 5.0) and LAT.shapley(syn)[1] == pytest.approx(2 + 5.0) and LAT.shapley(syn).sum() == pytest.approx(syn[31] - syn[0])


def test_lattice_contrasts_and_the_masks_of_the_fallback():
    v = np.arange(32, dtype=float) ** 1.5
    c = LAT.contrasts(v)
    assert len(c) == 10 and c["top_minus_U1"] == pytest.approx(v[31] - v[30]) and c["base_plus_U3"] == pytest.approx(v[4] - v[0]) and c["top_minus_U5"] == pytest.approx(v[31] - v[15])
    ms = LAT.contrast_masks()
    assert len(ms) == 12 and 0 in ms and 31 in ms and {1, 2, 4, 8, 16, 30, 29, 27, 23, 15} <= set(ms)  # base, top, top without each unit, each single unit


def test_lattice_columns_partition_the_top_arm_by_unit():
    from csr.modules.adoption import x6_arms as A

    cols = ["act__n_7d", "tgt__n_7d", "srcvol__marketplace__n_7d", "src__offers__view__7d", "lng__retail__any", "lng__marketplace__any", "lng__offers__any", "lng__reviews__any", "rev__has_rev", "pay__n_7d", "rcpt__n_7d"]
    assert A.lattice_columns(cols, "retail", 0) == [0, 1, 4]  # base = act, tgt, L(target)
    assert A.lattice_columns(cols, "retail", 31) == list(range(len(cols)))
    assert A.lattice_columns(cols, "retail", 1) == [0, 1, 2, 4, 5] and A.lattice_columns(cols, "retail", 2) == [0, 1, 3, 4, 6] and A.lattice_columns(cols, "retail", 4) == [0, 1, 4, 7, 8]
    assert A.lattice_columns(cols, "retail", 8) == [0, 1, 4, 9] and A.lattice_columns(cols, "retail", 16) == [0, 1, 4, 10]
    q5l = A.lattice_spec(7)  # {U1, U2, U3} has the feature set of Q5L
    assert q5l.core_src == (True, True) and q5l.l_tgt and q5l.l_src == (True, True, True) and q5l.v and not q5l.p and q5l.r is None
    assert A.FSETS["q5l"] == A.FSpec(core_src=(True, True), l_tgt=True, l_src=(True, True, True), v=True) == A.lattice_spec(7)
    assert A.lattice_spec(0) == A.FSETS["q2l"] and A.lattice_spec(31) == A.FSETS["top"]


# ------------------------------------------------------------------------------------------------ trial 0, decision rule, guards
def test_trial0_keys_and_the_x5_layout(tmp_path):
    from csr.modules.adoption.experiments import x6

    x4p, x5p = tmp_path / "xgb.json", tmp_path / "xgb_x5.json"
    x4p.write_text(json.dumps({"studies": {"A1/q2": {"best_params": {"eta": 0.1}}, "A1/q5": {"best_params": {"eta": 0.2}}}}))
    x5p.write_text(json.dumps({"studies": {"A1/q5": {"best_params": {"eta": 0.3}}, "A1/q5p": {"best_params": {"eta": 0.4}}, "A1/q5pn": {"best_params": {"eta": 0.5}}}}))
    assert x6.trial0("A1", "q2", x4p, x5p) == ({"eta": 0.1}, "xgb.json:studies[A1/q2]") and x6.trial0("A1", "q2l", x4p, x5p)[0] == {"eta": 0.1}
    assert x6.trial0("A1", "q5l", x4p, x5p)[0] == {"eta": 0.3} and x6.trial0("A1", "q5", x4p, x5p)[0] == {"eta": 0.3}
    for fs in ("q5pr", "q5prs", "q5ps", "top", "q5p"):
        assert x6.trial0("A1", fs, x4p, x5p)[0] == {"eta": 0.4}
    assert x6.trial0("A1", "top", x4p, x5p, "q5pn")[0] == {"eta": 0.5}


def test_decision_rule_boundaries_and_fallbacks():
    from csr.modules.adoption import x6_diag as XD

    def diag(rr, lo, n_pos=100, n_neg=1000, share_neg=0.05):
        m = {"k_pos": 10, "n_pos": n_pos, "share_pos": 0.3, "k_neg": 5, "n_neg": n_neg, "share_neg": share_neg, "rr": rr, "rr_lo": lo, "rr_hi": 9.0}
        return {"A1": {"metrics": {"c24": m}}}

    assert XD.decide(diag(3.0, 2.0))["primary_block"] == "R_nocat" and XD.decide(diag(3.0, 1.99))["primary_block"] == "R" and XD.decide(diag(2.99, 2.5))["primary_block"] == "R"
    assert XD.decide(diag(5.0, 4.0))["computed"] is True and XD.decide(diag(float("nan"), 2.0))["computed"] is False and XD.decide(diag(5.0, 3.0, share_neg=0.0))["primary_block"] == "R"
    assert XD.decide(None, "boom")["primary_block"] == "R" and "boom" in XD.decide(None, "boom")["reason"] and XD.decide({"B1": {}})["computed"] is False
    md = XD.render_md(None, XD.decide(None, "not computed"))
    assert "**R** is the primary receipts block" in md and "not computed" in md


def git(repo, *a):
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *a], check=True, capture_output=True)


def test_guards_need_the_tag_the_committed_val_report_and_the_committed_diagnostic(tmp_path):
    from csr.modules.adoption import x6_guards as G

    repo, out = tmp_path / "repo", tmp_path / "out"
    (repo / "docs/results").mkdir(parents=True)
    out.mkdir()
    git(repo, "init", "-q")
    (repo / "README").write_text("x")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "init")
    for split in ("val", "test"):
        with pytest.raises(PermissionError, match="registration tag"):
            G.split_guard(split, repo)
    with pytest.raises(PermissionError, match="registration tag"):
        G.diag_guard(repo, out)
    git(repo, "tag", "-a", G.TAG, "-m", "prereg")
    G.split_guard("val", repo)
    with pytest.raises(PermissionError, match="val and test only"):
        G.split_guard("train", repo)
    with pytest.raises(PermissionError, match="committed"):  # no val report at all
        G.split_guard("test", repo)
    rep = repo / G.VAL_REPORT
    rep.write_text("report")
    with pytest.raises(PermissionError, match="committed"):  # written, not committed
        G.split_guard("test", repo)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "val report")
    G.split_guard("test", repo)
    rep.write_text("edited after the commit")
    with pytest.raises(PermissionError, match="unchanged"):
        G.split_guard("test", repo)
    git(repo, "checkout", "--", G.VAL_REPORT)
    # the receipts diagnostic
    with pytest.raises(PermissionError, match="committed and unchanged"):
        G.diag_guard(repo, out)
    d = repo / G.DIAG_REPORT
    d.write_text("diag")
    with pytest.raises(PermissionError, match="committed and unchanged"):
        G.diag_guard(repo, out)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "diag")
    with pytest.raises(PermissionError, match="decision stage has not run"):
        G.diag_guard(repo, out)
    (out / "x6_leak_diag.json").write_text(json.dumps({"decision": {"primary_block": "R_nocat"}}))
    (out / "primary_receipts_block.txt").write_text("R\n")
    with pytest.raises(PermissionError, match="disagrees"):
        G.diag_guard(repo, out)
    (out / "primary_receipts_block.txt").write_text("R_nocat\n")
    assert G.diag_guard(repo, out) == "R_nocat"
    d.write_text("edited")
    with pytest.raises(PermissionError, match="unchanged"):
        G.diag_guard(repo, out)


def test_x5_primary_block_is_checked_against_the_committed_report(tmp_path):
    from csr.modules.adoption import x6_guards as G

    root, x5 = tmp_path / "r", tmp_path / "x5"
    (root / "docs/results").mkdir(parents=True)
    x5.mkdir()
    (x5 / "primary_block.txt").write_text("P\n")
    with pytest.raises(PermissionError, match="not confirmed"):
        G.x5_primary(root, x5)
    (root / "docs/results/x5_leak_diagnostic.md").write_text("## Decision: **P** is the primary block\n")
    assert G.x5_primary(root, x5) == "P"
    (x5 / "primary_block.txt").write_text("P_noretail\n")
    with pytest.raises(PermissionError, match="not confirmed"):
        G.x5_primary(root, x5)


def test_x6_commands_refuse_without_the_tag_and_the_cli_is_not_registered_in_csr_cli(monkeypatch):
    from typer.testing import CliRunner

    from csr.modules.adoption import cli_x6
    from csr.modules.adoption import x6_guards as G

    monkeypatch.setattr(G, "_git", lambda *a, **k: "")  # no tag, nothing committed (whatever the real repository has)
    run = CliRunner()
    for cmd in (["registry-check"], ["coverage-check"], ["index"], ["e0a"], ["features", "--block", "V"], ["features", "--block", "L", "--split", "val"], ["features", "--block", "R"], ["features", "--block", "S"],
                ["leak-diag"], ["decide"], ["kmeans"], ["check-reuse"], ["tune"], ["run"], ["lattice"], ["report"], ["test"], ["test-lattice"], ["test-report"], ["e0b"], ["index", "--scope", "full"]):
        r = run.invoke(cli_x6.app, cmd)
        assert r.exit_code == 4 and "refused" in r.output, (cmd, r.exit_code, r.output)
    import csr.cli as main_cli

    assert not any("x6" in str(getattr(c, "name", "")) or "x6" in str(getattr(c, "typer_instance", "")) for c in main_cli.app.registered_commands + main_cli.app.registered_groups)


# ------------------------------------------------------------------------------------------------ E0
def test_e0_summary_and_reanalysis_on_synthetic_scores():
    from csr.modules.adoption import x6_audit as AU

    rng = np.random.default_rng(4)
    n = 1200
    rows = pl.DataFrame({"user_id": np.arange(n), "origin": np.full(n, 1235, np.int32), "y": (rng.random(n) < 0.1).astype(np.int8), "cohort": np.where(np.arange(n) % 3 == 0, "naive", "aware"),
                         "returning": (rng.random(n) < 0.2).astype(np.int8)})
    naive = (rows["cohort"] == "naive").to_numpy()
    nv = (naive & (rng.random(n) < 0.6)).astype(np.int8)
    rows = rows.with_columns(pl.Series("never", nv), pl.Series("lapsed", (naive & (nv == 0)).astype(np.int8)))
    s = AU.summarize_e0(rows)
    assert s["n_rows"] == n and s["returning_rows"] == int(rows["returning"].sum()) and s["never_rows"] + s["lapsed_rows"] == s["naive_rows"] and s["returning_pos"] + s["true_first_pos"] == s["n_pos"]
    assert s["never_share_naive"] + s["lapsed_share_naive"] == pytest.approx(1.0)
    y = rows["y"].to_numpy()
    z = rng.normal(size=n) + 1.5 * y
    preds = pl.concat([pl.DataFrame({"user_id": np.arange(n), "target": "A1", "origin_day": np.full(n, 1235, np.int32), "label_strict": y, "cohort": rows["cohort"], "model": m, "logit": z + k * rng.normal(size=n)})
                       for m, k in ((AU.Q2_MODEL, 1.5), (AU.Q5_MODEL, 0.2))])
    res = AU.reanalysis(preds, {"A1": rows.select("user_id", "origin", "returning", "never", "lapsed")}, ("A1",), n_boot=30, seed=17, threads=2)
    o = res["outcomes"]["A1"]
    assert o["rows"] == n and o["primary"]["r"] > 0 and o["true_first"]["n"] == int((rows["returning"] == 0).sum()) and np.isfinite(o["naive_split"]["never_minus_lapsed_pp"]["diff"])
    assert o["naive_split"]["never"]["n"] == s["never_rows"] and "lo" in o["k1_interaction"] and "r" in o["true_first"]["k1_naive"]
    txt = AU.render_reanalysis(res, "val", {"run": "x", "manifest_sha256": "a" * 64})
    assert "r true-first" in txt and "never - lapsed" in txt
    with pytest.raises(AssertionError, match="no E0 flags"):
        AU.reanalysis(preds, {"A1": rows.select("user_id", "origin", "returning", "never", "lapsed").head(10)}, ("A1",), n_boot=5, threads=1)


def test_core_run_manifest_hash_is_checked(tmp_path):
    from csr.modules.adoption import x6_audit as AU

    d = tmp_path / "run"
    d.mkdir()
    (d / "manifest.json").write_text('{"a": 1}')
    h = AU.manifest_sha(d)
    assert AU.check_core_run(d, h)["manifest_sha256"] == h
    with pytest.raises(AssertionError, match="differs"):
        AU.check_core_run(d, "0" * 64)
    with pytest.raises(PermissionError, match="no registered manifest"):
        AU.check_core_run(d, None)
    real = json.loads((Path(__file__).resolve().parents[2] / "configs" / "x6" / "core_runs.json").read_text())
    assert real["val"]["run"] == "20261129-140148_a1-ladder-s3_96808d5" and real["test"]["run"] == "20261203-144104_a1-ladder-s3_90717d3" and len(real["val"]["manifest_sha256"]) == 64
    # the file also holds a free-text "note"; the reader must return only the split entries (E0b crashed on it with a TypeError)
    cfg = AU.core_runs_cfg(Path(__file__).resolve().parents[2] / "configs" / "x6" / "core_runs.json")
    assert list(cfg) == ["val", "test"] and all({"run", "manifest_sha256"} <= set(v) for v in cfg.values())


def test_e0a_burn_in_counts_do_not_see_users_first_seen_in_the_test_days(tmp_path):
    """The core `first_event` index spans every Small day; the dev-scope burn-in count cuts it at the end of the scope (no user who first appears at or after day 1264 enters E0a)."""
    from csr.modules.adoption import x6_audit as AU
    from csr.modules.adoption import x6_data as D
    from csr.modules.adoption.store import Store

    store = Store(tmp_path / "interim", tmp_path / "processed")
    store.index_dir.mkdir(parents=True)
    end = 1264
    # users 1, 2 first seen in the dev days (1 also has an earlier history event), user 3 first seen in the test days (and has a history event)
    pl.DataFrame({"user_id": [1, 2, 3], "first_ts": [1100 * D_US, 1200 * D_US, 1270 * D_US]}).write_parquet(D.index_path(store, "first_event"))
    for dom in D.INTERACTION:
        pl.DataFrame({"user_id": [1, 3], "first_ts_hist": [900 * D_US, 950 * D_US], "first_ts_small": [1100 * D_US, None]}, schema={"user_id": pl.Int64, "first_ts_hist": pl.Int64, "first_ts_small": pl.Int64}
                     ).write_parquet(D.index_path(store, f"first_event_{dom}", "dev"))
    lay = D.Layout(store)
    cut = AU.burn_in_counts(lay, "dev", end)
    assert cut["core_first_event_users"] == 2 and cut["users_first_event_earlier_in_history"] == 1
    full = AU.burn_in_counts(lay, "dev", None)
    assert full["core_first_event_users"] == 3 and full["users_first_event_earlier_in_history"] == 2


D_US = DAY_US
