"""E1.5 matched event budget: selection, equal budgets, cutoff guard, features (pure functions)."""

from __future__ import annotations

import polars as pl
import pytest

from csr.modules.adoption.experiments import e1_5_budget as B

PAIRS = [("retail", "view"), ("retail", "order"), ("offers", "view")]
HOUR = 3_600_000_000


def _ev(rows):
    return pl.DataFrame(
        rows,
        schema={"user_id": pl.Int64, "ts": pl.Int64, "domain": pl.String, "subdomain": pl.String, "action": pl.String, "item_id": pl.Int64},
        orient="row",
    )


def _world():
    rows = []
    # user 1: 6 retail events (ts 1..6 h) and 4 offers events (ts 7..10 h)
    rows += [(1, h * HOUR, "retail", "main", "view", 100 + h) for h in range(1, 7)]
    rows += [(1, h * HOUR, "offers", "-", "view", 200 + h) for h in range(7, 11)]
    # user 2: 6 retail, 1 offers -> not eligible for n = 4 (needs >= 2 outside the target)
    rows += [(2, h * HOUR, "retail", "main", "view", 300 + h) for h in range(1, 7)]
    rows += [(2, 8 * HOUR, "offers", "-", "view", 400)]
    # user 3: 3 retail, 5 offers -> not eligible for n = 4 (needs >= 4 in the target)
    rows += [(3, h * HOUR, "retail", "main", "view", 500 + h) for h in range(1, 4)]
    rows += [(3, h * HOUR, "offers", "-", "view", 600 + h) for h in range(4, 9)]
    return _ev(rows)


def test_eligibility_needs_n_target_and_half_n_source():
    elig, _, _ = B.select_arms(_world(), "retail", 4)
    assert elig["user_id"].to_list() == [1]


def test_both_arms_hold_exactly_n_events_per_user_and_the_newest_ones():
    _, t, m = B.select_arms(_world(), "retail", 4)
    assert t.group_by("user_id").len()["len"].to_list() == [4] and m.group_by("user_id").len()["len"].to_list() == [4]
    assert set(t["domain"].to_list()) == {"retail"}
    assert sorted(t["ts"].to_list()) == [3 * HOUR, 4 * HOUR, 5 * HOUR, 6 * HOUR]  # last 4 target events
    assert sorted(m.filter(pl.col("domain") == "retail")["ts"].to_list()) == [5 * HOUR, 6 * HOUR]  # last N/2 target
    assert sorted(m.filter(pl.col("domain") == "offers")["ts"].to_list()) == [9 * HOUR, 10 * HOUR]  # last N/2 source


def test_features_have_the_same_columns_in_both_arms_and_source_columns_are_empty_in_arm_t():
    c = 20 * HOUR
    _, t, m = B.select_arms(_world(), "retail", 4)
    ft, fm = B.budget_features(t, c, "retail", PAIRS), B.budget_features(m, c, "retail", PAIRS)
    assert ft.columns == fm.columns == ["user_id", *B.budget_columns(PAIRS)]
    r_t, r_m = ft.row(0, named=True), fm.row(0, named=True)
    assert r_t["bud_retail_view"] == 4 and r_t["bud_offers_view"] == 0 and r_t["bud_items_src"] == 0
    assert r_t["bud_recency_src_h"] is None or r_t["bud_recency_src_h"] != r_t["bud_recency_src_h"]  # missing
    assert r_m["bud_retail_view"] == 2 and r_m["bud_offers_view"] == 2 and r_m["bud_items_src"] == 2
    assert r_t["bud_recency_h"] == pytest.approx(14.0) and r_m["bud_recency_h"] == pytest.approx(10.0)


def test_events_at_or_after_the_cutoff_are_refused():
    _, t, _ = B.select_arms(_world(), "retail", 4)
    with pytest.raises(AssertionError):
        B.budget_features(t, 6 * HOUR, "retail", PAIRS)  # newest selected event is at 6 h = c: must not be there


def test_selection_does_not_depend_on_row_order():
    ev = _world()
    a = B.select_arms(ev, "retail", 4)[2].sort("user_id", "ts", "item_id")
    b = B.select_arms(ev.sample(fraction=1.0, shuffle=True, seed=3), "retail", 4)[2].sort("user_id", "ts", "item_id")
    assert a.select("user_id", "ts", "item_id").equals(b.select("user_id", "ts", "item_id"))
