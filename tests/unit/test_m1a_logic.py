"""Window boundaries, eligibility, embargo flag and the main calendar of the M1a profile (synthetic)."""
import polars as pl

from csr.modules.adoption import calendar_a1 as cal
from csr.modules.adoption.m1a import DAY_US, TARGETS, origin_stats

D = 1200  # origin day; c = D - 0.5 days; history window [c - 60d, c) = half-day buckets 2279..2398


def _hd(rows):
    return pl.DataFrame(
        rows, schema={"user_id": pl.UInt64, "hd": pl.Int64, "domain": pl.Utf8, "action": pl.Utf8, "subdomain": pl.Utf8,
                      "n": pl.UInt32, "min_ts": pl.Int64, "max_ts": pl.Int64}, orient="row",
    ).lazy()


def _ev(u, hd, domain="offers", action="view"):
    return (u, hd, domain, action, "-", 1, hd * DAY_US // 2, hd * DAY_US // 2)


def test_window_eligibility_embargo_and_positive():
    hd = _hd([
        _ev(1, 2279),                # first bucket of the window: active
        _ev(2, 2278),                # one bucket too early: not active
        _ev(3, 2398),                # last bucket before c: active
        _ev(4, 2399),                # starts exactly at c: outside the window
        _ev(5, 2300),                # active but already adopted before c
        _ev(6, 2300),                # active but first event too recent for burn-in
    ])
    c = D * DAY_US - DAY_US // 2
    first_ev = pl.DataFrame({
        "user_id": pl.Series([1, 2, 3, 4, 5, 6], dtype=pl.UInt64),
        "first_ts": [1100 * DAY_US] * 5 + [c - 60 * DAY_US + 1],  # u6: first event after c - B
    })
    a1 = pl.DataFrame({
        "user_id": pl.Series([1, 3, 5], dtype=pl.UInt64),
        "ts": [D * DAY_US + DAY_US, c + 1, c - 1],  # u1 in [t, t+H); u3 in [c, t); u5 before c
    }).with_columns((pl.col("ts") // DAY_US).alias("day"))
    empty = pl.DataFrame({"user_id": pl.Series([], dtype=pl.UInt64), "ts": pl.Series([], dtype=pl.Int64),
                          "day": pl.Series([], dtype=pl.Int64)})
    outcomes = {"A1": a1, "B1": empty, "B2": empty}
    firsts = {k: v.group_by("user_id").agg(pl.col("ts").min().alias("fo_ts")) for k, v in outcomes.items()}
    rows, pos_users, _ = origin_stats(hd, first_ev, outcomes, firsts, D, "train", {})
    a = next(r for r in rows if r["target"] == "A1")
    assert a["eligible"] == 2 and a["pos"] == 1 and a["embargo_outcome"] == 1
    assert pos_users["A1"].to_list() == [1]
    assert {r["target"] for r in rows} == set(TARGETS)


def test_main_calendar_satisfies_plan_assertions():
    cal.check_main_calendar()
    assert cal.TEST == (1264, 1271, 1278, 1285, 1292) and len(cal.TRAIN) == 10 and len(cal.INNER_TRAIN) == 7
    assert not cal.purge_ok(cal.VAL, (1260,), cal.H_EFF_DAYS)  # an origin inside val's 28-day label horizon
