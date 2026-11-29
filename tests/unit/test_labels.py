"""Eligibility at c, labels, embargo flag, right-censoring, cohorts (plan sections 4.2-4.5)."""
import polars as pl
import pytest

from csr.core.time.windows import DAY_US, Windows
from csr.modules.adoption.labels import OutcomeDef, build_samples

WIN = Windows(W_days=30, B_days=14, H_days=7, embargo_hours=12, confirm_extra_days=7, feature_days=(1, 7, 30))
OD = OutcomeDef("A1", "A", "retail", "order")
D = 200
T, C = D * DAY_US, D * DAY_US - DAY_US // 2
DAYS = DAY_US


def elig_row(u, n_retail=1, atc=0, clk=0):
    return {"user_id": u, "n_retail": n_retail, "n_marketplace": 0, "n_offers": 1, "clk_30_retail": clk, "clk_30_marketplace": 0,
            "like_30_marketplace": 0, "atc_30_retail": atc, "clk_30_offers": 0, "like_30_offers": 0}


def run(rows, first_ev, first_out, data_end=300, day=D):
    elig = pl.DataFrame(rows)
    fe = pl.DataFrame(first_ev, schema={"user_id": pl.Int64, "first_ts": pl.Int64}, orient="row")
    fo = pl.DataFrame(first_out, schema={"user_id": pl.Int64, "first_ts": pl.Int64, "second_ts": pl.Int64}, orient="row")
    return build_samples(elig, fe, fo, OD, day, WIN, data_end, click_threshold=5, split="val")


def test_eligibility_burn_in_and_prior_outcome():
    burn = WIN.burn_in_us(D)  # c - B
    s = run([elig_row(i) for i in range(1, 6)],
            first_ev=[(1, burn - 1), (2, burn), (3, burn - 5 * DAYS), (4, 0), (5, burn - 1)],
            first_out=[(4, C - 1, None), (5, C, None)])  # 4 had an outcome before c; 5 at exactly c (embargo interval)
    ids = set(s["user_id"])
    assert 1 in ids and 3 in ids          # first event strictly before c - B
    assert 2 not in ids                   # first_ts == c - B is not < c - B
    assert 4 not in ids                   # outcome before c: not eligible
    assert 5 in ids                       # outcome at c is not before c


def test_embargo_outcome_stays_with_y0():
    s = run([elig_row(1), elig_row(2), elig_row(3)], first_ev=[(1, 0), (2, 0), (3, 0)],
            first_out=[(1, C + 5, None), (2, T - 1, None), (3, T + 5, None)])
    r = {x["user_id"]: x for x in s.iter_rows(named=True)}
    assert r[1]["embargo_outcome"] == 1 and r[1]["y_strict"] == 0       # in [c, t): E-dep keeps them with y = 0
    assert r[2]["embargo_outcome"] == 1 and r[2]["y_strict"] == 0
    assert r[3]["embargo_outcome"] == 0 and r[3]["y_strict"] == 1


def test_outcome_window_is_half_open():
    h = WIN.H_days * DAYS
    s = run([elig_row(1), elig_row(2), elig_row(3)], first_ev=[(1, 0), (2, 0), (3, 0)],
            first_out=[(1, T, None), (2, T + h - 1, None), (3, T + h, None)])
    assert s.sort("user_id")["y_strict"].to_list() == [1, 1, 0]


def test_confirmed_needs_second_outcome_24h_later_within_h_eff():
    h_eff = WIN.h_eff_days * DAYS
    s = run([elig_row(i) for i in (1, 2, 3, 4)], first_ev=[(i, 0) for i in (1, 2, 3, 4)],
            first_out=[(1, T + 10, T + 10 + DAYS), (2, T + 10, None), (3, T + 10, T + h_eff), (4, T + 10, T + h_eff - 1)])
    assert s.sort("user_id")["y_confirmed"].to_list() == [1, 0, 0, 1]
    assert s.filter(pl.col("y_confirmed") == 1)["y_strict"].min() == 1  # confirmed is a subset of strict


def test_right_censoring_gives_null_not_zero():
    # data ends so that [t, t + H) fits but [t, t + H_eff) does not
    end = D + WIN.H_days  # days
    s = run([elig_row(1)], [(1, 0)], [(1, T + 10, T + 10 + DAYS)], data_end=end)
    assert s["y_strict"].to_list() == [1] and s["y_confirmed"].to_list() == [None]
    s = run([elig_row(1)], [(1, 0)], [], data_end=D + WIN.H_days - 1)
    assert s["y_strict"].to_list() == [None]


def test_locked_window_is_refused_without_full_index():
    with pytest.raises(PermissionError, match="pre-registration"):
        run([elig_row(1)], [(1, 0)], [], data_end=D - 1)  # cutoff c = 199.5 d lies beyond day 199


def test_cohorts():
    s = run([elig_row(1, n_retail=0), elig_row(2, n_retail=3), elig_row(3, atc=1), elig_row(4, clk=5), elig_row(5, clk=4)],
            first_ev=[(i, 0) for i in range(1, 6)], first_out=[])
    assert dict(zip(s["user_id"], s["cohort"], strict=True)) == {1: "naive", 2: "aware", 3: "highintent", 4: "highintent", 5: "aware"}
