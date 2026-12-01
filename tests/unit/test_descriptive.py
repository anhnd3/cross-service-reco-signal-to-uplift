"""describe() and the naive-cohort comparator (plan 25.2.4)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from csr.core.eval.descriptive import describe
from csr.modules.adoption import report_naive as RN


def test_perfect_and_constant_scores():
    y = np.r_[np.ones(10), np.zeros(90), np.ones(5), np.zeros(95)]
    origin = np.r_[np.zeros(100), np.ones(100)]
    d = describe(y, y.astype(float), origin)
    assert d["ap"] == pytest.approx(1.0) and d["auc"] == pytest.approx(1.0)
    c = describe(y, np.zeros(200), origin)
    assert c["auc"] == pytest.approx(0.5)
    assert c["ap"] == pytest.approx(c["baseline_ap"])  # constant scores rank like chance
    assert c["ap_over_baseline"] == pytest.approx(1.0)


def test_baseline_is_positives_weighted_prevalence():
    y = np.r_[np.ones(10), np.zeros(90), np.ones(5), np.zeros(195)]  # prevalence 0.10 and 0.025
    origin = np.r_[np.zeros(100), np.ones(200)]
    d = describe(y, np.zeros(300), origin)
    assert d["baseline_ap"] == pytest.approx((10 * 0.10 + 5 * 0.025) / 15)
    assert d["pos"] == 15 and d["n"] == 300


def test_origin_without_positives_is_skipped():
    y = np.r_[np.zeros(50), np.r_[np.ones(5), np.zeros(45)]]
    origin = np.r_[np.zeros(50), np.ones(50)]
    d = describe(y, np.arange(100.0), origin)
    assert [r["origin"] for r in d["per_origin"]] == [1]


def _preds(tmp_path, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for oid in ("A1",):
        for day in (1235, 1242):
            u = np.arange(n) + (0 if day == 1235 else 0)
            coh = np.where(rng.random(n) < 0.8, "naive", "aware")
            sig = rng.normal(size=n)
            y = (rng.random(n) < 1 / (1 + np.exp(-(sig * 1.5 - 3)))).astype(np.int8)
            for model, w in (
                ("lightgbm_act_tgt", 0.2),
                ("lightgbm_act_tgt_ntv", 0.2),
                ("lightgbm_act_tgt_srcvol", 0.5),
                ("lightgbm", 1.0),
            ):
                rows.append(
                    pl.DataFrame(
                        {
                            "user_id": u,
                            "target": oid,
                            "origin_day": day,
                            "model": model,
                            "logit": w * sig + rng.normal(size=n),
                            "label_strict": y,
                            "cohort": coh,
                        }
                    )
                )
    run = tmp_path / "run"
    run.mkdir()
    pl.concat(rows).write_parquet(run / "preds.parquet")
    return run


def test_cohort_comparator_filters_the_cohort_and_orders_the_steps(tmp_path):
    run = _preds(tmp_path)
    res = RN.cohort_comparator(run, "naive", n_boot=20, seed=1)
    o = res["outcomes"]["A1"]
    assert 0.75 < o["n"] / 8000 < 0.85  # only the naive rows
    assert set(o["steps"]) == {"q4->q5", "q3->q5", "q2->q5"}
    assert o["steps"]["q4->q5"]["r"] > 0  # Q5 carries the strongest signal in the synthetic scores
    assert o["descriptive"]["q5"]["auc"] > o["descriptive"]["q2"]["auc"]
    allrows = RN.cohort_comparator(run, None, n_boot=0, seed=1)
    assert allrows["outcomes"]["A1"]["n"] == 8000
    assert "Q4 -> Q5" in RN.md_table(res)
