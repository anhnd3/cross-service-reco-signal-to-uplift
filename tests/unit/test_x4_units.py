"""X4 units on small synthetic data: tuner rules, XGBoost GPU early stopping, focal surrogate, k-means features, futility, ensemble, report."""
import json

import numpy as np
import polars as pl
import pytest
import torch

from csr.modules.adoption import report_x4 as R
from csr.modules.adoption.experiments import x4

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_space_helpers_and_probe_clipping():
    d = x4.dists_from(x4.XGB_SPACE)
    assert set(d) == set(x4.XGB_SPACE)
    c = x4.clip_to(x4.XGB_SPACE, x4.XGB_PROBE)
    assert c["reg_alpha"] == 1e-4 and c["gamma"] == 1e-3 and c["max_bin"] == 256 and c["eta"] == 0.1  # alpha 0 / gamma 0 are recorded at the bound
    assert x4.XGB_PROBE["reg_alpha"] == 0.0  # the probe itself is not clipped


def test_tune_study_trial0_is_probe_and_budget_rules():
    space = {"a": ("float", 0.0, 1.0, False), "k": ("cat", [1, 2])}
    seen = []

    def obj(p):
        seen.append(p)
        return -(p["a"] - 0.3) ** 2, {"best": 1}

    r = x4.tune_study("t", space, {"a": 0.9, "k": 1}, obj, 17, max_trials=6, cap_h=1.0, log=lambda m: None)
    assert seen[0] == {"a": 0.9, "k": 1} and r["n_done"] == 6 and not r["cap_hit"] and r["trials"][0]["n"] == 0
    assert r["best_value"] >= r["trials"][0]["ap"] and r["sampler"] == "TPE(seed=17)"
    r2 = x4.tune_study("t", space, {"a": 0.9, "k": 1}, obj, 17, max_trials=50, cap_h=0.0, log=lambda m: None)
    assert r2["n_done"] == 1 and r2["cap_hit"]  # the probe always runs; the cap stops the rest
    r3 = x4.tune_study("t", space, {"a": 0.9, "k": 1}, obj, 17, max_trials=6, cap_h=1.0, log=lambda m: None)
    assert [t["params"] for t in r3["trials"]] == [t["params"] for t in r["trials"]]  # same seed, same sequence


def test_smoke_flag_hides_every_metric(monkeypatch):
    monkeypatch.setattr(x4, "SMOKE", True)
    r = x4.tune_study("t", {"a": ("float", 0.0, 1.0, False)}, {"a": 0.5}, lambda p: (0.123, {}), 17, max_trials=2, cap_h=1.0, log=lambda m: None)
    assert r["best_value"] is None and all(t["ap"] is None for t in r["trials"])


def test_group_sizes_and_focal_gradient():
    assert list(x4.group_sizes(np.array([1, 1, 2, 2, 2, 3]))) == [2, 3, 1]

    class D:
        def get_label(self):
            return np.array([1.0, 0.0])

    g, h = x4.focal_obj(2.0)(np.array([0.0, 0.0]), D())
    p = 0.5
    assert np.allclose(g, [(1 - p) ** 2 * (p - 1), (1 - p) ** 2 * (p - 0)]) and np.allclose(h, [(1 - p) ** 2 * p * (1 - p)] * 2)
    g1, _ = x4.focal_obj(0.0)(np.array([1.0, -1.0]), D())  # gamma 0 = plain logistic gradient
    assert np.allclose(g1, [1 / (1 + np.exp(-1.0)) - 1, 1 / (1 + np.exp(1.0)) - 0])


def test_tabicl_context_keeps_all_positives_and_cap():
    d = object.__new__(x4.ArmData)
    d.y = np.r_[np.ones(30), np.zeros(1000)].astype(np.int8)
    rows = np.arange(len(d.y))
    c = x4.tabicl_context(d, rows, 200, 17)
    assert len(c) == 200 and d.y[c].sum() == 30 and np.array_equal(c, np.sort(c))
    assert np.array_equal(c, x4.tabicl_context(d, rows, 200, 17)) and not np.array_equal(c, x4.tabicl_context(d, rows, 200, 18))
    assert len(x4.tabicl_context(d, rows, 20, 17)) == 20


def test_median_flag_shape_and_values():
    x = np.array([[1.0, np.nan], [3.0, 4.0], [np.nan, 6.0]], np.float32)
    mf = x4.MedianFlag(x)
    t = mf.transform(x)
    assert t.shape == (3, 4) and t[0, 1] == 5.0 and t[2, 0] == 2.0 and t[:, 2:].tolist() == [[0, 1], [0, 0], [1, 0]]


@cuda
def test_kmeans_features_gpu_deterministic():
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(m, 1, (500, 6)) for m in (0, 6, 12)]).astype(np.float32)
    x[rng.random(x.shape) < 0.1] = np.nan
    a, b = x4.KMeansFeat(x, 3, 17), x4.KMeansFeat(x, 3, 17)
    ta, tb = a.transform(x), b.transform(x)
    assert ta.shape == (1500, 8) and np.array_equal(ta, tb, equal_nan=True) and set(np.unique(ta[:, -2])) <= {0.0, 1.0, 2.0}
    assert len(np.unique(ta[:500, -2])) <= 2  # a tight blob is not split across all clusters


@cuda
def test_xgb_early_stopping_gpu_learns_signal_and_refits():
    rng = np.random.default_rng(1)
    n = 6000
    x = rng.standard_normal((n, 8)).astype(np.float32)
    y = (rng.random(n) < 1 / (1 + np.exp(-(2 * x[:, 0] - 3)))).astype(np.int8)
    org = np.where(np.arange(n) < n // 2, 1213, 1220)
    it, iv = np.arange(0, n * 2 // 3), np.arange(n * 2 // 3, n)
    r = x4.xgb_fit_es(x[it], y[it], x[iv], y[iv], org[iv], x4.XGB_PROBE, 17, check=10, patience=3, max_rounds=100)
    assert r["best_round"] % 10 == 0 and 10 <= r["best_round"] <= 100 and np.isfinite(r["iv_logit"]).all() and r["best_ap"] > y[iv].mean() * 1.5
    b = x4.xgb_refit(x[it], y[it], r["best_round"], x4.XGB_PROBE, 17)
    assert np.isfinite(x4.xgb_margin(b, x[iv])).all()
    assert json.loads(b.save_config())["learner"]["generic_param"]["device"].startswith("cuda")


# ---------------------------------------------------------------- futility, ensemble and report on synthetic score files
def _write_arm(out, arm, fs, oid, seed, y, s, uid, org):
    p = R.pred_path(out, arm, fs, oid, seed)
    p.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"user_id": uid, "origin": org.astype(np.int32), "y": y.astype(np.int8), "logit": s}).write_parquet(p)


@pytest.fixture
def world(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    n = 3000
    uid = np.arange(n)
    org = np.repeat([1235, 1242, 1249], n // 3)
    ref = {}
    scores = {}
    for oid in R.OUTCOMES:
        z = rng.standard_normal(n)
        y = (rng.random(n) < 1 / (1 + np.exp(-(1.5 * z - 3.2)))).astype(int)
        ref[oid] = pl.DataFrame({"user_id": uid, "origin": org.astype(np.int32), "target": oid, "y": y, "cohort": np.where(rng.random(n) < 0.8, "naive", "aware"),
                                 "s_lgbm_q2": z + rng.standard_normal(n), "s_lgbm_q5": z + 0.6 * rng.standard_normal(n)})
        scores[oid] = (y, z)
    monkeypatch.setattr(R, "load_reference", lambda preds, oid: ref[oid])
    return tmp_path / "x4", scores, uid, org, rng


def _fill(out, scores, uid, org, rng, arms, noise):
    for oid, (y, z) in scores.items():
        for arm, nz in zip(arms, noise, strict=True):
            for fs, k in (("q2", 1.0), ("q5", 0.6)):
                for seed in (17, 23):
                    _write_arm(out, arm, fs, oid, seed, y, z + (nz * k + 0.3) * rng.standard_normal(len(z)), uid, org)
                if seed == 23:
                    iv = out / "iv" / f"{arm}_{fs}_{oid}.parquet"
                    iv.parent.mkdir(parents=True, exist_ok=True)
                    pl.DataFrame({"user_id": uid[:1000], "origin": np.where(np.arange(1000) < 500, 1213, 1220).astype(np.int32), "y": y[:1000].astype(np.int8),
                                  "logit": z[:1000] + (nz * k + 0.3) * rng.standard_normal(1000)}).write_parquet(iv)


def test_futility_branches(world):
    out, scores, uid, org, rng = world
    r = R.futility(out)
    assert r["branch"] == "UNDETERMINED"  # no P1 arm yet
    _fill(out, scores, uid, org, rng, ("tabm", "xgb"), (0.05, 0.05))  # as good as the reference Q5: c_L ~ 0 on some outcome
    r = R.futility(out)
    assert r["arms_available"] == ["tabm", "xgb"] and set(r["c_L"]["tabm"]) == set(R.OUTCOMES)
    assert r["branch"] == ("CONTINUE" if any(v >= 0 for a in r["c_L"].values() for v in a.values()) else "STOP")
    for a in ("tabm", "xgb"):  # arms far worse than the reference on every outcome -> STOP, nothing else runs
        for oid, (y, z) in scores.items():
            _write_arm(out, a, "q5", oid, 17, y, rng.standard_normal(len(z)), uid, org)
    r = R.futility(out)
    assert r["branch"] == "STOP" and not (r["run_realmlp"] or r["run_tabicl"] or r["run_variants"] or r["run_x1_rest"]) and all(v < 0 for a in r["c_L"].values() for v in a.values())


def test_futility_early_stop_flags_and_continue(world):
    out, scores, uid, org, rng = world
    for oid, (y, z) in scores.items():
        _write_arm(out, "xgb", "q5", oid, 17, y, z + 0.01 * rng.standard_normal(len(z)), uid, org)  # better than the reference
        _write_arm(out, "tabm", "q5", oid, 17, y, rng.standard_normal(len(z)), uid, org)  # more than 10% below on A1
    r = R.futility(out)
    assert r["branch"] == "CONTINUE" and r["early_stop_10pct"] == {"tabm_below": True, "xgb_below": False}
    assert r["run_realmlp"] is False and r["run_variants"] is True and r["run_tabicl"] and r["run_x1_rest"]


def test_simplex_grid():
    w = list(R.simplex(3))
    assert len(w) == 66 and all(abs(x.sum() - 1) < 1e-12 and (x >= 0).all() for x in w)
    assert len(list(R.simplex(1))) == 1


@cuda
def test_ensemble_and_report_end_to_end(world, tmp_path):
    out, scores, uid, org, rng = world
    _fill(out, scores, uid, org, rng, ("tabm", "xgb", "realmlp"), (0.05, 0.1, 0.2))
    info = R.ensemble(out, seeds=(17, 23), log=lambda m: None)
    w = info["A1/q5"]["weights"]
    assert set(w) == {"tabm", "xgb", "realmlp"} and abs(sum(w.values()) - 1) < 1e-9 and info["A1/q5"]["grid_points"] == 66
    assert R.pred_path(out, "ensemble", "q5", "A1", 17).exists() and R.pred_path(out, "ensemble_rank", "q2", "B2", 23).exists()
    av = R.available(out)
    assert set(av["r"]) == {"tabm", "xgb", "realmlp", "ensemble", "ensemble_rank"}
    res = R.build(out, None, n_boot=40)
    a1 = res["outcomes"]["A1"]
    assert {"tabm", "ensemble"} <= set(a1["r"]) and "p_holm" in a1["c"]["xgb"] and "ensemble_rank" not in a1["c"]["xgb"] and res["holm_family_size"]["r"] == 12
    assert set(a1["r_minus_lgbm"]["tabm"]) == {"diff_pp", "lo_pp", "hi_pp"} and np.isfinite(a1["ap"]["xgb_q5"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "futility.json").write_text(json.dumps(R.futility(out), default=float))
    (out / "gate_boot.json").write_text(json.dumps({"pass": True, "cpu": {"r": 0.07, "r_lo": 0.03, "r_hi": 0.1}, "cpu_width": 0.07, "headline_seed": 17, "point_rel_diff": 1e-15, "tolerance_widths": 0.1,
                                                    "seeds": {"17": {"lo_diff_in_widths": 0.01, "hi_diff_in_widths": -0.02}}, "spread": {"r_lo_range_in_widths": 0.04, "r_hi_range_in_widths": 0.01}}))
    txt = R.render(res, out)
    assert "Reading 1" in txt and "Reading 2" in txt and "deferred" in txt and "Bootstrap validation gate" in txt and "Futility" in txt
