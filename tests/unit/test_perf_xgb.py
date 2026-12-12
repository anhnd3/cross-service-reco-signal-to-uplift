"""Fast path == default path of the XGBoost-GPU fit, one test per optimisation (synthetic data, GPU). Not run in the phase that wrote them.

    uv run pytest tests/unit/test_perf_xgb.py -q -s

Expected equivalence: DMatrix cache and column slicing are bit-identical (same booster bytes, same predictions, same curve). ``margin=full`` is bit-identical; ``cache`` / ``chunk`` give the
same checkpoints margins up to float32 summation order (max abs difference printed), hence the same ``best_round`` and curve APs to ~1e-9, and the same booster. ``iv_logit`` is always computed by the
same call as in the default path (bit-identical when ``best_round`` is). ``CSR_PERF_STRICT=1`` makes the ``cache`` / ``chunk`` tests assert exact equality of the margins too.
"""
import os

import numpy as np
import pytest
import torch

from csr.modules.adoption import perf_xgb as PX
from csr.modules.adoption.experiments import x4
from tests.unit.perf_jobs import make_xgb_data

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
STRICT = os.environ.get("CSR_PERF_STRICT") == "1"
P1 = {**x4.XGB_PROBE}
P2 = {**x4.XGB_PROBE, "eta": 0.2, "max_depth": 5, "subsample": 0.6, "colsample_bytree": 0.7, "max_bin": 128, "reg_lambda": 5.0}
KW = dict(check=10, patience=3, max_rounds=150)


class D:
    pass


def data(seed=1):
    d = D()
    d.x, d.y, d.org, d.it, d.iv = make_xgb_data(seed)
    d.keep = np.arange(len(d.y))
    return d


def raw(b) -> bytes:
    return bytes(b.save_raw("ubj"))


def predict(b, x) -> np.ndarray:
    import xgboost as xgb

    return b.predict(xgb.DMatrix(x), output_margin=True)


def fit(d, p, seed=17, **kw):
    return x4.xgb_fit_es(d.x[d.it], d.y[d.it], d.x[d.iv], d.y[d.iv], d.org[d.iv], p, seed, **{**KW, **kw})


def same_fit(a, b, exact_curve=True):
    assert a["best_round"] == b["best_round"] and [n for n, _ in a["curve"]] == [n for n, _ in b["curve"]]
    if exact_curve:
        assert [v for _, v in a["curve"]] == [v for _, v in b["curve"]] and a["best_ap"] == b["best_ap"]
    else:
        assert [v for _, v in a["curve"]] == pytest.approx([v for _, v in b["curve"]], rel=1e-9, abs=1e-12)
    assert raw(a["booster"]) == raw(b["booster"])  # the same trees, byte for byte


@cuda
@pytest.mark.parametrize("p", [P1, P2])
def test_default_path_is_unchanged_and_records_timing(p):
    d = data()
    a, b = fit(d, p, fast=False), fit(d, p, fast=False)
    same_fit(a, b)
    assert set(a["timing"]) >= {"data_s", "train_s", "eval_s", "total_s", "n_checks", "dm_hit"} and a["fast"] is False and a["timing"]["n_checks"] == len(a["curve"])


@cuda
@pytest.mark.parametrize("p", [P1, P2])
def test_margin_full_without_cache_is_bit_identical(p):
    d = data()
    ref, new = fit(d, p, fast=False), fit(d, p, fast=True, margin="full")
    same_fit(ref, new)
    assert np.array_equal(ref["iv_logit"], new["iv_logit"]) and new["fast"] is True


@cuda
@pytest.mark.parametrize("p", [P1, P2])
@pytest.mark.parametrize("mode", ["cache", "chunk"])
def test_incremental_margins_same_decisions(p, mode):
    d = data()
    ref, new = fit(d, p, fast=False), fit(d, p, fast=True, margin=mode)
    same_fit(ref, new, exact_curve=STRICT)
    assert np.array_equal(ref["iv_logit"], new["iv_logit"])  # final scores come from the same call
    assert new["timing"]["margin_mode"] == mode


@cuda
@pytest.mark.parametrize("mode", ["cache", "chunk"])
def test_margin_tracker_matches_full_predict_at_every_checkpoint(mode, capsys):
    import xgboost as xgb

    d = data()
    dtr = xgb.QuantileDMatrix(d.x[d.it], d.y[d.it], max_bin=256)
    dva = xgb.QuantileDMatrix(d.x[d.iv], d.y[d.iv], ref=dtr, max_bin=256)
    bst = xgb.Booster(x4.xgb_params(P1, 17), [dtr, dva] if mode == "cache" else [dtr])
    mt, worst = PX.MarginTracker(bst, dva, mode, 10), 0.0
    ref_b = xgb.Booster(x4.xgb_params(P1, 17), [dtr])
    for n in range(10, 101, 10):
        for i in range(n - 10, n):
            bst.update(dtr, i)
            ref_b.update(dtr, i)
        m = mt.margin(n)
        r = ref_b.predict(dva, output_margin=True, iteration_range=(0, n))
        worst = max(worst, float(np.max(np.abs(m.astype(np.float64) - r))))
        if STRICT:
            assert np.array_equal(m.astype(np.float32), r)
    print(f"[perf] margin mode {mode}: max |margin - full predict| over 10 checkpoints = {worst:.3e}")
    assert worst < 5e-6


@cuda
def test_dmatrix_cache_hit_gives_the_same_fit_and_does_not_rebuild():
    d = data()
    cache, calls = PX.DMCache(), [0]

    def xtr():
        calls[0] += 1
        return d.x[d.it]

    for p, seed in ((P1, 17), (P1, 23), ({**P1, "eta": 0.05, "max_depth": 6}, 17)):  # same max_bin: one build, then hits
        a = x4.xgb_fit_es(xtr, d.y[d.it], lambda: d.x[d.iv], d.y[d.iv], d.org[d.iv], p, seed, fast=True, dm_cache=cache, dm_key="k", margin="full", **KW)
        same_fit(fit(d, p, seed, fast=False), a)
    assert calls[0] == 1 and cache.stats()["hits"] == 2 and cache.stats()["misses"] == 1
    # another max_bin is another entry; the least recently used pair is freed when the bound is reached
    c2 = PX.DMCache(max_entries=1)
    x4.xgb_fit_es(d.x[d.it], d.y[d.it], d.x[d.iv], d.y[d.iv], d.org[d.iv], P1, 17, fast=True, dm_cache=c2, dm_key="k", **KW)
    r = x4.xgb_fit_es(d.x[d.it], d.y[d.it], d.x[d.iv], d.y[d.iv], d.org[d.iv], P2, 17, fast=True, dm_cache=c2, dm_key="k", margin="full", **KW)
    assert len(c2) == 1 and c2.stats()["evictions"] == 1 and r["timing"]["dm_hit"] is False
    same_fit(fit(d, P2, fast=False), r)


@cuda
def test_dmatrix_cache_with_ranking_groups_is_keyed_on_them():
    d = data()
    org_it = np.where(np.arange(len(d.it)) < len(d.it) // 2, 1150, 1157)
    from csr.modules.adoption.experiments.x4 import group_sizes

    g = group_sizes(org_it)
    cache = PX.DMCache()
    kw = dict(objective="rank:map", group=g, **KW)
    a = x4.xgb_fit_es(d.x[d.it], d.y[d.it], d.x[d.iv], d.y[d.iv], d.org[d.iv], P1, 17, fast=True, dm_cache=cache, dm_key="r", margin="full", **kw)
    b = x4.xgb_fit_es(d.x[d.it], d.y[d.it], d.x[d.iv], d.y[d.iv], d.org[d.iv], P1, 17, fast=True, dm_cache=cache, dm_key="r", margin="full", **kw)
    ref = x4.xgb_fit_es(d.x[d.it], d.y[d.it], d.x[d.iv], d.y[d.iv], d.org[d.iv], P1, 17, fast=False, **kw)
    assert b["timing"]["dm_hit"] is True
    same_fit(ref, a)
    same_fit(ref, b)


@cuda
def test_learner_fast_equals_default_and_frees_the_cache_when_the_data_object_changes():
    d, d2 = data(1), data(2)
    lf, ld = x4.XGBLearner(d, fast=True), x4.XGBLearner(d, fast=False)
    for p in (P1, {**P1, "eta": 0.05}):
        f, r = lf.fit_inner(d, p, 17), ld.fit_inner(d, p, 17)
        assert f["best"] == r["best"] and raw(f["booster"]) == raw(r["booster"]) and f["timing"]["total_s"] > 0
    assert lf.dm_cache.stats()["hits"] == 1 and ld.dm_cache is None
    lf.fit_inner(d2, P1, 17)  # another data object (another seed's table): nothing of the old data may be reused
    assert lf.dm_cache.stats()["misses"] == 2 and len(lf.dm_cache) == 1
    g, rr = lf.fit_inner(d2, P1, 17), x4.XGBLearner(d2, fast=False).fit_inner(d2, P1, 17)
    assert raw(g["booster"]) == raw(rr["booster"])
    lf.close()
    assert len(lf.dm_cache) == 0 and ld.dm_cache is None


@cuda
def test_fit_arm_column_subset_fast_equals_default():
    from csr.modules.adoption.experiments import x6

    d = data()
    idx = np.array([0, 2, 3, 7, 9])
    m0, i0 = x6.fit_arm(d, P1, 17, idx, fast=False)
    for mode in ("full", "cache", "chunk"):
        os.environ["CSR_XGB_MARGIN"] = mode
        try:
            m1, i1 = x6.fit_arm(d, P1, 17, idx, fast=True)
        finally:
            os.environ.pop("CSR_XGB_MARGIN")
        assert i0["best_round"] == i1["best_round"] and i0["n_train_rows"] == i1["n_train_rows"] and "timing" in i1 and "timing" not in i0
        assert raw(m0) == raw(m1), mode  # the refit booster (the one that is saved and scored) is byte-identical
    m2, i2 = x6.fit_arm(d, P1, 17, None, fast=True)
    m3, i3 = x6.fit_arm(d, P1, 17, None, fast=False)
    assert raw(m2) == raw(m3)


@cuda
def test_study_with_cache_and_incremental_margins_suggests_the_same_trials():
    from tests.unit.perf_jobs import study_xgb

    a, b = study_xgb(1, False, 6), study_xgb(1, True, 6)
    assert [t[0] for t in a["trials"]] == [t[0] for t in b["trials"]] and [t[2] for t in a["trials"]] == [t[2] for t in b["trials"]] and a["best_params"] == b["best_params"]
    assert [t[1] for t in a["trials"]] == pytest.approx([t[1] for t in b["trials"]], rel=1e-9)
