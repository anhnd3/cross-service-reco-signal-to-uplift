"""X6 runner: parallel workers + fast path vs the sequential default path on the synthetic store (GPU, real XGBoost-CUDA; worker processes). Not run in the phase that wrote it.

    uv run pytest tests/smoke/test_x6_parallel.py -q -s

Compares: the tuning file (same keys in the same order, same TPE parameters, same best rounds, AP to 1e-9), the final-fit run records (same fields except timings and monitor values), the saved boosters
(byte-identical), the val predictions (bit-identical logits), the lattice nodes.
"""
import json

import numpy as np
import polars as pl
import pytest
import torch

from csr.modules.adoption import perf_xgb as PX
from csr.modules.adoption import x6_arms as A
from tests.smoke.test_x6_synthetic import OUT, SPEC, small_params, syn  # noqa: F401 (fixture)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
VOLATILE = {"fit_s", "refit_s", "score_s", "gpu_hours", "gpu_hours_total", "vram_peak_mib", "gpu_util_mean_pct", "wall_s", "monitor", "timing", "concurrent"}
APS = ("ap_val", "inner_val_ap")
STUDIES = [(OUT, a) for a in ("q2", "q2l", "q5l", "top")]


@pytest.fixture
def genv(syn, monkeypatch):
    from csr.modules.adoption.experiments import x6

    monkeypatch.setattr(x6, "split_guard", lambda *a, **k: None)
    return A.Env(syn["store"], syn["cfg"], SPEC, "P", "R", syn["cat"], syn["sets"], syn["meta"])


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k not in VOLATILE}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


def ap_close(a, b):
    assert a.keys() == b.keys() and list(a["studies"]) == list(b["studies"])  # same keys, same order
    for k in a["studies"]:
        sa, sb = a["studies"][k], b["studies"][k]
        assert [t["params"] for t in sa["trials"]] == [t["params"] for t in sb["trials"]] and [t["best"] for t in sa["trials"]] == [t["best"] for t in sb["trials"]]
        assert [t["ap"] for t in sa["trials"]] == pytest.approx([t["ap"] for t in sb["trials"]], rel=1e-9) and sa["best_params"] == sb["best_params"] and sa["best_trial"] == sb["best_trial"]


@cuda
def test_tune_fit_lattice_parallel_fast_equals_sequential_default(syn, genv, tmp_path):
    from csr.modules.adoption.experiments import x6

    x4p, x5p = tmp_path / "x4.json", tmp_path / "x5.json"
    x4p.write_text(json.dumps(small_params([f"{OUT}/q2"])))
    x5p.write_text(json.dumps(small_params([f"{OUT}/q5", f"{OUT}/q5p"])))
    kw = dict(max_trials=4, cap_h=0.5, tier="S3", x4_params=x4p, x5_params=x5p, log=lambda s: None)
    a, b = tmp_path / "seq", tmp_path / "par"
    ra = x6.tune_x6(genv, STUDIES, a / "params" / "xgb_x6.json", fast=False, workers=1, **kw)
    rb = x6.tune_x6(genv, STUDIES, b / "params" / "xgb_x6.json", fast=True, workers=2, **kw)
    ap_close(ra, rb)
    assert all("timing" in t for s in rb["studies"].values() for t in s["trials"]) and not any("timing" in t for s in ra["studies"].values() for t in s["trials"])
    t = PX.summarize_studies(rb["studies"])
    print("[perf] tuning timing (fast, 2 workers):", t)
    assert t["n_dm_hits"] > 0  # the DMatrices of the later trials of a study come from the cache (a new max_bin value is a miss)
    # a restart skips finished studies and keeps the layout
    assert list(x6.tune_x6(genv, STUDIES, b / "params" / "xgb_x6.json", fast=True, workers=2, **kw)["studies"]) == list(rb["studies"])

    # final fits: 2 seeds, 3 cells
    arms = ("q2", "q2l", "q5l")
    r_seq = x6.run_x6(genv, a / "params" / "xgb_x6.json", a, outcomes=(OUT,), fsets=arms, seeds=(17, 23), tier_train="S3", tier_eval="S3", log=lambda s: None, fast=False, workers=1)
    r_par = x6.run_x6(genv, b / "params" / "xgb_x6.json", b, outcomes=(OUT,), fsets=arms, seeds=(17, 23), tier_train="S3", tier_eval="S3", log=lambda s: None, fast=True, workers=2)
    assert [(r["fs"], r["seed"]) for r in r_seq] == [(r["fs"], r["seed"]) for r in r_par]  # the sequential order
    for x, y in zip(r_seq, r_par, strict=True):
        assert strip({k: v for k, v in x.items() if k not in APS}) == strip({k: v for k, v in y.items() if k not in APS})
        assert [x[k] for k in APS] == pytest.approx([y[k] for k in APS], rel=1e-9)
    assert all(r["concurrent"] for r in r_par) and not any(r["concurrent"] for r in r_seq)
    for fs in arms:
        for s in (17, 23):
            assert x6.model_path(a, fs, OUT, s).read_bytes() == x6.model_path(b, fs, OUT, s).read_bytes(), f"booster {fs} s{s}"
            pa, pb = pl.read_parquet(x6.preds_path(a, "val", fs, OUT, s)), pl.read_parquet(x6.preds_path(b, "val", fs, OUT, s))
            assert pa.drop("logit").equals(pb.drop("logit")) and np.array_equal(pa["logit"].to_numpy(), pb["logit"].to_numpy())
    assert (a / "columns" / f"q5l_{OUT}.json").read_text() == (b / "columns" / f"q5l_{OUT}.json").read_text()

    # lattice
    masks = [0, 5, 31]
    l_seq = x6.run_lattice(genv, a / "params" / "xgb_x6.json", a, outcomes=(OUT,), masks=masks, tier_train="S3", tier_eval="S3", log=lambda s: None, fast=False, workers=1)
    l_par = x6.run_lattice(genv, b / "params" / "xgb_x6.json", b, outcomes=(OUT,), masks=masks, tier_train="S3", tier_eval="S3", log=lambda s: None, fast=True, workers=2)
    assert [r["mask"] for r in l_seq] == [r["mask"] for r in l_par] == masks
    for m in masks:
        n = A.lattice_name(m)
        assert x6.model_path(a, n, OUT, 17).read_bytes() == x6.model_path(b, n, OUT, 17).read_bytes()
        assert np.array_equal(pl.read_parquet(x6.preds_path(a, "val", n, OUT, 17))["logit"].to_numpy(), pl.read_parquet(x6.preds_path(b, "val", n, OUT, 17))["logit"].to_numpy())
