"""X4 runners end to end on the synthetic pipeline (tiers S3 for train and eval): tune, final fits, inner-val export, variants, TabICL grid and scoring."""
import json

import numpy as np
import polars as pl
import pytest
import torch

from csr.modules.adoption.experiments import x4
from csr.modules.adoption.pipeline import origins_for, run_features, run_samples

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def built(synthetic, tmp_path_factory):
    store, cfg, latent, raw = synthetic
    org = origins_for(cfg, "dev")
    run_samples(store, cfg, "S3", org, "dev")
    run_features(store, cfg, "S3", org, chunk=100)
    return store, cfg, tmp_path_factory.mktemp("x4")


def _val_rows(store, cfg, oid):
    return sum(pl.scan_parquet(x4.store_sample(store, cfg, "S3", oid, o)).select(pl.len()).collect().item() for o in cfg.cal.val)


@pytest.mark.parametrize("arm", ["xgb", "tabm", "realmlp"])
def test_tune_and_run_arm(built, arm):
    store, cfg, out = built
    pj = out / "params" / f"{arm}.json"
    x4.tune_arm(store, cfg, arm, [("B1", "q2"), ("B1", "q5")], pj, max_trials=2, cap_h=1.0, tier="S3", log=lambda m: None)
    t = json.loads(pj.read_text())
    assert set(t["studies"]) == {"B1/q2", "B1/q5"} and all(s["n_done"] == 2 and s["trials"][0]["n"] == 0 for s in t["studies"].values())
    x4.tune_arm(store, cfg, arm, [("B1", "q2")], pj, 2, 1.0, "S3", lambda m: None)  # restart: finished studies are skipped
    res = x4.run_arm(store, cfg, arm, pj, out, ("B1",), ("q2", "q5"), (17, 23), "S3", "S3", lambda m: None)
    assert len(res) == 4
    p = pl.read_parquet(out / "preds" / f"{arm}_q5_B1_s17.parquet")
    assert p.height == _val_rows(store, cfg, "B1") and np.isfinite(p["logit"].to_numpy()).all() and set(p["origin"].unique()) == set(cfg.cal.val)
    iv = pl.read_parquet(out / "iv" / f"{arm}_q5_B1.parquet")
    assert set(iv["origin"].unique()) == set(cfg.cal.inner_val) and not (out / "iv" / f"{arm}_q5_B1_s23.parquet").exists()
    r = json.loads((out / "runs" / f"{arm}_q5_B1_s17.json").read_text())
    assert r["ap_val"] > 0 and r["device"] and r["concurrent"] is False and r["vram_peak_mib"] is not None
    if arm == "xgb":  # B1 carries a planted cross-domain signal: Q5 beats Q2 on the val scores
        assert json.loads((out / "runs" / "xgb_q5_B1_s17.json").read_text())["ap_val"] > json.loads((out / "runs" / "xgb_q2_B1_s17.json").read_text())["ap_val"]


@pytest.mark.parametrize("variant", ["cohort", "rankmap", "focal", "kmeans"])
def test_variants(built, variant):
    store, cfg, out = built
    pj = out / "params" / "xgb.json"
    if not pj.exists():
        x4.tune_arm(store, cfg, "xgb", [("B1", "q5")], pj, max_trials=2, cap_h=1.0, tier="S3", log=lambda m: None)
    res = x4.run_variant(store, cfg, variant, pj, out, ("B1",), (17,), "S3", "S3", log=lambda m: None)
    assert len(res) == 1 and res[0]["arm"] == f"xgbvar_{variant}" and res[0]["selection_gpu_h"] >= 0
    p = pl.read_parquet(out / "preds" / f"xgbvar_{variant}_q5_B1_s17.parquet")
    assert p.height == _val_rows(store, cfg, "B1") and np.isfinite(p["logit"].to_numpy()).all()


def test_tabicl_grid_and_run_respect_cap(built):
    store, cfg, out = built
    g = out / "params" / "tabicl_grid.json"
    x4.tabicl_grid(store, cfg, g, [("B1", "q5")], grid=[(2000, 4), (2000, 8)], tier="S3", log=lambda m: None)
    gj = json.loads(g.read_text())
    assert gj["studies"]["B1/q5"]["best"]["n_estimators"] in (4, 8) and len(gj["studies"]["B1/q5"]["configs"]) == 2
    # a cap below what the first seed used: seed 17 still runs, the later seed is dropped and recorded
    res = x4.tabicl_run(store, cfg, g, out, ("B1",), ("q5",), (17, 23), "S3", "S3", cap_h=0.0, log=lambda m: None)
    assert [r["seed"] for r in res] == [17]
    cap = json.loads((out / "tabicl_cap.json").read_text())
    assert [d["seed"] for d in cap["dropped"]] == [23] and (out / "iv" / "tabicl_q5_B1.parquet").exists()
    p = pl.read_parquet(out / "preds" / "tabicl_q5_B1_s17.parquet")
    assert p.height == _val_rows(store, cfg, "B1") and np.isfinite(p["logit"].to_numpy()).all()


def test_arm_data_reads_val_origins_only(built):
    store, cfg, _ = built
    d = x4.ArmData(store, cfg, "A1", "q2", "S3", "S3")
    assert set(d.ev_o) == set(cfg.cal.val) and not set(d.ev_o) & (set(cfg.cal.test) | set(cfg.cal.gap))
    assert set(np.unique(d.org)) == set(cfg.cal.train) and len(d.iv) > 0 and len(d.it) > 0 and len(d.keep) < len(d.org)
