"""X1 hybrid on the GPU (deviation of 05/12/2026) end to end on the synthetic pipeline (tier S3 for train and eval): XGBoost-GPU Q6 vs Q6 + SASRec representation,
late fusion with a LightGBM-format reference, split-aware token directories and the guards of the test split."""
import json

import numpy as np
import polars as pl
import pytest
import torch

from csr.core.models import gru as G
from csr.modules.adoption.experiments import track_m, x1, x4
from csr.modules.adoption.pipeline import origins_for, run_features, run_samples

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

P = G.GRUParams(kind="sasrec", layers=1, d_model=16, heads=2, ff=32, batch=256, patience=1, max_epochs=2, amp=True)
XP = {**x4.XGB_PROBE, "max_depth": 4, "eta": 0.2}


@pytest.fixture(scope="module")
def built(synthetic, tmp_path_factory):
    import shutil

    store, cfg, latent, raw = synthetic
    for sub in ("features", "seqmm"):  # other smoke modules of the session rebuild single origins with other slice sizes: start from clean feature and token directories
        shutil.rmtree(store.tier_dir("S3") / sub, ignore_errors=True)
    org = origins_for(cfg, "dev")
    run_samples(store, cfg, "S3", org, "dev")
    run_features(store, cfg, "S3", org, chunk=100)
    return store, cfg, tmp_path_factory.mktemp("x1h")


def test_hybrid_xgb_runs_and_writes_scores(built):
    store, cfg, out = built
    r = x1.run_hybrid_xgb(store, cfg, P, XP, "B1", 17, 3, 0.1, "S3", "S3", out, "hyb", False, None)
    df = pl.read_parquet(out / "preds_hyb_B1_s17.parquet")
    n_val = sum(pl.scan_parquet(x4.store_sample(store, cfg, "S3", "B1", o)).select(pl.len()).collect().item() for o in cfg.cal.val)
    assert df.height == r["n_eval_rows"] == n_val and set(df["origin"].unique()) == set(cfg.cal.val)
    assert {"s_xgb_q6", "s_seq", "s_hyb_cf", "s_hyb_in", "s_fusion"} <= set(df.columns)
    assert all(np.isfinite(df[c].to_numpy()).all() for c in ("s_xgb_q6", "s_seq", "s_hyb_cf", "s_hyb_in", "s_fusion"))
    assert r["fusion_base"] == "xgb_q6" and 0.0 <= r["fusion_weight_seq"] <= 1.0 and r["split"] == "val" and set(r["xgb"]) == {"q6", "cf", "in"}
    assert r["xgb"]["cf"]["n_features"] == r["xgb"]["q6"]["n_features"] + P.head + 1  # representation + SASRec logit
    assert r["ap"]["s_hyb_cf"] > 0 and not any((out / ".parts").iterdir())


def test_fusion_uses_the_lightgbm_reference(built):
    store, cfg, out = built
    base = pl.read_parquet(out / "preds_hyb_B1_s17.parquet")
    rng = np.random.default_rng(0)
    ref = pl.DataFrame({"user_id": base["user_id"], "origin_day": base["origin"].cast(pl.Int32), "target": "B1", "label_strict": base["y"], "cohort": "naive", "model": "lightgbm_trans",
                        "logit": rng.normal(size=base.height)})
    for m in ("lightgbm", "lightgbm_act_tgt"):
        ref = pl.concat([ref, ref.filter(pl.col("model") == "lightgbm_trans").with_columns(pl.lit(m).alias("model"))])
    ref.write_parquet(out / "main.parquet")
    out2 = out / "with_ref"
    r = x1.run_hybrid_xgb(store, cfg, P, XP, "B1", 17, 3, 0.1, "S3", "S3", out2, "hyb", False, out / "main.parquet")
    df = pl.read_parquet(out2 / "preds_hyb_B1_s17.parquet")
    z = lambda a: (a - a.mean()) / (a.std() + 1e-12)
    w = r["fusion_weight_seq"]
    lg = ref.filter(pl.col("model") == "lightgbm_trans").join(df.select("user_id", pl.col("origin").alias("origin_day"), "s_seq"), on=["user_id", "origin_day"])
    assert r["fusion_base"] == "lightgbm_q6_main_run" and np.allclose(df["s_fusion"].to_numpy(), (1 - w) * z(lg["logit"].to_numpy()) + w * z(lg["s_seq"].to_numpy()), atol=1e-6)


def test_reference_with_other_labels_is_refused(tmp_path):
    ref = pl.DataFrame({"user_id": [1, 2], "origin_day": [1235, 1235], "target": "A1", "label_strict": [0, 1], "cohort": "naive", "model": "lightgbm_trans", "logit": [0.1, 0.2]})
    for m in ("lightgbm", "lightgbm_act_tgt"):
        ref = pl.concat([ref, ref.filter(pl.col("model") == "lightgbm_trans").with_columns(pl.lit(m).alias("model"))])
    ref.write_parquet(tmp_path / "m.parquet")
    with pytest.raises(AssertionError, match="labels differ"):
        x1.lgbm_ref_scores(tmp_path / "m.parquet", "A1", np.array([1, 2]), np.array([1235, 1235]), np.array([1, 1]))
    with pytest.raises(AssertionError, match="missing"):
        x1.lgbm_ref_scores(tmp_path / "m.parquet", "A1", np.array([1, 3]), np.array([1235, 1235]), np.array([0, 1]))


def test_xgb_hybrid_params_come_from_the_x4_q5_study(tmp_path):
    f = tmp_path / "xgb.json"
    f.write_text(json.dumps({"studies": {"A1/q2": {"best_params": {"eta": 1}}, "A1/q5": {"best_params": {"eta": 2}}}}))
    assert x1.xgb_hybrid_params(f, "A1") == {"eta": 2}


def test_eval_token_dir_is_split_aware(built, monkeypatch):
    store, cfg, _ = built
    val = x1._mm_dir(store, cfg, "S3", "A1", "eval", 1.0, 17)
    train = x1._mm_dir(store, cfg, "S3", "A1", "train", 0.1, 17)
    monkeypatch.setattr(track_m, "EVAL_SPLIT", "test")
    test = x1._mm_dir(store, cfg, "S3", "A1", "eval", 1.0, 17)
    assert val != test and "eval_test" in test.name and train == x1._mm_dir(store, cfg, "S3", "A1", "train", 0.1, 17)
