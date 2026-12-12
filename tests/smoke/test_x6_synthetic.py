"""X6 on the synthetic store (CPU, GPU hooks patched): blocks V / L / R / R_nocat / S on files written for the test, leakage by brute force, spec refusal, the XGBoost runner (tune, fit, save, score),
the lattice, the report, the audits and the leakage diagnostic. No real data is read."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from csr.core.features.base import Ctx
from csr.core.hashing import uhash_v1
from csr.core.time.windows import DAY_US
from csr.modules.adoption import payments as P
from csr.modules.adoption import x6_arms as A
from csr.modules.adoption import x6_blocks as B
from csr.modules.adoption import x6_data as D

HIST_LO, SMALL_LO, LAST = 40, 100, 229  # synthetic: history days 40..99 (only for the lookback), Small days 100..229
SPEC = B.LSpec(windows={"retail": (("30_60d", 60, 30), ("60_90d", 90, 60)), "marketplace": (("30_60d", 60, 30), ("60_90d", 90, 60)), "reviews": (("30_60d", 60, 30), ("60_90d", 90, 60)),
                        "offers": (("30_60d", 60, 30),)}, w_days=30)
OUT = "B1"


def day_ts(rng, day, n):
    return (day * DAY_US + rng.integers(0, DAY_US, n)).astype(np.int64)


def write_hist(lay: D.Layout, users: np.ndarray, seed: int = 5) -> None:
    rng = np.random.default_rng(seed)
    acts = {"retail": ["view", "click", "added_to_cart", "order"], "marketplace": ["view", "click", "clickout", "like"], "offers": ["view", "click", "clickout", "like"]}
    for dom, a in acts.items():
        (lay.hist / dom).mkdir(parents=True, exist_ok=True)
        for d in range(HIST_LO, SMALL_LO):
            n = 150
            pl.DataFrame({"timestamp": day_ts(rng, d, n), "user_id": rng.choice(users, n).astype(np.uint64), "action_type": rng.choice(a, n)}).with_columns(
                pl.col("timestamp").cast(pl.Duration("us"))).write_parquet(lay.hist / dom / f"{d:05d}.parquet")
    (lay.hist / "reviews").mkdir(parents=True, exist_ok=True)
    lay.reviews_raw.mkdir(parents=True, exist_ok=True)
    for d in range(HIST_LO, LAST + 1):
        n = 60
        df = pl.DataFrame({"timestamp": day_ts(rng, d, n), "user_id": rng.choice(users, n).astype(np.uint64), "rating": rng.integers(1, 6, n), "brand_id": rng.integers(1, 40, n),
                           "text": ["t" if x else None for x in rng.random(n) < 0.5]}, schema_overrides={"text": pl.Utf8}).with_columns(pl.col("timestamp").cast(pl.Duration("us")))
        df.write_parquet(lay.hist / "reviews" / f"{d:05d}.parquet" if d < SMALL_LO else lay.reviews_raw / f"{d:05d}.pq")


def write_receipts(lay: D.Layout, users: np.ndarray, seed: int = 9) -> None:
    rng = np.random.default_rng(seed)
    lay.rcpt.mkdir(parents=True, exist_ok=True)
    items = [f"fmcg_{i}" for i in range(8)] + [f"nfmcg_{i}" for i in range(8)] + ["fmcg_zz", "nfmcg_zz"]  # the last two are in no catalogue
    for d in range(SMALL_LO, LAST + 1):
        n = 200
        u = rng.choice(users, n).astype(np.int64)
        sent = rng.random(n) < 0.15
        df = pl.DataFrame({"user_id": u, "timestamp": day_ts(rng, d, n), "count": rng.integers(1, 4, n).astype(np.float64), "price": np.where(sent, np.nan, -rng.random(n) * 5),
                           "transaction_hash": np.where(sent, B.SENTINEL, np.array([f"t{x}" for x in rng.integers(0, 10**6, n)])), "approximate_item_id": rng.choice(items, n)})
        df = df.with_columns(pl.col("timestamp").cast(pl.Duration("us")), pl.when(pl.col("price").is_nan()).then(None).otherwise(pl.col("price")).alias("price"), uhash_v1(pl.col("user_id")).alias("uhash"))
        df.write_parquet(lay.rcpt / f"{d:05d}.parquet")


def synth_payments(root: Path, users: np.ndarray, seed: int = 3) -> None:
    """Interim-format payments for the synthetic days (user_id i64, ts, brand_id u32 nullable, price f32, uhash), as in the X5 smoke test."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    for d in range(SMALL_LO, LAST + 1):
        u = rng.choice(users, len(users))
        ts = d * DAY_US + rng.integers(0, DAY_US, len(u))
        b = np.where(rng.random(len(u)) < 0.4, -1, rng.integers(1, 40, len(u)))
        df = pl.DataFrame({"user_id": u, "ts": ts, "brand_id": b, "price": rng.normal(-2, 3, len(u)).clip(-10, 10)}, schema={"user_id": pl.Int64, "ts": pl.Int64, "brand_id": pl.Int64, "price": pl.Float32})
        df = df.with_columns(pl.when(pl.col("brand_id") < 0).then(None).otherwise(pl.col("brand_id")).cast(pl.UInt32), uhash_v1(pl.col("user_id")).alias("uhash"))
        df.sort(["uhash", "user_id", "ts", "brand_id", "price"]).write_parquet(P.day_file(root, d), row_group_size=1000)


def write_small_catalogue(small: Path) -> None:
    for dom, pre in (("retail", "fmcg"), ("marketplace", "nfmcg")):
        (small / dom).mkdir(parents=True, exist_ok=True)
        pl.DataFrame({"item_id": [f"{pre}_{i}" for i in range(8)], "category": ["A", "B", None, "A", "C", "B", "A", "C"]}).write_parquet(small / dom / "items.pq")


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    from csr.modules.adoption.pipeline import origins_for, run_features, run_samples
    from csr.modules.adoption.synthetic import build_synthetic_store

    tmp = tmp_path_factory.mktemp("x6syn")
    store, cfg, latent, raw = build_synthetic_store(tmp, n_users=1200, seed=13)
    org = origins_for(cfg, "dev")
    run_samples(store, cfg, "S3", org, "dev")
    run_features(store, cfg, "S3", org, chunk=100)
    from unittest import mock

    from csr.modules.adoption.index import build_first_outcome

    with mock.patch("csr.modules.adoption.index.prereg_frozen", lambda repo: True):  # the synthetic test origins need the full-scope label index (no real tag involved)
        build_first_outcome(store, {k: (o.domain, o.action) for k, o in cfg.outcomes.items()}, "full", repo=Path("."), end_day=cfg.t_end)
    tst = origins_for(cfg, "full", ("test",))
    run_samples(store, cfg, "S3", tst, "full")
    run_features(store, cfg, "S3", tst, chunk=100)
    users = pl.read_parquet(raw / "users.pq")["user_id"].to_numpy().astype(np.int64)
    lay = D.Layout(store, hist=tmp / "hist", reviews_raw=tmp / "rev", rcpt=tmp / "rcpt", small=tmp / "small", small_lo=SMALL_LO, hist_first={d: HIST_LO for d in ("retail", "marketplace", "offers", "reviews")})
    write_hist(lay, users)
    write_receipts(lay, users)
    write_small_catalogue(lay.small)
    pay = tmp / "pay"
    synth_payments(pay, users)
    topk = P.select_topk(pay, cfg.win, k=5, before_day=cfg.cal.train[0], lo=100)
    ors = [o for o in org if o in cfg.cal.train or o in cfg.cal.val] + tst
    P.run_pay_features(store, cfg, "S3", ors, pay, topk, chunk=100)
    cat, sets = B.build_receipt_configs(lay.small)
    meta = B.cluster_brands(_brands(tmp), tmp / "clusters.parquet", tmp / "clusters.json", "cpu", k=3)
    B.run_rev_features(lay, cfg, "S3", ors)
    B.run_long_features(lay, cfg, "S3", ors, SPEC)
    B.run_rcpt_features(lay, cfg, "S3", ors, False, cat, sets, chunk=20)
    B.run_rcpt_features(lay, cfg, "S3", ors, True, cat, sets, chunk=20)
    B.run_sec_features(store, cfg, "S3", ors, pay, pl.read_parquet(tmp / "clusters.parquet"), meta, chunk=20)
    return {"store": store, "cfg": cfg, "lay": lay, "org": ors, "pay": pay, "cat": cat, "sets": sets, "meta": meta, "tmp": tmp, "users": users}


def _brands(tmp: Path) -> Path:
    rng = np.random.default_rng(2)
    e = rng.normal(size=(39, 6)).astype(np.float32)
    p = tmp / "brands.pq"
    pl.DataFrame({"brand_id": np.arange(1, 40), "embedding": e}, schema={"brand_id": pl.UInt64, "embedding": pl.Array(pl.Float32, 6)}).write_parquet(p)
    return p


def test_blocks_build_resume_have_the_registered_columns_and_obey_the_cutoff(syn):
    store, cfg, lay, org = syn["store"], syn["cfg"], syn["lay"], syn["org"]
    first = org[0]
    assert B.run_rev_features(lay, cfg, "S3", org) == []  # a restart skips finished origins
    ws = B.v_windows(cfg.win)
    assert ws == (7, 30)
    v = B.load_block(store, cfg, "S3", org, "rev_v1", B.v_spec(cfg.win))
    assert v.columns == ["user_id", *B.v_columns(ws), "origin"] and v.height > 0 and v.select(pl.struct("user_id", "origin").n_unique()).item() == v.height
    ln = B.load_block(store, cfg, "S3", org, "long_v1", B.l_spec(cfg.win, SPEC))
    assert ln.columns == ["user_id", *B.l_columns(SPEC), "origin"]
    r = B.load_block(store, cfg, "S3", org, "rcpt_v1", B.r_spec(cfg.win, False, syn["cat"], syn["sets"]))
    rn = B.load_block(store, cfg, "S3", org, "rcpt_v1_nocat", B.r_spec(cfg.win, True, syn["cat"], syn["sets"]))
    assert r.width == 1 + len(B.r_columns((7, 30), 3, False)) + 1 and rn.width == 1 + len(B.r_columns((7, 30), 3, True)) + 1
    j = r.join(rn, on=["user_id", "origin"], suffix="_nc")
    assert (j["rcpt__n_30d_nc"] <= j["rcpt__n_30d"]).all() and (j["rcpt__n_30d_nc"] < j["rcpt__n_30d"]).any()  # R_nocat removes the catalogue-matched rows
    # brute force on one origin and user set: reviews in W and the L window [c-90d, c-60d)
    d = first
    c = Ctx(d, cfg.win).c
    users = v.filter(pl.col("origin") == d)["user_id"]
    rev = pl.concat([pl.read_parquet(lay.hist / "reviews" / f"{x:05d}.parquet") for x in range(HIST_LO, SMALL_LO)] + [pl.read_parquet(lay.reviews_raw / f"{x:05d}.pq") for x in range(SMALL_LO, LAST + 1)])
    rev = rev.select(pl.col("user_id").cast(pl.Int64), pl.col("timestamp").dt.total_microseconds().alias("ts"), "rating")
    n30 = rev.filter((pl.col("ts") >= c - 30 * DAY_US) & (pl.col("ts") < c)).group_by("user_id").len().rename({"len": "n"})
    g = v.filter(pl.col("origin") == d).join(n30, on="user_id", how="left").with_columns(pl.col("n").fill_null(0))
    assert (g["rev__n_30d"].cast(pl.Int64) == g["n"].cast(pl.Int64)).all() and g["n"].sum() > 0
    l60 = rev.filter((pl.col("ts") >= c - 90 * DAY_US) & (pl.col("ts") < c - 60 * DAY_US)).group_by("user_id").len().rename({"len": "n"})
    g = ln.filter(pl.col("origin") == d).join(l60, on="user_id", how="left").with_columns(pl.col("n").fill_null(0))
    assert (g["lng__reviews__n_60_90d"].cast(pl.Int64) == g["n"].cast(pl.Int64)).all() and g["n"].sum() > 0
    assert len(users) > 0
    # a block refuses a spec that differs from the one on disk
    with pytest.raises(AssertionError, match="differs"):
        B.load_block(store, cfg, "S3", org, "long_v1", B.l_spec(cfg.win, B.LSPEC))
    with pytest.raises(AssertionError, match="differs"):
        B.run_long_features(lay, cfg, "S3", org, B.LSpec(windows={**SPEC.windows, "offers": (("30_90d", 90, 30),)}, w_days=30))


def test_long_block_stops_when_the_history_does_not_cover_the_window(syn):
    store, cfg, lay = syn["store"], syn["cfg"], syn["lay"]
    short = D.Layout(store, hist=lay.hist, reviews_raw=lay.reviews_raw, rcpt=lay.rcpt, small=lay.small, small_lo=SMALL_LO, hist_first={d: 70 for d in ("retail", "marketplace", "offers", "reviews")})
    with pytest.raises(D.CoverageError, match="history starts"):
        B.assert_long_coverage(short, Ctx(syn["org"][0], cfg.win), SPEC)
    (lay.rcpt / f"{SMALL_LO + 3:05d}.parquet").rename(lay.rcpt / "hidden.pq")
    try:
        with pytest.raises(D.CoverageError, match="receipts_small is incomplete"):
            B.check_rcpt_days(lay.rcpt, SMALL_LO, SMALL_LO + 5)
    finally:
        (lay.rcpt / "hidden.pq").rename(lay.rcpt / f"{SMALL_LO + 3:05d}.parquet")


def test_sec_block_runs_on_the_payment_files(syn):
    store, cfg, org = syn["store"], syn["cfg"], syn["org"]
    s = B.load_block(store, cfg, "S3", org, "sec_v1", B.s_spec(cfg.win, syn["meta"], 3))
    assert s.columns == ["user_id", *B.sec_columns(k=3), "origin"] and len(B.sec_columns(k=3)) == 7
    tot = sum(s[f"sec__n_{j}_30d"] for j in range(3))
    assert tot.sum() > 0 and (s["sec__emb_share_30d"].drop_nulls().is_between(0, 1)).all()
    with pytest.raises(AssertionError, match="differs"):
        B.load_block(store, cfg, "S3", org, "sec_v1", B.s_spec(cfg.win, {**syn["meta"], "sha256": "0" * 64}, 3))


# ------------------------------------------------------------------------------------------------ runner on the CPU
@pytest.fixture
def env(syn, monkeypatch):
    from csr.core.models import lgbm
    from csr.modules.adoption.experiments import x4, x6

    def params(p, seed, objective="binary:logistic", extra=None):
        return {"objective": objective, "device": "cpu", "tree_method": "hist", "nthread": 2, "seed": seed, "verbosity": 0, **{k: (int(v) if k in ("max_depth", "max_bin") else float(v)) for k, v in p.items()},
                **(extra or {})}

    ap = lambda y, s, o: lgbm.macro_ap(np.asarray(y), np.asarray(s), np.asarray(o))
    monkeypatch.setattr(x4, "require_cuda", lambda: None)
    monkeypatch.setattr(x6, "require_cuda", lambda: None)
    monkeypatch.setattr(x4, "gpu_macro_ap", ap)
    monkeypatch.setattr(x6, "gpu_macro_ap", ap)
    monkeypatch.setattr(x4, "xgb_params", params)
    monkeypatch.setattr(x6, "split_guard", lambda *a, **k: None)
    monkeypatch.setattr(x6, "load_booster", lambda p: __import__("xgboost").Booster(model_file=str(p)))
    return A.Env(syn["store"], syn["cfg"], SPEC, "P", "R", syn["cat"], syn["sets"], syn["meta"])


def small_params(keys):
    base = {"eta": 0.2, "max_depth": 3, "min_child_weight": 1.0, "subsample": 0.9, "colsample_bytree": 0.9, "reg_lambda": 1.0, "reg_alpha": 0.01, "gamma": 0.01, "max_bin": 64}
    return {"studies": {k: {"best_params": base} for k in keys}}


ARMS = ("q2", "q2l", "q5", "q5l", "q5p", "q5pr", "q5prs", "q5ps", "top")


def test_x6_runner_tune_fit_save_score_lattice_and_report(syn, env, tmp_path, monkeypatch):
    from csr.core.eval.boot import Boot
    from csr.core.models import lgbm
    from csr.modules.adoption import report_x6 as RP
    from csr.modules.adoption.experiments import x4, x6

    x4p, x5p = tmp_path / "x4.json", tmp_path / "x5.json"
    x4p.write_text(json.dumps(small_params([f"{OUT}/q2"])))
    x5p.write_text(json.dumps(small_params([f"{OUT}/q5", f"{OUT}/q5p"])))
    out = tmp_path / "x6"
    pj = out / "params" / "xgb_x6.json"
    res = x6.tune_x6(env, [(OUT, a) for a in ARMS], pj, max_trials=2, cap_h=0.5, tier="S3", x4_params=x4p, x5_params=x5p, log=lambda s: None)
    base = small_params(["x"])["studies"]["x"]["best_params"]
    assert set(res["studies"]) == {f"{OUT}/{a}" for a in ARMS} and all(v["n_done"] == 2 for v in res["studies"].values())
    for a in ARMS:
        assert res["studies"][f"{OUT}/{a}"]["trials"][0]["params"] == base
    assert res["studies"][f"{OUT}/q2"]["trial0_source"] == "x4.json:studies[B1/q2]" and res["studies"][f"{OUT}/top"]["trial0_source"] == "x5.json:studies[B1/q5p]"
    nc = {a: res["studies"][f"{OUT}/{a}"]["n_columns"] for a in ARMS}
    assert nc["q2l"] > nc["q2"] and nc["q5l"] > nc["q5"] and nc["q5p"] > nc["q5"] and nc["q5pr"] > nc["q5p"] and nc["q5ps"] > nc["q5p"] and nc["top"] > nc["q5pr"] and nc["top"] > nc["q5l"]
    assert nc["q5pr"] - nc["q5prs"] == len(B.r_columns((7, 30), 3, False)) - len(B.r_columns((7, 30), 3, True))  # R has the matched and category columns, R_nocat does not
    assert x6.tune_x6(env, [(OUT, "q2")], pj, 2, 0.5, "S3", x4p, x5p, log=lambda s: None)["studies"].keys() == res["studies"].keys()  # a restart skips finished studies
    with pytest.raises(RuntimeError, match="total GPU cap"):
        x6.tune_x6(env, [(OUT, "lat05")], pj, 2, 0.5, "S3", x4p, x5p, total_cap_h=0.0, log=lambda s: None)
    r = x6.run_x6(env, pj, out, outcomes=(OUT,), fsets=ARMS, seeds=(17, 23), tier_train="S3", tier_eval="S3", log=lambda s: None)
    assert {(x["fs"], x["seed"]) for x in r} == {(a, s) for a in ARMS for s in (17, 23)}
    dfs = {a: pl.read_parquet(x6.preds_path(out, "val", a, OUT, 17)) for a in ARMS}
    k = dfs["q2"].select("user_id", "origin")
    assert all(d.select("user_id", "origin").equals(k) and d["y"].equals(dfs["q2"]["y"]) for d in dfs.values())
    assert set(dfs["q2"]["origin"].unique()) == set(syn["cfg"].cal.val) and {"has_rev", "has_pay", "has_rcpt"} <= set(dfs["top"].columns) and "has_rcpt" not in dfs["q2l"].columns
    assert dfs["top"]["has_pay"].sum() > 0 and dfs["top"]["has_rcpt"].sum() > 0 and dfs["top"]["has_rev"].sum() > 0
    assert not np.allclose(dfs["q2"]["logit"].to_numpy(), dfs["q2l"]["logit"].to_numpy())
    # the saved booster reproduces the val scores (the test scores saved boosters)
    d = x6.XArmData(env, OUT, "top", "S3", "S3", x4.NEG_W, 17, "val", load_train=False)
    meta, lg = x6.score_models(d, {17: (x6.load_booster(x6.model_path(out, "top", OUT, 17)), None)})
    assert np.allclose(lg[17], dfs["top"]["logit"].to_numpy(), atol=1e-6) and meta["user_id"].equals(dfs["top"]["user_id"])
    assert x6.run_x6(env, pj, out, outcomes=(OUT,), fsets=ARMS, seeds=(17, 23), tier_train="S3", log=lambda s: None) == []
    cols = json.loads((out / "columns" / f"top_{OUT}.json").read_text())
    assert cols["n"] == len(cols["columns"]) == nc["top"] and cols["sha256"] == A.sha_cols(cols["columns"]) and len(set(cols["columns"])) == cols["n"]
    # test stage: gap and train origins refused, scores the saved boosters
    with pytest.raises(AssertionError):
        x6.XArmData(env, OUT, "q2", "S3", "S3", 0.1, 17, "gap", load_train=False)
    t = x6.run_test(env, out, outcomes=(OUT,), fsets=("q2", "top"), seeds=(17, 23), tier_eval="S3", log=lambda s: None)
    assert {x["fs"] for x in t} == {"q2", "top"}
    tp = pl.read_parquet(x6.preds_path(out, "test", "top", OUT, 17))
    assert set(tp["origin"].unique()) == set(syn["cfg"].cal.test) and np.isfinite(tp["logit"].to_numpy()).all()
    assert x6.run_test(env, out, outcomes=(OUT,), fsets=("q2", "top"), seeds=(17, 23), tier_eval="S3", log=lambda s: None) == []
    # lattice: all 32 nodes; the full node equals the top arm, the base equals q2l
    masks = list(range(32))
    lat = x6.run_lattice(env, pj, out, outcomes=(OUT,), masks=masks, tier_train="S3", tier_eval="S3", log=lambda s: None)
    assert len(lat) == 32
    l31, lt = pl.read_parquet(x6.preds_path(out, "val", A.lattice_name(31), OUT, 17)), dfs["top"]
    assert l31["user_id"].equals(lt["user_id"]) and np.corrcoef(l31["logit"].to_numpy(), lt["logit"].to_numpy())[0, 1] > 0.99  # same data, same configuration, same seed
    l0 = pl.read_parquet(x6.preds_path(out, "val", A.lattice_name(0), OUT, 17))
    assert np.corrcoef(l0["logit"].to_numpy(), dfs["q2l"]["logit"].to_numpy())[0, 1] > 0.99
    assert x6.run_lattice(env, pj, out, outcomes=(OUT,), masks=masks, tier_train="S3", tier_eval="S3", log=lambda s: None) == []
    x6.run_lattice_test(env, out, outcomes=(OUT,), masks=masks, tier_eval="S3", log=lambda s: None)
    assert x6.preds_path(out, "test", A.lattice_name(31), OUT, 17).exists()
    # report on the CPU bootstrap
    monkeypatch.setattr(RP, "require_cuda", lambda: None)
    monkeypatch.setattr(RP, "gate_ok", lambda *a, **k: True)
    monkeypatch.setattr(RP, "GBoot", Boot)
    monkeypatch.setattr(RP, "gpu_macro_ap", lambda y, s, o: lgbm.macro_ap(np.asarray(y), np.asarray(s), np.asarray(o)))
    summ = RP.build(out, "val", 20, 17, outcomes=(OUT,), primary_rcpt="R", diag=None, reuse=False)
    o = summ["outcomes"][OUT]
    assert set(o["arms"]) == set(ARMS) - {"top"} and o["r_L"]["p_holm"] is not None and summ["holm_family_size"] == 1 and o["r_R"] is not None and o["r_S"] is not None and o["r_R_sens"] is not None
    assert o["r_L"]["r"] == pytest.approx(o["ap"]["q5l"] / o["ap"]["q2l"] - 1) and o["r_short"]["r"] == pytest.approx(o["ap"]["q5"] / o["ap"]["q2"] - 1)
    assert o["r_R"]["r"] == pytest.approx(o["ap"]["q5pr"] / o["ap"]["q5p"] - 1) and "17" in o["seed_ap"] and "23" in o["seed_ap"] and o["gain_q5l"] is not None
    lt = o["lattice"]
    assert lt["boot_mode"] == "full" and len(lt["v"]) == 32 and abs(lt["efficiency_gap"]) < 1e-12 and sum(lt["shapley"]) == pytest.approx(lt["v"][31] - lt["v"][0])
    assert lt["v"][31] > 0 and np.asarray(lt["shapley_ci"]).shape == (2, 5) and len(lt["contrasts_ci"]) == 10
    fb = RP.lattice_block(out, "val", OUT, 20, 17, force_fallback=True)
    assert fb["boot_mode"] == "fallback" and "shapley_ci" not in fb and len(fb["contrasts_ci"]) == 10 and fb["shapley"] == lt["shapley"]
    txt = RP.render(summ, out, None, None, {"gpu_hours": 0.1, "stages": {}})
    assert "B1" in txt and "Shapley" in txt and "Holm" in txt
    tsum = RP.build(out, "test", 20, 17, outcomes=(OUT,), primary_rcpt="R", diag=None, reuse=False)
    assert tsum["outcomes"][OUT]["n"] != summ["outcomes"][OUT]["n"] and tsum["outcomes"][OUT]["lattice"]["boot_mode"] == "full"
    assert "B1" in RP.render(tsum, out, summ, None, None)


# ------------------------------------------------------------------------------------------------ E0, diagnostic, decide, X5 reuse
def test_e0_indexes_flags_burn_in_and_reanalysis_inputs(syn, tmp_path):
    from csr.modules.adoption import x6_audit as AU
    from csr.modules.adoption.pipeline import sample_path

    store, cfg, lay = syn["store"], syn["cfg"], syn["lay"]
    for dom in D.INTERACTION:
        df = D.build_first_event_domain(lay, dom, cfg.dev_end, "dev")
        assert df.columns == ["user_id", "uhash", "first_ts_hist", "first_ts_small", "first_ts"] and (df["first_ts"] < cfg.dev_end * DAY_US).all()
        assert df.select((pl.col("first_ts") == pl.min_horizontal("first_ts_hist", "first_ts_small")).all()).item() and df["first_ts_hist"].is_not_null().sum() > 0 and df["first_ts_small"].is_not_null().sum() > 0
        assert df["first_ts_hist"].drop_nulls().max() < SMALL_LO * DAY_US and df["first_ts_small"].drop_nulls().min() >= SMALL_LO * DAY_US
    fo = D.build_first_outcome_hist(lay)
    assert fo.height > 0 and set(fo["outcome_id"].unique()) <= set(cfg.outcomes) and fo["first_ts"].max() < SMALL_LO * DAY_US
    tr, va = list(cfg.cal.train), list(cfg.cal.val)
    res = AU.run_e0(lay, cfg, {"train": ("S3", tr), "val": ("S3", va)}, "dev", tmp_path / "flags")
    for oid in cfg.outcomes:
        t = res["outcomes"][oid]["train"]
        n = sum(pl.read_parquet(sample_path(store, "S3", cfg, oid, d), columns=["user_id"]).height for d in tr)
        assert t["n_rows"] == n and t["never_rows"] + t["lapsed_rows"] <= t["naive_rows"] and t["returning_rows"] > 0 and t["naive_inconsistent_rows"] == 0
        fl = pl.read_parquet(tmp_path / "flags" / f"train_{oid}.parquet")
        assert fl.height == n and set(fl.columns) == {"user_id", "origin", "returning", "never", "lapsed"} and fl.select(pl.struct("user_id", "origin").n_unique()).item() == n
    bi = res["burn_in"]
    assert bi["core_first_event_users"] > 0 and bi["users_first_event_earlier_in_history"] > 0 and set(bi["per_domain"]) == set(D.INTERACTION)
    md = AU.render_e0(res, "title", "note")
    assert "title" in md and "burn-in" in md.lower()
    # brute force 'never' for one outcome/origin: no event in the domain before c in history + Small
    oid = "B1"
    dom = cfg.outcomes[oid].domain
    d0 = tr[0]
    c = cfg.win.cutoff_us(d0)
    fe = pl.read_parquet(D.index_path(store, f"first_event_{dom}", "dev")).select("user_id", "first_ts")
    s = pl.read_parquet(sample_path(store, "S3", cfg, oid, d0), columns=["user_id", "cohort"])
    j = s.join(fe, on="user_id", how="left")
    exp = ((j["cohort"] == "naive") & (j["first_ts"].is_null() | (j["first_ts"] >= c))).sum()
    got = pl.read_parquet(tmp_path / "flags" / f"train_{oid}.parquet").filter(pl.col("origin") == d0)["never"].sum()
    assert exp == got


def test_receipts_and_reviews_leak_diagnostic_decide_command_and_render(syn, tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from csr.modules.adoption import cli_x6
    from csr.modules.adoption import leak_diag as LD
    from csr.modules.adoption import x6_diag as XD

    cfg, lay = syn["cfg"], syn["lay"]
    cat = B.load_receipt_catalog(lay.small, syn["cat"], syn["sets"])
    res = XD.run_diagnostic(lay, cfg, cat, list(range(1, 9)), 30, 17, "S3", 100, log=lambda s: None)
    assert res["scope"]["origins"] == list(cfg.cal.train) and {"A1", "B1", "A1_reviews"} <= set(res)
    for key in ("A1", "B1", "A1_reviews"):
        r = res[key]
        assert r["n_pos"] > 0 and r["n_neg"] > 0 and set(r["metrics"]) == set(LD.METRICS) and r["events"] > 0
        m = r["metrics"]
        assert m["c24"]["k_pos"] <= m["c48"]["k_pos"] and m["o24f"]["k_pos"] <= m["o24"]["k_pos"]
    assert res["A1"]["events"] != res["B1"]["events"]
    hi = res["scope"]["days"][1]
    ev = XD.read_receipt_events(lay.rcpt, res["scope"]["days"][0], hi, cat.filter(pl.col("m_retail"))["item_id"], 100)
    assert ev.height == res["A1"]["events"] and int(ev["ts"].max()) < (hi + 1) * DAY_US
    with pytest.raises(FileNotFoundError, match="day files missing"):
        XD.read_receipt_events(lay.rcpt, 90, hi, cat["item_id"], 100)
    json.dumps(res, default=float)
    dec = XD.decide(res)
    assert dec["computed"] and dec["primary_block"] in ("R", "R_nocat")
    md = XD.render_md(res, dec)
    assert "A1" in md and "reviews at the 8 retail-catalogue brands" in md and f"**{dec['primary_block']}** is the primary receipts block" in md
    # the decide command: fallback (no diagnostic), then a pass, then idempotency of the Deviations entry
    prereg = tmp_path / "prereg.md"
    prereg.write_text("# x6\n\n## Deviations\n(append dated entries only)\n")
    a = tmp_path / "a"
    monkeypatch.setattr(cli_x6, "DIAG_JSON", a / "x6_leak_diag.json")
    monkeypatch.setattr(cli_x6, "PRIMARY_TXT", a / "primary_receipts_block.txt")
    monkeypatch.setattr(cli_x6, "DIAG_MD", tmp_path / "docs" / "x6_leak_diagnostic.md")
    monkeypatch.setattr(cli_x6, "PREREG", prereg)
    monkeypatch.setattr(cli_x6, "X6_DIR", a)
    monkeypatch.setattr(cli_x6, "reg", lambda: None)
    run = CliRunner()
    why = tmp_path / "why.txt"
    why.write_text("exit 1, see x6_s4_leak_diag.log: FileNotFoundError: receipt day files missing")
    r = run.invoke(cli_x6.app, ["decide", "--reason-file", str(why)])
    assert r.exit_code == 0, r.output
    assert (a / "primary_receipts_block.txt").read_text().strip() == "R" and "receipt day files missing" in (tmp_path / "docs" / "x6_leak_diagnostic.md").read_text()
    assert prereg.read_text().count("diagnostic not computed (fallback of section 7.1)") == 1
    run.invoke(cli_x6.app, ["decide", "--reason-file", str(why)])
    assert prereg.read_text().count("diagnostic not computed (fallback of section 7.1)") == 1
    m = {"k_pos": 60, "n_pos": 100, "share_pos": 0.6, "k_neg": 100, "n_neg": 1000, "share_neg": 0.1, "rr": 6.0, "rr_lo": 4.0, "rr_hi": 8.0, "n_boot": 10, "n_nonfinite_boot": 0}
    q = {"n": 0}
    one = {"n_rows": 1100, "n_users": 900, "n_pos": 100, "n_neg": 1000, "events": 5, "brand_set": "retail", "metrics": {k: m for k in LD.METRICS}, "gap_h": {"pos": q, "neg": q}}
    (a / "x6_leak_diag.json").write_text(json.dumps({"scope": {"origins": [1150, 1157], "days": [1089, 1233], "n_boot": 10, "seed": 17}, "A1": one, "B1": one, "A1_reviews": one}))
    r = run.invoke(cli_x6.app, ["decide"])
    assert r.exit_code == 0 and (a / "primary_receipts_block.txt").read_text().strip() == "R_nocat"
    assert json.loads((a / "x6_leak_diag.json").read_text())["decision"]["primary_block"] == "R_nocat" and "**R_nocat** is the primary receipts block" in (tmp_path / "docs" / "x6_leak_diagnostic.md").read_text()


def test_x5_reuse_check_compares_rows_columns_and_booster_features_with_a_real_x5_run(syn, env, tmp_path, monkeypatch):
    from csr.core.models import lgbm
    from csr.modules.adoption.experiments import x5, x6

    def params(p, seed, objective="binary:logistic", extra=None):
        return {"objective": objective, "device": "cpu", "tree_method": "hist", "nthread": 2, "seed": seed, "verbosity": 0, **{k: (int(v) if k in ("max_depth", "max_bin") else float(v)) for k, v in p.items()},
                **(extra or {})}

    ap = lambda y, s, o: lgbm.macro_ap(np.asarray(y), np.asarray(s), np.asarray(o))
    monkeypatch.setattr(x5, "require_cuda", lambda: None)
    monkeypatch.setattr(x5, "gpu_macro_ap", ap)
    monkeypatch.setattr(x5, "split_guard", lambda *a, **k: None)
    monkeypatch.setattr(x5, "load_booster", lambda p: __import__("xgboost").Booster(model_file=str(p)))
    cfg, store = syn["cfg"], syn["store"]
    retail = list(range(1, 9))
    topk_nr = P.select_topk(syn["pay"], cfg.win, k=5, before_day=cfg.cal.train[0], lo=100, exclude=retail)  # X5 also builds the retail-excluded variant (its flag has_pay_nr)
    P.run_pay_features(store, cfg, "S3", syn["org"], syn["pay"], topk_nr, chunk=100, variant="P_noretail", exclude=retail, exclude_sha="x")
    x4p, x5p, out5 = tmp_path / "x4.json", tmp_path / "x5.json", tmp_path / "x5"
    x4p.write_text(json.dumps(small_params([f"{o}/{f}" for o in cfg.outcomes for f in ("q2", "q5")])))
    x5.tune_x5(store, cfg, [(o, f) for o in cfg.outcomes for f in ("q5", "q5p")], x5p, max_trials=2, cap_h=0.5, tier="S3", x4_params=x4p, log=lambda s: None)
    x5.run_x5(store, cfg, x5p, out5, outcomes=tuple(cfg.outcomes), fsets=("q5", "q5p"), seeds=(17,), tier_train="S3", tier_eval="S3", x4_params=x4p, log=lambda s: None)
    chk = x6.reuse_check(env, out5, x4p, x5p, tmp_path / "reuse.json", "S3", "P", registered=False, log=lambda s: None)
    for oid, o in chk["outcomes"].items():
        for fs in ("q5", "q5p"):
            c = o[fs]
            assert c["ok"] and c["n_train_rows"]["x6"] == c["n_train_rows"]["x5"] and c["n_columns"]["x6"] == c["n_columns"]["x5"] == c["booster_features"], (oid, fs, c)
            assert len(c["train_keys_sha256"]) == 64 and len(c["columns_sha256"]) == 64
    assert chk["tuning_constants"]["ok"] is False and chk["pass"] is False  # the synthetic study uses 2 trials, not the registered 50
    assert json.loads((tmp_path / "reuse.json").read_text())["pass"] is False
    assert chk["primary_block_P"]["ok"] and chk["xgboost_version"]["registered"] == x6.XGB_VERSION
