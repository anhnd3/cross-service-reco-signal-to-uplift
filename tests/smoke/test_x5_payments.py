"""X5: payments ingestion, block P, the XGBoost runner (on the CPU with the GPU hooks patched) and the split guard, all on synthetic data."""
import json
import subprocess
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from csr.core.features.base import Ctx, window_events
from csr.core.hashing import uhash_v1, uhash_v1_py
from csr.core.time.windows import DAY_US, HOUR_US, Windows
from csr.modules.adoption import payments as P

WIN = Windows()  # W = 60, g = 12 h
CTX = Ctx(1150, WIN)


def raw_day(path: Path, day: int, rows: list[tuple]) -> Path:
    """rows: (user_id, offset_us_in_day, brand_id | None, price)."""
    df = pl.DataFrame({"timestamp": [day * DAY_US + r[1] for r in rows], "user_id": [r[0] for r in rows], "brand_id": [r[2] for r in rows], "price": [r[3] for r in rows],
                       "transaction_hash": [f"h{i}" for i in range(len(rows))]}, schema={"timestamp": pl.Int64, "user_id": pl.UInt64, "brand_id": pl.UInt64, "price": pl.Float64, "transaction_hash": pl.Utf8})
    df = df.with_columns(pl.col("timestamp").cast(pl.Duration("us")))
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)
    return path


# ------------------------------------------------------------------------------------------------ ingestion
def test_ingest_day_filters_is_idempotent_and_deletes_the_raw_file(tmp_path):
    users = pl.DataFrame({"user_id": [1, 2, 3]}, schema={"user_id": pl.UInt64})
    out, calls = tmp_path / "pay", []

    def fetch(day):
        calls.append(day)
        return raw_day(tmp_path / "raw" / f"{day:05d}.pq", day, [(1, 5, 7, -2.5), (9, 6, 7, -1.0), (2, 9, None, 3.0), (1, 2, 8, -0.5), (777, 3, 1, 1.0)])

    e = P.ingest_day(1100, users, out, fetch)
    df = pl.read_parquet(out / "01100.parquet")
    assert df.columns == ["user_id", "ts", "brand_id", "price", "uhash"] and df.height == 3 and set(df["user_id"]) == {1, 2}
    assert df["user_id"].dtype == pl.Int64 and df["price"].dtype == pl.Float32 and df["brand_id"].null_count() == 1 and (df["ts"] // DAY_US == 1100).all()
    assert e["raw_rows"] == 5 and e["rows"] == 3 and e["users"] == 2 and not (tmp_path / "raw" / "01100.pq").exists()
    assert df["user_id"].to_list() == sorted(df["user_id"].to_list(), key=lambda u: (uhash_v1_py(u), u))  # sorted by (uhash, user_id, ts, ...)
    assert P.load_manifest(out)[1100]["sha256"] == e["sha256"]
    e2 = P.ingest_day(1100, users, out, fetch)
    assert e2.get("skipped") and calls == [1100]
    (out / "01100.parquet").write_bytes(b"corrupt")  # an intact-size check fails: the day is redone
    e3 = P.ingest_day(1100, users, out, fetch)
    assert not e3.get("skipped") and calls == [1100, 1100] and pl.read_parquet(out / "01100.parquet").height == 3 and len(P.load_manifest(out)) == 1


def test_ingest_rejects_timestamps_outside_the_day(tmp_path):
    users = pl.DataFrame({"user_id": [1]}, schema={"user_id": pl.UInt64})
    with pytest.raises(ValueError, match="outside their own day"):
        P.ingest_day(1100, users, tmp_path / "pay", lambda d: raw_day(tmp_path / "r.pq", 1101, [(1, 5, 7, -2.5)]))


def test_ingest_range_resumes_checks_disk_and_reports_coverage(tmp_path):
    uq = tmp_path / "users.pq"
    pl.DataFrame({"user_id": [1, 2]}, schema={"user_id": pl.UInt64}).write_parquet(uq)
    out, calls = tmp_path / "pay", []

    def fetch(day):
        calls.append(day)
        return raw_day(tmp_path / "raw" / f"{day:05d}.pq", day, [(1, 5, 7, -2.5), (2, 9, None, 3.0)])

    with pytest.raises(RuntimeError, match="free disk"):
        P.ingest_range(uq, out, tmp_path / "tmp", 1100, 1102, fetch, min_free_gb=10**9, pause_s=0, log=lambda s: None)
    assert calls == []
    r = P.ingest_range(uq, out, tmp_path / "tmp", 1100, 1102, fetch, min_free_gb=0.001, pause_s=0, log=lambda s: None)
    assert r["done"] == 3 and calls == [1100, 1101, 1102]
    r = P.ingest_range(uq, out, tmp_path / "tmp", 1100, 1102, fetch, min_free_gb=0.001, pause_s=0, log=lambda s: None)
    assert r["done"] == 0 and r["skipped"] == 3 and calls == [1100, 1101, 1102]
    assert P.check_coverage(out, 1100, 1102)["days"] == 3
    (out / "01101.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="incomplete"):
        P.check_coverage(out, 1100, 1102)


def test_the_registered_day_range_covers_first_and_last_window():
    assert P.PAY_DAY_LO == int((WIN.cutoff_us(1150) - 60 * DAY_US) // DAY_US) == 1089  # c - W of the first train origin
    assert P.PAY_DAY_HI == int((WIN.cutoff_us(1292) - 1) // DAY_US) == 1291  # last instant of the window of the last test origin
    assert len(P.days()) == 203


# ------------------------------------------------------------------------------------------------ block P
def ev_frame(rows: list[tuple]) -> pl.DataFrame:
    """rows: (user_id, ts_us, brand_id | None, price)."""
    return pl.DataFrame({"user_id": [r[0] for r in rows], "ts": [r[1] for r in rows], "brand_id": [r[2] for r in rows], "price": [r[3] for r in rows]},
                        schema={"user_id": pl.Int64, "ts": pl.Int64, "brand_id": pl.UInt32, "price": pl.Float32})


def test_block_p_window_edges_and_values_and_nan_rules():
    c = CTX.c
    rows = [(1, c - 1, 5, -2.0), (1, c, 5, -9.0), (1, c - 7 * DAY_US, 6, 4.0), (1, c - 7 * DAY_US - 1, 5, -1.0), (1, c - 60 * DAY_US, None, 2.0), (1, c - 60 * DAY_US - 1, 5, -50.0),
            (1, c + HOUR_US, 5, -70.0), (3, c - 40 * DAY_US, 6, -3.0)]
    ev = window_events(ev_frame(rows), CTX)
    assert ev.height == 5  # c itself, the embargo interval and the instant before c - W are outside [c - W, c)
    users = pl.DataFrame({"user_id": [1, 2, 3]}, schema={"user_id": pl.Int64})
    top = [5, 6]
    out = P.pay_block(ev, users, CTX, top)
    assert out.columns == ["user_id", *P.columns((7, 30, 60), top)] and all(t == pl.Float32 for t in out.schema.values() if t != pl.Int64)
    u1 = out.filter(pl.col("user_id") == 1).row(0, named=True)
    assert (u1["pay__n_7d"], u1["pay__n_30d"], u1["pay__n_60d"]) == (2, 3, 4)  # c-1, c-7d | + c-7d-1 | + c-60d
    assert (u1["pay__n_neg_7d"], u1["pay__n_pos_7d"]) == (1, 1) and u1["pay__sum_neg_7d"] == pytest.approx(2.0) and u1["pay__sum_pos_7d"] == pytest.approx(4.0)
    assert u1["pay__net_7d"] == pytest.approx(2.0) and u1["pay__mean_7d"] == pytest.approx(1.0) and u1["pay__std_7d"] == pytest.approx(3.0)
    v60 = np.array([-2.0, 4.0, -1.0, 2.0])
    assert u1["pay__mean_60d"] == pytest.approx(v60.mean()) and u1["pay__std_60d"] == pytest.approx(v60.std()) and u1["pay__neg_share_60d"] == pytest.approx(0.5)
    assert u1["pay__active_days_60d"] == 3 and u1["pay__n_brands_60d"] == 2 and u1["pay__brand_share_60d"] == pytest.approx(0.75)
    assert u1["pay__recency_h"] == pytest.approx(1 / 3.6e9) and u1["pay__has_pay"] == 1.0
    assert u1["pay__top_share_30d"] == pytest.approx(1.0) and u1["pay__top00_30d"] == 2 and u1["pay__top01_30d"] == 1  # brand 5: c-1 and c-7d-1; brand 6: c-7d
    u2 = out.filter(pl.col("user_id") == 2).row(0, named=True)  # no payment: zeros for counts and sums, NaN (null) elsewhere, flag 0
    for k in (7, 30, 60):
        assert all(u2[f"pay__{n}_{k}d"] == 0 for n in P.ZERO_FILLED)
        assert all(u2[f"pay__{n}_{k}d"] is None for n in ("mean", "std", "neg_share", "brand_share"))
    assert u2["pay__recency_h"] is None and u2["pay__has_pay"] == 0.0 and u2["pay__top_share_30d"] is None and u2["pay__top00_30d"] == 0
    u3 = out.filter(pl.col("user_id") == 3).row(0, named=True)  # one payment 40 days back: outside 7d and 30d, inside 60d; std needs n > 1
    assert (u3["pay__n_30d"], u3["pay__n_60d"], u3["pay__has_pay"]) == (0, 1, 1.0) and u3["pay__std_60d"] is None and u3["pay__mean_60d"] == pytest.approx(-3.0)


def test_block_p_ignores_events_after_the_cutoff_whatever_the_window_rows():
    c = CTX.c
    users = pl.DataFrame({"user_id": [1]}, schema={"user_id": pl.Int64})
    base = [(1, c - DAY_US, 5, -1.0)]
    future = [(1, c + k * HOUR_US, 5, -1000.0) for k in range(0, 80)]
    a = P.pay_block(window_events(ev_frame(base), CTX), users, CTX, [5])
    b = P.pay_block(window_events(ev_frame(base + future), CTX), users, CTX, [5])
    assert a.equals(b)


def test_core_registry_is_untouched_by_the_payments_block():
    from csr.modules.adoption.config_a1 import a1_config
    from csr.modules.adoption.features import registry as R

    cfg = a1_config(Path(__file__).resolve().parents[2] / "configs/experiments/a1/e1_1_ladder.yaml")
    assert "pay" not in R.build_blocks(cfg.vocab, cfg.win) and not any("pay" in a for a in R.ARMS)
    assert R.storage_hash(cfg.vocab, cfg.win) == "649ba0f353a1"  # the directory name of the existing core features


def test_select_topk_uses_only_payments_before_the_first_train_cutoff(tmp_path):
    out = tmp_path / "pay"
    c = WIN.cutoff_us(1150)
    for d in range(1089, 1150):
        rows = [(1, d * DAY_US + 10, 7, -1.0), (2, d * DAY_US + 11, 7, -1.0), (3, d * DAY_US + 12, 5, -1.0), (4, d * DAY_US + 13, 6, -1.0), (5, d * DAY_US + 14, None, -1.0)]
        df = ev_frame(rows).with_columns(uhash_v1(pl.col("user_id")).alias("uhash"))
        if d == 1149:  # after the cutoff of origin 1150 (second half of day 1149): a huge brand 9 that must not be counted
            df = pl.concat([df, ev_frame([(1, c + k, 9, -1.0) for k in range(1, 400)]).with_columns(uhash_v1(pl.col("user_id")).alias("uhash"))])
        out.mkdir(exist_ok=True)
        df.write_parquet(P.day_file(out, d))
    assert P.select_topk(out, WIN, k=3) == [7, 5, 6]  # 2 rows/day for brand 7; ties (brands 5 and 6) by the smaller id; brand 9 is after c


# ------------------------------------------------------------------------------------------------ the pipeline on the synthetic store
def synth_payments(root: Path, users: np.ndarray, seed: int = 3) -> None:
    """Interim-format payments for the synthetic days 100..229 (user_id i64, ts, brand_id u32 nullable, price f32, uhash)."""
    from csr.modules.adoption.synthetic import DAY_LO, N_DAYS

    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    for d in range(DAY_LO, DAY_LO + N_DAYS):
        n = 3 * len(users)
        u = rng.choice(users, n // 3)
        ts = d * DAY_US + rng.integers(0, DAY_US, len(u))
        b = np.where(rng.random(len(u)) < 0.4, -1, rng.integers(1, 40, len(u)))
        df = pl.DataFrame({"user_id": u, "ts": ts, "brand_id": b, "price": rng.normal(-2, 3, len(u)).clip(-10, 10)},
                          schema={"user_id": pl.Int64, "ts": pl.Int64, "brand_id": pl.Int64, "price": pl.Float32})
        df = df.with_columns(pl.when(pl.col("brand_id") < 0).then(None).otherwise(pl.col("brand_id")).cast(pl.UInt32), uhash_v1(pl.col("user_id")).alias("uhash"))
        df.sort(["uhash", "user_id", "ts", "brand_id", "price"]).write_parquet(P.day_file(root, d), row_group_size=1000)


@pytest.fixture(scope="module")
def pipe(tmp_path_factory):
    from csr.modules.adoption.pipeline import origins_for, run_features, run_samples
    from csr.modules.adoption.synthetic import build_synthetic_store

    store, cfg, latent, raw = build_synthetic_store(tmp_path_factory.mktemp("x5syn"), n_users=1500, seed=11)
    org = origins_for(cfg, "dev")
    run_samples(store, cfg, "S3", org, "dev")
    run_features(store, cfg, "S3", org, chunk=100)
    pay = tmp_path_factory.mktemp("x5pay")
    users = pl.read_parquet(raw / "users.pq")["user_id"].to_numpy().astype(np.int64)
    synth_payments(pay, users)
    topk = P.select_topk(pay, cfg.win, k=5, before_day=cfg.cal.train[0], lo=100)
    return store, cfg, pay, topk, org


def test_pay_features_sliced_equal_unsliced_and_match_a_brute_force_reference(pipe):
    import shutil

    store, cfg, pay, topk, org = pipe
    origins = [o for o in org if cfg.split_of(o) in ("train", "val")][:3]
    P.run_pay_features(store, cfg, "S3", origins, pay, topk, chunk=100)
    from csr.modules.adoption.features import registry as R

    reg = R.storage_hash(cfg.vocab, cfg.win)
    whole = P.load_pay(store, cfg, "S3", origins).sort("origin", "user_id")
    shutil.rmtree(P.pay_dir(store, "S3", reg))
    P.run_pay_features(store, cfg, "S3", origins, pay, topk, chunk=20)
    assert len(list((P.pay_feature_path(store, "S3", reg, origins[0])).glob("part-*.pq"))) == 5
    got = P.load_pay(store, cfg, "S3", origins).sort("origin", "user_id")
    assert got.equals(whole) and got.select(pl.struct("user_id", "origin").n_unique()).item() == got.height
    # brute force on one origin: count and has_pay from the raw payment files with explicit bounds
    d = origins[1]
    ctx = Ctx(d, cfg.win)
    lo, hi = ctx.bounds()
    allp = pl.concat([pl.read_parquet(P.day_file(pay, x)) for x in range(lo // DAY_US, (hi - 1) // DAY_US + 1)])
    ref = allp.filter((pl.col("ts") >= lo) & (pl.col("ts") < hi)).group_by("user_id").agg(pl.len().alias("n60"), (pl.col("ts") >= hi - 7 * DAY_US).sum().alias("n7"))  # synthetic W = 30: the full window is the 30-day one
    g = got.filter(pl.col("origin") == d).join(ref, on="user_id", how="left").with_columns(pl.col("n60", "n7").fill_null(0))
    assert (g["pay__n_30d"].cast(pl.Int64) == g["n60"].cast(pl.Int64)).all() and (g["pay__n_7d"].cast(pl.Int64) == g["n7"].cast(pl.Int64)).all()
    assert ((g["pay__has_pay"] == 1) == (g["n60"] > 0)).all()
    assert cfg.win.W_days == 30 and "pay__n_30d" in g.columns and "pay__n_60d" not in g.columns  # synthetic W = 30: windows (7, 30), "60d" holds the 30-day window below


def test_missing_payment_day_is_a_hard_error(pipe, tmp_path):
    store, cfg, pay, topk, org = pipe
    with pytest.raises(FileNotFoundError, match="payment day files missing"):
        P.read_window_rows(tmp_path, Ctx(org[0], cfg.win), 0, 5)


# ------------------------------------------------------------------------------------------------ runner (CPU, GPU hooks patched)
@pytest.fixture
def cpu_runner(monkeypatch):
    from csr.core.models import lgbm
    from csr.modules.adoption.experiments import x4, x5

    def params(p, seed, objective="binary:logistic", extra=None):
        return {"objective": objective, "device": "cpu", "tree_method": "hist", "nthread": 2, "seed": seed, "verbosity": 0, **{k: (int(v) if k in ("max_depth", "max_bin") else float(v)) for k, v in p.items()},
                **(extra or {})}

    monkeypatch.setattr(x4, "require_cuda", lambda: None)
    monkeypatch.setattr(x5, "require_cuda", lambda: None)
    monkeypatch.setattr(x4, "gpu_macro_ap", lambda y, s, o: lgbm.macro_ap(np.asarray(y), np.asarray(s), np.asarray(o)))
    monkeypatch.setattr(x5, "gpu_macro_ap", x4.gpu_macro_ap)
    monkeypatch.setattr(x4, "xgb_params", params)
    monkeypatch.setattr(x5, "split_guard", lambda *a, **k: None)
    monkeypatch.setattr(x5, "load_booster", lambda p: __import__("xgboost").Booster(model_file=str(p)))
    return x4, x5


def small_params(oid_keys):
    base = {"eta": 0.2, "max_depth": 3, "min_child_weight": 1.0, "subsample": 0.9, "colsample_bytree": 0.9, "reg_lambda": 1.0, "reg_alpha": 0.01, "gamma": 0.01, "max_bin": 64}
    return {"studies": {k: {"best_params": base} for k in oid_keys}}


def test_x5_runner_tune_fit_save_score_and_report_alignment(pipe, cpu_runner, tmp_path):
    x4, x5 = cpu_runner
    store, cfg, pay, topk, org = pipe
    tr = list(cfg.cal.train)
    P.run_pay_features(store, cfg, "S3", [o for o in org if o in tr or o in cfg.cal.val], pay, topk, chunk=100)
    x4p = tmp_path / "x4.json"
    x4p.write_text(json.dumps(small_params([f"{o}/{f}" for o in ("B1",) for f in ("q2", "q5")])))
    x5p = tmp_path / "x5.json"
    out = tmp_path / "x5"
    monkey_tier = "S3"  # the synthetic store only has the S3 tables
    res = x5.tune_x5(store, cfg, [("B1", "q5"), ("B1", "q5p")], x5p, max_trials=2, cap_h=0.5, tier=monkey_tier, x4_params=x4p, log=lambda s: None)
    assert set(res["studies"]) == {"B1/q5", "B1/q5p"} and all(v["n_done"] == 2 for v in res["studies"].values())
    s5, s5p = res["studies"]["B1/q5"], res["studies"]["B1/q5p"]
    assert s5["trials"][0]["params"] == s5p["trials"][0]["params"] == small_params(["x"])["studies"]["x"]["best_params"]  # trial 0 = the X4 tuned Q5 configuration, for both arms
    assert s5p["n_columns"] > s5["n_columns"] and s5p["n_columns"] - s5["n_columns"] == len(P.columns((7, 30), topk))
    r = x5.run_x5(store, cfg, x5p, out, outcomes=("B1",), fsets=("q5", "q5p", "q2"), seeds=(17,), tier_train=monkey_tier, tier_eval="S3", x4_params=x4p, log=lambda s: None)
    assert {(x["fs"], x["outcome"], x["seed"]) for x in r} == {("q5", "B1", 17), ("q5p", "B1", 17), ("q2", "B1", 17)}
    dfs = {fs: pl.read_parquet(x5.preds_path(out, "val", fs, "B1", 17)) for fs in ("q5", "q5p", "q2")}
    k = dfs["q5"].select("user_id", "origin")
    assert all(d.select("user_id", "origin").equals(k) and d["y"].equals(dfs["q5"]["y"]) and d["has_pay"].equals(dfs["q5"]["has_pay"]) for d in dfs.values())
    assert set(dfs["q5"]["origin"].unique()) == set(cfg.cal.val) and dfs["q5"]["has_pay"].sum() > 0
    assert not np.allclose(dfs["q5"]["logit"].to_numpy(), dfs["q5p"]["logit"].to_numpy())
    # the saved booster reproduces the scores (the test stage scores the saved boosters)
    d = x5.PArmData(store, cfg, "B1", "q5p", "S3", "S3", x4.NEG_W, 17, "val", load_train=False)
    meta, lg = x5.score_cell(d, {17: x5.load_booster(x5.model_path(out, "q5p", "B1", 17))})
    assert np.allclose(lg[17], dfs["q5p"]["logit"].to_numpy(), atol=1e-6) and meta["user_id"].equals(dfs["q5p"]["user_id"])
    run2 = x5.run_x5(store, cfg, x5p, out, outcomes=("B1",), fsets=("q5", "q5p", "q2"), seeds=(17,), tier_train=monkey_tier, x4_params=x4p, log=lambda s: None)
    assert run2 == []  # a restart skips finished cells
    from csr.modules.adoption.report_x5 import load_cell, value_rule

    cell = load_cell(out, "val", "B1")
    assert {"s_q5", "s_q5p", "s_q2", "target"} <= set(cell.columns) and cell.height == dfs["q5"].height
    assert value_rule(0.06, 0.01) and not value_rule(0.06, -0.01) and not value_rule(0.04, 0.02)


def test_the_test_stage_refuses_the_gap_and_unregistered_use(pipe):
    from csr.modules.adoption.experiments import x5

    store, cfg, *_ = pipe
    with pytest.raises(AssertionError):
        x5.PArmData(store, cfg, "B1", "q5", "S3", "S3", 0.1, 17, "gap", load_train=False)
    with pytest.raises(PermissionError, match="val and test only"):
        x5.split_guard("train")


# ------------------------------------------------------------------------------------------------ the split guard (a throw-away git repository)
def git(repo, *a):
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *a], check=True, capture_output=True)


def test_split_guard_needs_the_tag_for_val_and_a_committed_val_report_for_test(tmp_path):
    from csr.modules.adoption.experiments import x5

    git(tmp_path, "init", "-q")
    (tmp_path / "docs/results").mkdir(parents=True)
    (tmp_path / "README").write_text("x")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "init")
    with pytest.raises(PermissionError, match="registration tag"):
        x5.split_guard("val", tmp_path)
    git(tmp_path, "tag", "-a", x5.TAG, "-m", "prereg")
    x5.split_guard("val", tmp_path)
    with pytest.raises(PermissionError, match="committed"):  # no report at all
        x5.split_guard("test", tmp_path)
    rep = tmp_path / x5.VAL_REPORT
    rep.write_text("report")
    with pytest.raises(PermissionError, match="committed"):  # written, not committed
        x5.split_guard("test", tmp_path)
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "val report")
    x5.split_guard("test", tmp_path)
    rep.write_text("report edited after the commit")
    with pytest.raises(PermissionError, match="unchanged"):
        x5.split_guard("test", tmp_path)


def test_report_renders_from_a_summary(tmp_path):
    from csr.modules.adoption.report_m2b import classify
    from csr.modules.adoption.report_x5 import render

    def st(r, lo, hi):
        return {"r": r, "r_lo": lo, "r_hi": hi, "r_lo90": lo + 0.005, "r_hi90": hi - 0.005, "p": 0.01, "p_holm": 0.03, "class": classify(r, lo, hi, lo + 0.005, hi - 0.005, 0.05), "adds_value": bool(r >= 0.05 and lo > 0)}

    o = {"n": 100, "positives": 10, "n_pay": 90, "pos_pay": 9, "pos_naive": 5, "share_rows_with_payments": 0.9, "ap": {"s_q5": 0.02, "s_q5p": 0.0215, "s_q2": 0.01}, "ap_pay": {},
         "r": st(0.075, 0.03, 0.12), "r_naive": st(0.1, 0.04, 0.16), "r_pay": st(0.08, 0.03, 0.13), "r_nopay": st(0.0, -0.1, 0.1), "q2_to_q5": st(0.5, 0.4, 0.6), "q2_to_q5p": st(0.6, 0.5, 0.7),
         "seed_ap": {"17": {"q5": 0.02, "q5p": 0.0215, "r": 0.075}}, "gain_share_P": 0.12}
    res = {"split": "val", "n_boot": 1000, "gpu_seed": 17, "holm_family_size": 3, "outcomes": {"A1": o, "B1": o, "B2": o}}
    txt = render(res, tmp_path, None)
    assert "A1 (primary)" in txt and "+7.5% [+3.0%, +12.0%]" in txt and "adds value" in txt and "12.0%" in txt
