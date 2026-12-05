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

RETAIL = [1, 2, 3, 4, 5]  # synthetic retail-catalogue brands (the synthetic payments use brand ids 1..39)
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
    topk_nr = P.select_topk(pay, cfg.win, k=5, before_day=cfg.cal.train[0], lo=100, exclude=RETAIL)
    tr = list(cfg.cal.train)
    ors = [o for o in org if o in tr or o in cfg.cal.val]
    P.run_pay_features(store, cfg, "S3", ors, pay, topk, chunk=100)
    P.run_pay_features(store, cfg, "S3", ors, pay, topk_nr, chunk=100, variant="P_noretail", exclude=RETAIL, exclude_sha="x")
    x4p = tmp_path / "x4.json"
    x4p.write_text(json.dumps(small_params([f"{o}/{f}" for o in ("B1",) for f in ("q2", "q5")])))
    x5p = tmp_path / "x5.json"
    out = tmp_path / "x5"
    monkey_tier = "S3"  # the synthetic store only has the S3 tables
    res = x5.tune_x5(store, cfg, [("B1", "q5"), ("B1", "q5p"), ("B1", "q5pn")], x5p, max_trials=2, cap_h=0.5, tier=monkey_tier, x4_params=x4p, log=lambda s: None)
    assert set(res["studies"]) == {"B1/q5", "B1/q5p", "B1/q5pn"} and all(v["n_done"] == 2 for v in res["studies"].values())
    s5, s5p, s5n = res["studies"]["B1/q5"], res["studies"]["B1/q5p"], res["studies"]["B1/q5pn"]
    assert s5["trials"][0]["params"] == s5p["trials"][0]["params"] == s5n["trials"][0]["params"] == small_params(["x"])["studies"]["x"]["best_params"]  # trial 0 = the X4 tuned Q5 configuration, for all arms
    assert s5p["n_columns"] > s5["n_columns"] and s5p["n_columns"] - s5["n_columns"] == len(P.columns((7, 30), topk)) == s5n["n_columns"] - s5["n_columns"]
    r = x5.run_x5(store, cfg, x5p, out, outcomes=("B1",), fsets=("q5", "q5p", "q5pn", "q2"), seeds=(17,), tier_train=monkey_tier, tier_eval="S3", x4_params=x4p, log=lambda s: None)
    assert {(x["fs"], x["outcome"], x["seed"]) for x in r} == {("q5", "B1", 17), ("q5p", "B1", 17), ("q5pn", "B1", 17), ("q2", "B1", 17)}
    dfs = {fs: pl.read_parquet(x5.preds_path(out, "val", fs, "B1", 17)) for fs in ("q5", "q5p", "q5pn", "q2")}
    k = dfs["q5"].select("user_id", "origin")
    assert all(d.select("user_id", "origin").equals(k) and d["y"].equals(dfs["q5"]["y"]) and d["has_pay"].equals(dfs["q5"]["has_pay"]) and d["has_pay_nr"].equals(dfs["q5"]["has_pay_nr"]) for d in dfs.values())
    assert set(dfs["q5"]["origin"].unique()) == set(cfg.cal.val) and dfs["q5"]["has_pay"].sum() > 0
    assert (dfs["q5"]["has_pay_nr"] <= dfs["q5"]["has_pay"]).all()  # removing retail brands can only remove users from "with payments"
    assert not np.allclose(dfs["q5"]["logit"].to_numpy(), dfs["q5p"]["logit"].to_numpy()) and not np.allclose(dfs["q5p"]["logit"].to_numpy(), dfs["q5pn"]["logit"].to_numpy())
    # the saved booster reproduces the scores (the test stage scores the saved boosters)
    d = x5.PArmData(store, cfg, "B1", "q5p", "S3", "S3", x4.NEG_W, 17, "val", load_train=False)
    meta, lg = x5.score_cell(d, {17: x5.load_booster(x5.model_path(out, "q5p", "B1", 17))})
    assert np.allclose(lg[17], dfs["q5p"]["logit"].to_numpy(), atol=1e-6) and meta["user_id"].equals(dfs["q5p"]["user_id"])
    run2 = x5.run_x5(store, cfg, x5p, out, outcomes=("B1",), fsets=("q5", "q5p", "q5pn", "q2"), seeds=(17,), tier_train=monkey_tier, x4_params=x4p, log=lambda s: None)
    assert run2 == []  # a restart skips finished cells
    from csr.modules.adoption.report_x5 import load_cell, value_rule

    cell = load_cell(out, "val", "B1")
    assert {"s_q5", "s_q5p", "s_q5pn", "s_q2", "target"} <= set(cell.columns) and cell.height == dfs["q5"].height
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
    with pytest.raises(PermissionError, match="a1-x5-amend1"):  # the amendment tag is needed as well
        x5.split_guard("val", tmp_path)
    git(tmp_path, "tag", "-a", x5.TAG2, "-m", "amendment 1")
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


# ================================================================================================ amendment 1: brand domains, P_noretail, leakage diagnostic, decision, guards
def test_brand_domains_rule_sets_not_exclusive_hash_checked_and_registered(tmp_path):
    from csr.modules.adoption import brand_domains as BD

    small = tmp_path / "small"
    for dom, brands in {"retail": [3, 3, 9], "marketplace": [9, 11], "offers": [3, 11, 20, None]}.items():
        (small / dom).mkdir(parents=True)
        pl.DataFrame({"item_id": [str(i) for i in range(len(brands))], "brand_id": brands}, schema={"item_id": pl.Utf8, "brand_id": pl.UInt64}).write_parquet(small / dom / "items.pq")
    m = BD.build(small)
    assert (m["retail"], m["marketplace"], m["offers"]) == ([3, 9], [9, 11], [3, 11, 20])  # null item brands ignored; a brand in several catalogues is in each of them
    assert m["overlap"] == {"retail&marketplace": 1, "retail&offers": 1, "marketplace&offers": 1} and m["sizes"] == {"retail": 2, "marketplace": 2, "offers": 3}
    f = tmp_path / "bd.json"
    f.write_text(json.dumps(m))
    assert BD.load(f, registered=False)["retail"] == [3, 9]
    with pytest.raises(AssertionError, match="differs from the registered"):
        BD.load(f)
    m["retail"] = [3, 9, 10]
    f.write_text(json.dumps(m))
    with pytest.raises(AssertionError, match="was modified"):
        BD.load(f, registered=False)
    real = BD.load()  # the registered file of the repository: 8 / 231 / 5683 brands with the sha256 values of the amendment
    assert (len(real["retail"]), len(real["marketplace"]), len(real["offers"])) == (8, 231, 5683)
    assert real["retail"] == [25989, 37799, 48632, 60434, 65693, 146468, 185133, 240838]
    assert real["sha256"]["retail"].startswith("b1f71b1c") and real["sha256"]["offers"].startswith("c47e5bbc")


def test_select_topk_can_exclude_brands(tmp_path):
    out = tmp_path / "pay"
    for d in range(1089, 1150):
        rows = [(1, d * DAY_US + 10, 7, -1.0), (2, d * DAY_US + 11, 7, -1.0), (3, d * DAY_US + 12, 5, -1.0), (4, d * DAY_US + 13, 6, -1.0), (5, d * DAY_US + 14, None, -1.0)]
        out.mkdir(exist_ok=True)
        ev_frame(rows).with_columns(uhash_v1(pl.col("user_id")).alias("uhash")).write_parquet(P.day_file(out, d))
    assert P.select_topk(out, WIN, k=3) == [7, 5, 6] and P.select_topk(out, WIN, k=3, exclude=[7]) == [5, 6] and P.select_topk(out, WIN, k=3, exclude=[7, 5, 6]) == []


def test_p_noretail_block_drops_retail_rows_everywhere_and_keeps_null_brands(pipe):
    import shutil

    store, cfg, pay, topk, org = pipe
    from csr.modules.adoption.features import registry as R

    origins = [o for o in org if cfg.split_of(o) in ("train", "val")][:2]
    topk_nr = P.select_topk(pay, cfg.win, k=5, before_day=cfg.cal.train[0], lo=100, exclude=RETAIL)
    assert not set(topk_nr) & set(RETAIL) and topk_nr != topk
    reg = R.storage_hash(cfg.vocab, cfg.win)
    with pytest.raises(AssertionError, match="P takes no excluded brands"):
        P.run_pay_features(store, cfg, "S3", origins, pay, topk, chunk=100, variant="P", exclude=RETAIL)
    with pytest.raises(AssertionError, match="P_noretail needs the retail list"):
        P.run_pay_features(store, cfg, "S3", origins, pay, topk_nr, chunk=100, variant="P_noretail")
    P.run_pay_features(store, cfg, "S3", origins, pay, topk, chunk=100)
    P.run_pay_features(store, cfg, "S3", origins, pay, topk_nr, chunk=100, variant="P_noretail", exclude=RETAIL, exclude_sha="x")
    sp = json.loads((P.pay_dir(store, "S3", reg, "P_noretail") / "spec.json").read_text())
    assert sp["version"] == "pay_v1_noretail" and sp["exclude_sha256"] == "x" and sp["topk"] == topk_nr and "variant" not in json.loads((P.pay_dir(store, "S3", reg) / "spec.json").read_text())
    assert P.pay_dir(store, "S3", reg, "P_noretail") != P.pay_dir(store, "S3", reg)
    full, nr = P.load_pay(store, cfg, "S3", origins).sort("origin", "user_id"), P.load_pay(store, cfg, "S3", origins, "P_noretail").sort("origin", "user_id")
    assert full.height == nr.height and full.columns == nr.columns and nr["user_id"].equals(full["user_id"])
    d = origins[1]
    ctx = Ctx(d, cfg.win)
    lo, hi = ctx.bounds()
    allp = pl.concat([pl.read_parquet(P.day_file(pay, x)) for x in range(lo // DAY_US, (hi - 1) // DAY_US + 1)]).filter((pl.col("ts") >= lo) & (pl.col("ts") < hi))
    keep = allp.filter(pl.col("brand_id").is_null() | ~pl.col("brand_id").is_in(RETAIL)).group_by("user_id").agg(pl.len().alias("n"))
    drop = allp.filter(pl.col("brand_id").is_in(RETAIL)).group_by("user_id").agg(pl.len().alias("m"))
    g = nr.filter(pl.col("origin") == d).join(keep, on="user_id", how="left").join(drop, on="user_id", how="left").join(full.filter(pl.col("origin") == d).select("user_id", pl.col("pay__n_30d").alias("n_full")), on="user_id").fill_null(0)
    assert (g["pay__n_30d"].cast(pl.Int64) == g["n"].cast(pl.Int64)).all()  # the 30-day window of the synthetic W: every column is computed on the rows without retail brands
    assert (g["n_full"].cast(pl.Int64) - g["pay__n_30d"].cast(pl.Int64) == g["m"].cast(pl.Int64)).all() and g["m"].sum() > 0
    assert not pl.Series(topk_nr).is_in(RETAIL).any()
    shutil.rmtree(P.pay_dir(store, "S3", reg, "P_noretail"))  # leave the shared store as the other tests expect it
    shutil.rmtree(P.pay_dir(store, "S3", reg))


def test_leak_diag_origin_rows_flags_and_gap_on_hand_built_events():
    from csr.modules.adoption import leak_diag as LD

    h = HOUR_US
    t = 1500 * DAY_US
    c = t - 12 * h
    s = pl.DataFrame({"user_id": [1, 2, 3, 4], "y_strict": [1, 1, 0, 0]}, schema={"user_id": pl.Int64, "y_strict": pl.Int8})
    fo = pl.DataFrame({"user_id": [1, 2, 3], "first_ts": [t + 30 * h, t + 100 * h, t + 5 * h]}, schema={"user_id": pl.Int64, "first_ts": pl.Int64})  # user 3 is a negative: its first_ts is not used
    ev = pl.DataFrame({"user_id": [1, 1, 2, 2, 3, 4], "ts": [c - 3 * h, t + 20 * h, c - 30 * h, c - 61 * DAY_US, c - 5 * h, c + 1 * h]}, schema={"user_id": pl.Int64, "ts": pl.Int64})
    r = LD.origin_rows(s, fo, ev, t, c, 60, 14, np.random.default_rng(1), 1500).sort("user_id")
    u = {x["user_id"]: x for x in r.to_dicts()}
    # user 1 (order at t + 30 h; payments at c - 3 h and t + 20 h): inside c24 / c48; t + 20 h is 10 h before the order (o24, o48) but after c; c - 3 h = t - 15 h is in [p - 48 h, c) only
    assert u[1]["y"] == 1 and u[1]["c24"] and u[1]["c48"] and u[1]["o24"] and u[1]["o48"] and not u[1]["o24f"] and u[1]["o48f"]
    assert u[1]["gap_h"] == pytest.approx(45.0)  # the last payment before c is t - 15 h, the order t + 30 h
    # user 2 (order at t + 100 h): a payment 30 h before c is in c48 only; the payment 61 days before c is outside the 60-day window and every other window
    assert not u[2]["c24"] and u[2]["c48"] and not u[2]["o24"] and not u[2]["o48"] and u[2]["gap_h"] == pytest.approx(142.0)
    # user 3 (negative): a payment 5 h before c is in c24; its matched point is t + 30 h or t + 100 h (the offsets of the positives)
    assert u[3]["y"] == 0 and u[3]["c24"] and not u[3]["o24"] and u[3]["gap_h"] in (pytest.approx(47.0), pytest.approx(117.0))
    # user 4 (negative): its only payment is after c, so no window cut at c and no gap before c
    assert u[4]["y"] == 0 and not u[4]["c24"] and not u[4]["c48"] and not u[4]["o24f"] and not u[4]["o48f"] and u[4]["gap_h"] is None
    assert r.height == 4 and set(r.columns) == set(LD.DIAG_KEYS)
    a = LD.origin_rows(s, fo, ev, t, c, 60, 14, np.random.default_rng(1), 1500)
    assert a.equals(LD.origin_rows(s, fo, ev, t, c, 60, 14, np.random.default_rng(1), 1500))  # the matched points are deterministic given the seed
    bad = pl.DataFrame({"user_id": [1], "first_ts": [t - h]}, schema={"user_id": pl.Int64, "first_ts": pl.Int64})
    with pytest.raises(AssertionError, match="outside"):
        LD.origin_rows(s.head(1), bad, ev, t, c, 60, 14, np.random.default_rng(1), 1500)
    with pytest.raises(ValueError, match="no positive"):
        LD.origin_rows(s.filter(pl.col("y_strict") == 0), fo, ev, t, c, 60, 14, np.random.default_rng(1), 1500)


def test_leak_diag_summarize_counts_risk_ratio_bootstrap_and_determinism():
    from csr.modules.adoption import leak_diag as LD

    rng = np.random.default_rng(0)
    n_pos, n_neg = 400, 8000
    y = np.r_[np.ones(n_pos, np.int8), np.zeros(n_neg, np.int8)]
    c24 = np.r_[rng.random(n_pos) < 0.30, rng.random(n_neg) < 0.05]  # true RR about 6
    rows = pl.DataFrame({"user_id": np.arange(len(y)), "y": y, **{m: (c24 if m == "c24" else np.zeros(len(y), bool)) for m in LD.METRICS}, "gap_h": np.where(c24, 20.0, np.nan)})
    a = LD.summarize(rows, 300, 17)
    m = a["metrics"]["c24"]
    assert (m["k_pos"], m["n_pos"], m["k_neg"], m["n_neg"]) == (int(c24[:n_pos].sum()), n_pos, int(c24[n_pos:].sum()), n_neg)
    assert m["rr"] == pytest.approx((m["k_pos"] / n_pos) / (m["k_neg"] / n_neg)) and m["rr_lo"] < m["rr"] < m["rr_hi"] and m["rr_lo"] > 3.5 and a["n_users"] == len(y)
    assert a["metrics"]["c48"]["k_pos"] == 0 and a["gap_h"]["pos"]["n"] == m["k_pos"] and a["gap_h"]["pos"]["p50"] == 20.0 and a["gap_h"]["pos"]["bins_h"]["[12,24)"] == m["k_pos"]
    assert LD.summarize(rows, 300, 17)["metrics"]["c24"] == m and LD.summarize(rows, 300, 18)["metrics"]["c24"]["rr_lo"] != m["rr_lo"]  # seeded: same seed, same interval
    paired = rows.with_columns((pl.col("user_id") // 2).alias("user_id"))  # two rows per user: the bootstrap resamples users (clusters), not rows
    assert LD.summarize(paired, 100, 17)["n_users"] == len(y) // 2 and LD.summarize(paired, 100, 17)["metrics"]["c24"]["rr"] == pytest.approx(m["rr"])


def test_decision_rule_boundaries_and_fallbacks():
    from csr.modules.adoption import leak_diag as LD

    def diag(rr, lo, hi=9.0, n_pos=100, n_neg=1000):
        return {"A1": {"metrics": {"c24": {"rr": rr, "rr_lo": lo, "rr_hi": hi, "share_pos": 0.3, "share_neg": 0.1, "n_pos": n_pos, "n_neg": n_neg}}}}

    assert LD.decide(diag(3.0, 2.0))["primary_block"] == "P_noretail"  # both thresholds are inclusive
    assert LD.decide(diag(4.2, 2.5))["primary_block"] == "P_noretail"
    assert LD.decide(diag(2.99, 2.5))["primary_block"] == "P"
    assert LD.decide(diag(5.0, 1.99))["primary_block"] == "P"  # the lower bound decides as well
    assert LD.decide(diag(1.2, 0.9))["primary_block"] == "P" and LD.decide(diag(1.2, 0.9))["computed"]
    for bad in (None, {}, diag(float("nan"), 1.0), diag(float("inf"), float("inf")), diag(5.0, float("nan")), diag(5.0, 3.0, n_neg=0)):
        d = LD.decide(bad, "boom")
        assert d["primary_block"] == "P" and d["computed"] is False and "sensitivity arm" in d["reason"]
    assert "boom" in LD.decide(None, "boom")["reason"]
    md = LD.render_md(None, LD.decide(None, "boom"))
    assert "**P** is the primary block" in md and "could not be computed (boom)" in md


def test_leak_diag_end_to_end_on_the_synthetic_store_reads_train_origins_and_payments_before_val(pipe):
    from csr.modules.adoption import leak_diag as LD

    store, cfg, pay, topk, org = pipe
    lo, hi = LD.day_range(cfg)
    assert (lo, hi) == (100, 165) and hi < min(cfg.cal.val) and set(cfg.cal.train) & set(cfg.cal.val) == set()
    sets = {"retail": RETAIL, "offers": list(range(20, 40))}
    ev = LD.read_events(pay, lo, hi, sets, 100)
    assert set(ev.columns) == {"user_id", "ts", "retail", "offers"} and int(ev["ts"].max()) < (hi + 1) * DAY_US and (ev["retail"] | ev["offers"]).all()
    res = LD.run_diagnostic(store, cfg, pay, sets, 50, 17, outcomes=("A1", "B2") if {"A1", "B2"} <= set(cfg.outcomes) else tuple(list(cfg.outcomes)[:2]), tier="S3", uhash_lt=100, log=lambda s: None)
    assert res["scope"]["origins"] == list(cfg.cal.train) and res["scope"]["payment_days"] == [lo, hi]
    for oid in [k for k in res if k not in ("scope", "wall_s")]:
        r = res[oid]
        assert r["n_pos"] > 0 and r["n_neg"] > r["n_pos"] and set(r["metrics"]) == set(LD.METRICS)
        # nesting: the 24 h window is inside the 48 h window, the cut-at-c window inside the full one
        m = r["metrics"]
        assert m["c24"]["k_pos"] <= m["c48"]["k_pos"] and m["o24"]["k_pos"] <= m["o48"]["k_pos"] and m["o24f"]["k_pos"] <= m["o24"]["k_pos"] and m["o48f"]["k_neg"] <= m["o48"]["k_neg"]
    json.dumps(res, default=float)
    with pytest.raises(FileNotFoundError, match="day files missing"):
        LD.read_events(pay, lo - 5, hi, sets, 100)


def test_decide_command_writes_the_primary_block_report_and_the_fallback_deviation(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from csr.modules.adoption import cli_x5

    amend = tmp_path / "amend.md"
    amend.write_text("# amendment\n\n## Deviations\n(append dated entries only)\n")
    monkeypatch.setattr(cli_x5, "DIAG_JSON", tmp_path / "a" / "leak_diag.json")
    monkeypatch.setattr(cli_x5, "PRIMARY_TXT", tmp_path / "a" / "primary_block.txt")
    monkeypatch.setattr(cli_x5, "DIAG_MD", tmp_path / "docs" / "x5_leak_diagnostic.md")
    monkeypatch.setattr(cli_x5, "AMENDMENT", amend)
    monkeypatch.setattr(cli_x5, "X5_DIR", tmp_path / "a")
    monkeypatch.setattr("csr.modules.adoption.x5_guards.reg_guard", lambda root=None: None)
    run = CliRunner()
    # fallback: no diagnostic file (the diagnostic stage failed)
    why = tmp_path / "why.txt"
    why.write_text("exit 1, see x5_s1b_leak_diag.log: FileNotFoundError: payments_small is incomplete")
    r = run.invoke(cli_x5.app, ["decide", "--reason-file", str(why)])
    assert r.exit_code == 0, r.output
    assert (tmp_path / "a" / "primary_block.txt").read_text().strip() == "P" and "payments_small is incomplete" in (tmp_path / "docs" / "x5_leak_diagnostic.md").read_text()
    assert amend.read_text().count("diagnostic not computed (fallback of section 4)") == 1
    run.invoke(cli_x5.app, ["decide", "--reason-file", str(why)])
    assert amend.read_text().count("diagnostic not computed (fallback of section 4)") == 1  # idempotent
    # pass: a computed diagnostic that meets the rule
    (tmp_path / "a" / "leak_diag.json").unlink()
    m = {"k_pos": 60, "n_pos": 100, "share_pos": 0.6, "k_neg": 100, "n_neg": 1000, "share_neg": 0.1, "rr": 6.0, "rr_lo": 4.0, "rr_hi": 8.0, "n_boot": 10, "n_nonfinite_boot": 0}
    q = {"n": 0}
    one = {"n_rows": 1100, "n_users": 900, "n_pos": 100, "n_neg": 1000, "brand_set": "retail", "metrics": {k: m for k in ("c24", "c48", "o24", "o48", "o24f", "o48f")}, "gap_h": {"pos": q, "neg": q}}
    (tmp_path / "a").mkdir(exist_ok=True)
    (tmp_path / "a" / "leak_diag.json").write_text(json.dumps({"scope": {"origins": [1150, 1157], "payment_days": [1089, 1233], "n_boot": 10, "seed": 17}, "A1": one, "B2": {**one, "brand_set": "offers"}}))
    r = run.invoke(cli_x5.app, ["decide"])
    assert r.exit_code == 0 and (tmp_path / "a" / "primary_block.txt").read_text().strip() == "P_noretail"
    md = (tmp_path / "docs" / "x5_leak_diagnostic.md").read_text()
    assert "**P_noretail** is the primary block" in md and "RR 6.00 [4.00, 8.00]" in md and "A1 (retail brands)" in md and "B2 (offers brands)" in md
    assert json.loads((tmp_path / "a" / "leak_diag.json").read_text())["decision"]["primary_block"] == "P_noretail"


def test_diag_guard_needs_tag_committed_report_and_a_consistent_decision(tmp_path):
    from csr.modules.adoption.experiments import x5

    repo, out = tmp_path / "repo", tmp_path / "out"
    (repo / "docs/results").mkdir(parents=True)
    out.mkdir()
    git(repo, "init", "-q")
    (repo / "README").write_text("x")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "init")
    with pytest.raises(PermissionError, match="a1-x5-amend1"):
        x5.diag_guard(repo, out)
    git(repo, "tag", "-a", x5.TAG2, "-m", "amend")
    with pytest.raises(PermissionError, match="committed and unchanged"):  # no report yet
        x5.diag_guard(repo, out)
    rep = repo / x5.DIAG_REPORT
    rep.write_text("report")
    with pytest.raises(PermissionError, match="committed and unchanged"):  # written, not committed
        x5.diag_guard(repo, out)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "diag report")
    with pytest.raises(PermissionError, match="decision stage has not run"):
        x5.diag_guard(repo, out)
    (out / "leak_diag.json").write_text(json.dumps({"decision": {"primary_block": "P_noretail"}}))
    (out / "primary_block.txt").write_text("P\n")
    with pytest.raises(PermissionError, match="disagrees"):
        x5.diag_guard(repo, out)
    (out / "primary_block.txt").write_text("P_noretail\n")
    assert x5.diag_guard(repo, out) == "P_noretail"
    rep.write_text("edited after the commit")
    with pytest.raises(PermissionError, match="unchanged"):
        x5.diag_guard(repo, out)


def test_x5_commands_after_the_diagnostic_refuse_to_run_without_it(monkeypatch):
    from typer.testing import CliRunner

    from csr.modules.adoption import cli_x5
    from csr.modules.adoption import x5_guards as G

    def refuse(*a, **k):
        raise PermissionError("report not committed")

    monkeypatch.setattr(G, "diag_guard", refuse)
    for cmd in (["topk"], ["features", "--split", "train"], ["features", "--split", "train", "--block", "P_noretail"], ["tune"], ["run"], ["report"], ["test"], ["test-report"]):
        r = CliRunner().invoke(cli_x5.app, cmd)
        assert r.exit_code in (3, 4) or isinstance(r.exception, PermissionError), (cmd, r.exit_code, r.output)  # refused (4), no bootstrap gate (3) or the older split guard


def test_report_renders_both_blocks_labels_the_primary_and_cites_the_diagnostic(tmp_path):
    from csr.modules.adoption.report_m2b import classify
    from csr.modules.adoption.report_x5 import render

    def st(r, lo, hi, holm=0.03):
        return {"r": r, "r_lo": lo, "r_hi": hi, "r_lo90": lo + 0.005, "r_hi90": hi - 0.005, "p": 0.01, "p_holm": holm, "class": classify(r, lo, hi, lo + 0.005, hi - 0.005, 0.05), "adds_value": bool(r >= 0.05 and lo > 0)}

    def blk(r):
        return {"n_pay": 90, "pos_pay": 9, "share_rows_with_payments": 0.9, "r": st(r, r - 0.04, r + 0.04), "r_naive": st(0.1, 0.04, 0.16), "r_pay": st(0.08, 0.03, 0.13), "r_nopay": st(0.0, -0.1, 0.1), "q2_to_q5p": st(0.6, 0.5, 0.7),
                "seed_ap": {"17": {"q5": 0.02, "q5p": 0.0215, "r": r}}, "gain_share_P": 0.12}

    o = {"n": 100, "positives": 10, "pos_naive": 5, "ap": {"s_q5": 0.02, "s_q5p": 0.0215, "s_q5pn": 0.0205, "s_q2": 0.01}, "q2_to_q5": st(0.5, 0.4, 0.6), **blk(0.012), "sens": blk(0.075)}
    o["sens"]["r"]["p_holm"] = None
    diag = {"primary_block": "P_noretail", "computed": True, "rr": 5.1, "rr_lo": 3.2, "rr_hi": 7.7, "share_pos": 0.25, "share_neg": 0.049, "reason": "x"}
    res = {"split": "val", "n_boot": 1000, "gpu_seed": 17, "holm_family_size": 3, "primary_block": "P_noretail", "sensitivity_block": "P", "diagnostic": diag, "outcomes": {"A1": o, "B1": o, "B2": o}}
    txt = render(res, tmp_path, None)
    assert "**Primary block: P_noretail.**" in txt and "RR 5.10 [3.20, 7.70]" in txt and "25.00% of the A1 positives against 4.90%" in txt
    assert "Primary block P_noretail" in txt and "Sensitivity arm P (registered, outside Holm" in txt and "| A1 (primary) | 0.02000 | 0.02050 |" in txt  # the primary row uses the q5pn AP
    assert "| A1 | 0.02000 | 0.02150 |" in txt and "(unadjusted)" in txt and "P_noretail 12.0%, P 12.0%" in txt
    res2 = {**res, "primary_block": "P", "sensitivity_block": "P_noretail", "diagnostic": {"computed": False, "reason": "payments incomplete", "primary_block": "P"}}
    t2 = render(res2, tmp_path, None)
    assert "**Primary block: P.**" in t2 and "Diagnostic not computed: payments incomplete" in t2 and "Sensitivity arm P_noretail" in t2


def test_report_build_on_cpu_bootstrap_gives_primary_and_sensitivity_blocks_with_holm_on_the_primary_only(tmp_path, monkeypatch):
    from csr.core.eval.boot import Boot
    from csr.core.models import lgbm
    from csr.modules.adoption import report_x5 as RX
    from csr.modules.adoption.experiments import x5

    monkeypatch.setattr(RX, "require_cuda", lambda: None)
    monkeypatch.setattr(RX, "gate_ok", lambda *a, **k: True)
    monkeypatch.setattr(RX, "GBoot", Boot)
    monkeypatch.setattr(RX, "gpu_macro_ap", lambda y, s, o: lgbm.macro_ap(np.asarray(y), np.asarray(s), np.asarray(o)))
    rng = np.random.default_rng(5)
    n = 1500
    uid = np.arange(n)
    org = np.where(np.arange(n) % 2 == 0, 1235, 1242).astype(np.int32)
    out = tmp_path / "x5"
    (out / "runs").mkdir(parents=True)
    for oid in ("A1", "B1", "B2"):
        z = rng.normal(size=n)
        y = (rng.random(n) < 1 / (1 + np.exp(-(z - 3)))).astype(np.int8)
        has, has_nr = (rng.random(n) < 0.9).astype(np.int8), None
        has_nr = (has * (rng.random(n) < 0.95)).astype(np.int8)
        meta = pl.DataFrame({"user_id": uid, "origin": org, "y": y, "cohort": np.where(uid % 3 == 0, "naive", "aware"), "has_pay": has, "has_pay_nr": has_nr})
        for fs, gain in (("q5", 0.0), ("q5p", 1.0), ("q5pn", 0.5), ("q2", -0.5)):
            x5.write_preds(x5.preds_path(out, "val", fs, oid, 17), meta, z + gain * rng.normal(size=n) * 0.3 + (y * gain))
    res = RX.build(out, "val", 60, 17, primary="P_noretail", diag={"computed": True, "share_pos": 0.3, "share_neg": 0.05, "rr": 6.0, "rr_lo": 4.0, "rr_hi": 9.0, "reason": "x"})
    assert res["primary_block"] == "P_noretail" and res["sensitivity_block"] == "P" and res["holm_family_size"] == 3
    for oid, o in res["outcomes"].items():
        assert o["r"]["p_holm"] is not None and o["sens"]["r"]["p_holm"] is None
        assert o["r"]["r"] == pytest.approx(o["ap"]["s_q5pn"] / o["ap"]["s_q5"] - 1) and o["sens"]["r"]["r"] == pytest.approx(o["ap"]["s_q5p"] / o["ap"]["s_q5"] - 1)
        assert o["n_pay"] == int(pl.read_parquet(x5.preds_path(out, "val", "q5", oid, 17))["has_pay_nr"].sum()) and o["sens"]["n_pay"] > o["n_pay"]  # each block uses its own payment flag
        assert o["q2_to_q5p"]["r"] == pytest.approx(o["ap"]["s_q5pn"] / o["ap"]["s_q2"] - 1) and o["sens"]["q2_to_q5p"]["r"] == pytest.approx(o["ap"]["s_q5p"] / o["ap"]["s_q2"] - 1)
        assert "17" in o["seed_ap"] and "17" in o["sens"]["seed_ap"]
    prim = RX.build(out, "val", 60, 17, primary="P")
    assert prim["outcomes"]["A1"]["r"]["r"] == pytest.approx(prim["outcomes"]["A1"]["ap"]["s_q5p"] / prim["outcomes"]["A1"]["ap"]["s_q5"] - 1)
    txt = RX.render(res, out, None)
    assert "Primary block P_noretail" in txt and "Sensitivity arm P (registered" in txt
