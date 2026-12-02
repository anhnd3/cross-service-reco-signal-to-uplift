"""E1.8 pipeline on the Sber trio: probe (gate G-R), samples, features, tuned Q1 vs Q5 on val (plan 22.3, stages 13-15). Val only."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from csr.core.eval.boot import Boot, rel_stats
from csr.core.models import lgbm
from csr.core.models.tuning import tune
from csr.modules.replication import features as F
from csr.modules.replication import sber as S

META = ("user_id", "origin", "y_strict", "embargo_outcome", "split")
GATE_POS_TOTAL, GATE_POS_PER_ORIGIN = 1000, 300


def origins(cal: S.DayCalendar, splits: tuple[str, ...]) -> list[int]:
    return sorted(o for sp in splits for o in getattr(cal, sp))


def sample_path(paths: S.Paths, d: int) -> Path:
    return paths.processed / "samples" / f"origin={d}" / "part.pq"


def feature_path(paths: S.Paths, block: str, d: int) -> Path:
    return paths.processed / "features" / block / f"origin={d}" / "part.pq"


def run_samples(paths: S.Paths, ds: list[int], scope: str = "dev") -> list[dict]:
    st = []
    for d in ds:
        s = S.build_samples(paths, d, scope)
        sample_path(paths, d).parent.mkdir(parents=True, exist_ok=True)
        s.write_parquet(sample_path(paths, d), compression="zstd")
        st.append(
            {
                "origin": d,
                "split": S.split_of(d),
                "eligible": s.height,
                "pos": int(s["y_strict"].sum() or 0),
                "embargo": int(s["embargo_outcome"].sum()),
                "prevalence": float(s["y_strict"].mean())
                if s["y_strict"].null_count() < s.height
                else None,
            }
        )
    return st


def run_features(paths: S.Paths, ds: list[int]) -> list[dict]:
    st = []
    for d in ds:
        users = pl.read_parquet(sample_path(paths, d), columns=["user_id"])
        c = S.cutoff_us(d)
        ev = (
            S.window_events(paths, d)
            .join(users.lazy(), on="user_id", how="semi")
            .collect(engine="streaming")
        )
        for name, fn in (("act", F.act), ("sem", F.sem)):
            df = fn(ev, c, users)
            feature_path(paths, name, d).parent.mkdir(parents=True, exist_ok=True)
            df.write_parquet(feature_path(paths, name, d), compression="zstd")
        st.append({"origin": d, "users": users.height, "events": ev.height})
    return st


def load_arm(paths: S.Paths, ds: list[int], arm: str) -> tuple[pl.DataFrame, np.ndarray, list[str]]:
    metas, mats, cols = [], [], []
    for d in ds:
        x = pl.read_parquet(sample_path(paths, d))
        for b in F.ARMS[arm]:
            x = x.join(pl.read_parquet(feature_path(paths, b, d)), on="user_id", how="left")
        cols = [c for c in x.columns if c not in META and c != "outcome_id"]
        metas.append(x.select(*META))
        mats.append(x.select(cols).to_numpy(order="c").astype(np.float32, copy=False))
    return pl.concat(metas), np.concatenate(mats), cols


# --------------------------------------------------------------------------------------- probe (stage 13)
def _rows_per_day(dir_: Path) -> dict[int, int]:
    out: dict[int, int] = {}
    for d in range(S.T_END):
        out[d] = sum(
            pq.ParquetFile(f).metadata.num_rows for f in (dir_ / f"day={d:03d}").glob("*.pq")
        )
    return out


def probe(paths: S.Paths, scope: str = "dev") -> dict:
    """Only days < 96 for MegaMarket outcomes. Returns counts, funnel, hazard and the G-R gate."""
    end = S.DEV_END
    res: dict = {"scope": scope, "dev_end": end}
    rz, rm = _rows_per_day(paths.zvuk), _rows_per_day(paths.mm)
    res["rows_per_day"] = {
        "zvuk": {
            "min": min(rz.values()),
            "max": max(rz.values()),
            "zero_days": [d for d, v in rz.items() if v == 0],
        },
        "megamarket": {
            "min": min(rm.values()),
            "max": max(rm.values()),
            "zero_days": [d for d, v in rm.items() if v == 0],
        },
    }
    fz = pl.read_parquet(paths.index / "first_zvuk.parquet")
    mm = pl.read_parquet(paths.index / f"first_mm_{scope}.parquet")
    both = fz.join(mm, on="user_id", how="inner")
    res["overlap"] = {
        "zvuk_users": fz.height,
        "megamarket_users_dev": mm.height,
        "common_users": both.height,
        "common_with_order_dev": int(both["first_order_ts"].is_not_null().sum()),
    }
    # hazard of the first order by day among Zvuk users (left-censoring: day 0 is the start of observation, not of the user's life)
    fo_day = (
        both.filter(pl.col("first_order_ts").is_not_null())
        .select((pl.col("first_order_ts") // S.DAY_US).alias("d"))
        .group_by("d")
        .len()
        .sort("d")
    )
    at_risk, cum, haz = fz.height, 0, []
    cnt = dict(zip(fo_day["d"].to_list(), fo_day["len"].to_list(), strict=True))
    for d in range(end):
        n = cnt.get(d, 0)
        haz.append(
            {
                "day": d,
                "first_orders": n,
                "at_risk": at_risk - cum,
                "hazard": n / max(at_risk - cum, 1),
            }
        )
        cum += n
    res["hazard_by_day"] = haz[::7]
    # funnel on a 5% user sample: does an order have an earlier view or cart of the same item?
    sample_u = fz.filter(pl.col("user_id") % 20 == 0).select("user_id")
    ev = (
        S.scan(paths.mm, 0, end - 1)
        .join(sample_u.lazy(), on="user_id", how="semi")
        .collect(engine="streaming")
    )
    orders = ev.filter(pl.col("event") == 0).select("user_id", "item_id", pl.col("ts").alias("ots"))
    prior = (
        ev.filter(pl.col("event").is_in([2, 3]))
        .group_by("user_id", "item_id")
        .agg(pl.col("ts").min().alias("pts"))
    )
    j = orders.join(prior, on=["user_id", "item_id"], how="left")
    res["funnel"] = {
        "orders": orders.height,
        "share_with_earlier_view_or_cart_same_item": float(
            (j["pts"] < j["ots"]).fill_null(False).mean()
        )
        if orders.height
        else None,
        "events_by_type": {
            S.MM_EVENTS[k]: int(v) for k, v in ev.group_by("event").len().iter_rows()
        },
    }
    # positives / prevalence per origin of the population of plan 22.2 (train and val only)
    res["samples"] = (
        next(
            iter(
                json.loads(p.read_text())
                for p in [paths.processed / "samples_stats.json"]
                if p.exists()
            )
        )
        if (paths.processed / "samples_stats.json").exists()
        else None
    )
    if res["samples"]:
        val = [r for r in res["samples"] if r["split"] == "val"]
        res["g_r"] = {
            "val_positives": sum(r["pos"] for r in val),
            "per_origin": {r["origin"]: r["pos"] for r in val},
            "pass": sum(r["pos"] for r in val) >= GATE_POS_TOTAL
            and all(r["pos"] >= GATE_POS_PER_ORIGIN for r in val),
            "overlap_pass": res["overlap"]["common_with_order_dev"] >= 5000,
        }
    return res


# --------------------------------------------------------------------------------------- run (stage 15)
def run_val(
    paths: S.Paths,
    seeds: tuple[int, ...] = (17, 23, 42),
    n_trials: int = 50,
    n_boot: int = 1000,
    out: Path | None = None,
) -> dict:
    cal = S.calendar()
    tr = origins(cal, ("train",))
    ev = origins(cal, ("val",))
    res: dict = {
        "split": "val",
        "calendar": cal.name,
        "inner_train": list(cal.inner_train),
        "inner_val": list(cal.inner_val),
        "seeds": {},
        "tuning": {},
    }
    params: dict[str, dict] = {}
    data = {}
    for arm in F.ARMS:
        m_tr, x_tr, cols = load_arm(paths, tr, arm)
        m_ev, x_ev, _ = load_arm(paths, ev, arm)
        data[arm] = (m_tr, x_tr, m_ev, x_ev, cols)
        it = m_tr["origin"].is_in(list(cal.inner_train)).to_numpy()
        iv = m_tr["origin"].is_in(list(cal.inner_val)).to_numpy()
        y = m_tr["y_strict"].to_numpy()
        t = tune(x_tr[it], y[it], x_tr[iv], y[iv], m_tr["origin"].to_numpy()[iv], n_trials, 17)
        params[arm] = t.params
        res["tuning"][arm] = {
            "best_ap": t.best_ap,
            "pilot_ap": t.pilot_ap,
            "best_round": t.best_round,
            "n_trials": t.n_trials,
            "wall_s": t.wall_s,
            "n_features": len(cols),
        }
    m_ev = data["r1_act"][2]
    y_ev = m_ev["y_strict"].to_numpy()
    sc_by_seed: dict[int, dict[str, np.ndarray]] = {}
    for seed in seeds:
        sc: dict[str, np.ndarray] = {}
        for arm in F.ARMS:
            m_tr, x_tr, _, x_ev, cols = data[arm]
            y = m_tr["y_strict"].to_numpy()
            it = m_tr["origin"].is_in(list(cal.inner_train)).to_numpy()
            iv = m_tr["origin"].is_in(list(cal.inner_val)).to_numpy()
            fit = lgbm.fit_early_stop(
                x_tr[it], y[it], x_tr[iv], y[iv], seed, params[arm], m_tr["origin"].to_numpy()[iv]
            )
            b = lgbm.refit(x_tr, y, fit.best_round, seed, params[arm])
            sc[arm] = lgbm.predict_logit(b, x_ev)
            res["seeds"].setdefault(str(seed), {})[arm] = {
                "best_round": fit.best_round,
                "inner_val_ap": fit.best_ap,
            }
        sc_by_seed[seed] = sc
    # baselines on the same rows: Zvuk frequency and recency
    ix = {c: i for i, c in enumerate(data["r1_act"][4])}
    x1 = data["r1_act"][3]
    base = {
        "q0_frequency": x1[:, ix["act__n_30d"]].astype(np.float64),
        "q0_recency": -np.nan_to_num(x1[:, ix["act__recency_h"]], nan=1e9).astype(np.float64),
    }
    s17 = sc_by_seed[seeds[0]]
    df = m_ev.with_columns(
        pl.col("origin").cast(pl.Int32),
        pl.Series("s_r1", s17["r1_act"]),
        pl.Series("s_r5", s17["r5_act_sem"]),
        *[pl.Series(f"s_{k}", v) for k, v in base.items()],
        pl.Series("y", y_ev),
        pl.lit("R1").alias("target"),
    )
    cols = ["s_r1", "s_r5", *[f"s_{k}" for k in base]]
    bt = Boot(df, cols)
    pairs = [("all", c) for c in cols]
    point, reps = bt.run(pairs, n_boot, seeds[0])
    st = rel_stats(point[0], point[1], reps[:, 0], reps[:, 1])
    res["primary"] = {
        **st,
        "comparison": "Q1 (Zvuk volume) -> Q5 (+ Zvuk semantics)",
        "ap": {c: float(p) for c, p in zip(cols, point, strict=True)},
        "n": len(y_ev),
        "pos": int(y_ev.sum()),
    }
    rs = []
    for seed in seeds:
        pp = {}
        for arm, sc in sc_by_seed[seed].items():
            d2 = df.with_columns(pl.Series("s_x", sc))
            pp[arm] = Boot(d2, ["s_x"]).run([("all", "s_x")], 0)[0][0]
        rs.append(pp["r5_act_sem"] / pp["r1_act"] - 1)
    res["r_by_seed"] = {
        "seeds": list(seeds),
        "r": rs,
        "mean": float(np.mean(rs)),
        "sd": float(np.std(rs, ddof=1)) if len(rs) > 1 else None,
    }
    from csr.core.eval.descriptive import describe

    orig = m_ev["origin"].to_numpy()
    res["descriptive"] = {  # seed 17, val rows: AP, AP of a random ranking, ratio, AUC (plan 25.2.4)
        name: describe(y_ev, v, orig)
        for name, v in (
            ("r1", s17["r1_act"]),
            ("r5", s17["r5_act_sem"]),
            *[(k, x) for k, x in base.items()],
        )
    }
    res["per_origin_val_pos"] = {
        int(o): int(y_ev[m_ev["origin"].to_numpy() == o].sum()) for o in ev
    }
    if out:
        out.write_text(json.dumps(res, indent=1, default=float))
    return res


# --------------------------------------------------------------------------------------- tuned parameters and the locked test (prereg 2b)
def tune_params(paths: S.Paths, n_trials: int = 50, out: Path | None = None) -> dict:
    """The tuning of ``run_val`` (train origins only, inner-train / inner-val) saved to a file: the run stores its AP and rounds but not its parameters,
    so the locked test needs this file. Deterministic (seeded TPE, CPU LightGBM): ``tuning`` must equal the one in ``sber_val.json``."""
    cal = S.calendar()
    tr = origins(cal, ("train",))
    res: dict = {"n_trials": n_trials, "inner_train": list(cal.inner_train), "inner_val": list(cal.inner_val), "params": {}, "tuning": {}}
    for arm in F.ARMS:
        m_tr, x_tr, cols = load_arm(paths, tr, arm)
        it = m_tr["origin"].is_in(list(cal.inner_train)).to_numpy()
        iv = m_tr["origin"].is_in(list(cal.inner_val)).to_numpy()
        y = m_tr["y_strict"].to_numpy()
        t = tune(x_tr[it], y[it], x_tr[iv], y[iv], m_tr["origin"].to_numpy()[iv], n_trials, 17)
        res["params"][arm] = t.params
        res["tuning"][arm] = {"best_ap": t.best_ap, "pilot_ap": t.pilot_ap, "best_round": t.best_round, "n_trials": t.n_trials, "n_features": len(cols)}
    if out:
        out.write_text(json.dumps(res, indent=1, default=float))
    return res


def run_scored(paths: S.Paths, params_file: Path, split: str = "test", seeds: tuple[int, ...] = (17, 23, 42), n_boot: int = 1000, out: Path | None = None) -> dict:
    """R1 -> R5 on ``split`` with the parameters of ``params_file`` (no tuning): the models are retrained on the train origins exactly as in ``run_val``
    (early stop on inner-val, refit on all train rows, seed, CPU). ``split='val'`` reproduces the val result and is used as a check."""
    cal = S.calendar()
    tr, ev = origins(cal, ("train",)), origins(cal, (split,))
    params = json.loads(params_file.read_text())["params"]
    res: dict = {"split": split, "calendar": cal.name, "params_file": str(params_file), "seeds": {}}
    data = {arm: (*load_arm(paths, tr, arm), *load_arm(paths, ev, arm)) for arm in F.ARMS}
    m_ev = data["r1_act"][3]
    y_ev = m_ev["y_strict"].to_numpy()
    sc_by_seed: dict[int, dict[str, np.ndarray]] = {}
    for seed in seeds:
        sc = {}
        for arm in F.ARMS:
            m_tr, x_tr, _, _, x_ev, _ = data[arm]
            y = m_tr["y_strict"].to_numpy()
            it = m_tr["origin"].is_in(list(cal.inner_train)).to_numpy()
            iv = m_tr["origin"].is_in(list(cal.inner_val)).to_numpy()
            fit = lgbm.fit_early_stop(x_tr[it], y[it], x_tr[iv], y[iv], seed, params[arm], m_tr["origin"].to_numpy()[iv])
            sc[arm] = lgbm.predict_logit(lgbm.refit(x_tr, y, fit.best_round, seed, params[arm]), x_ev)
            res["seeds"].setdefault(str(seed), {})[arm] = {"best_round": fit.best_round, "inner_val_ap": fit.best_ap}
        sc_by_seed[seed] = sc
    ix = {c: i for i, c in enumerate(data["r1_act"][2])}
    x1 = data["r1_act"][4]
    base = {"q0_frequency": x1[:, ix["act__n_30d"]].astype(np.float64), "q0_recency": -np.nan_to_num(x1[:, ix["act__recency_h"]], nan=1e9).astype(np.float64)}
    s0 = sc_by_seed[seeds[0]]
    df = m_ev.with_columns(pl.col("origin").cast(pl.Int32), pl.Series("s_r1", s0["r1_act"]), pl.Series("s_r5", s0["r5_act_sem"]),
                           *[pl.Series(f"s_{k}", v) for k, v in base.items()], pl.Series("y", y_ev), pl.lit("R1").alias("target"))
    cols = ["s_r1", "s_r5", *[f"s_{k}" for k in base]]
    point, reps = Boot(df, cols).run([("all", c) for c in cols], n_boot, seeds[0])
    res["primary"] = {**rel_stats(point[0], point[1], reps[:, 0], reps[:, 1]), "comparison": "R1 (Zvuk volume) -> R5 (+ Zvuk semantics)",
                      "ap": {c: float(p) for c, p in zip(cols, point, strict=True)}, "n": len(y_ev), "pos": int(y_ev.sum())}
    rs = []
    for seed in seeds:
        pp = {arm: Boot(df.with_columns(pl.Series("s_x", sc)), ["s_x"]).run([("all", "s_x")], 0)[0][0] for arm, sc in sc_by_seed[seed].items()}
        rs.append(pp["r5_act_sem"] / pp["r1_act"] - 1)
    res["r_by_seed"] = {"seeds": list(seeds), "r": rs, "mean": float(np.mean(rs)), "sd": float(np.std(rs, ddof=1)) if len(rs) > 1 else None}
    from csr.core.eval.descriptive import describe

    orig = m_ev["origin"].to_numpy()
    res["descriptive"] = {name: describe(y_ev, v, orig) for name, v in (("r1", s0["r1_act"]), ("r5", s0["r5_act_sem"]), *list(base.items()))}
    res["per_origin_pos"] = {int(o): int(y_ev[orig == o].sum()) for o in ev}
    if out:
        out.write_text(json.dumps(res, indent=1, default=float))
    return res


def timed(fn, *a, **k):
    t0 = time.perf_counter()
    r = fn(*a, **k)
    return r, round(time.perf_counter() - t0, 1)
