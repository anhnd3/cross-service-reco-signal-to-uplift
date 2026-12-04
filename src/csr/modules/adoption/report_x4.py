"""X4 (val only): reference loading, GPU bootstrap gate, futility check, ensemble and report. See docs/prereg/a1_x4_learners.md and a1_x4_amendment_1.md.

Every comparison is against LightGBM of the main val run (``MAIN_PREDS``, no retraining), on exactly the same (user, origin) rows (hard assertion).
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from csr.core.eval.boot import rel_stats
from csr.core.eval.gpuboot import GBoot, check_gate, gpu_macro_ap, require_cuda
from csr.core.eval.multitest import holm
from csr.core.models import lgbm

MAIN_PREDS = Path("artifacts/runs/20261129-140148_a1-ladder-s3_96808d5/preds.parquet")
LGBM = {"q2": "lightgbm_act_tgt", "q5": "lightgbm"}
OUTCOMES = ("A1", "B1", "B2")
P1 = ("tabm", "xgb")
ARMS = ("tabm", "xgb", "realmlp", "tabicl")  # the ensemble members and the arms of the r_L family
LABEL = {"tabm": "TabM", "xgb": "XGBoost (GPU)", "realmlp": "RealMLP", "tabicl": "TabICLv2", "ensemble": "Ensemble (z-score weighted)", "ensemble_rank": "Ensemble (rank average)",
         "xgbvar_cohort": "XGB per-cohort", "xgbvar_rankmap": "XGB rank:map", "xgbvar_focal": "XGB focal-weighted", "xgbvar_kmeans": "XGB + k-means features"}
VARIANTS = ("xgbvar_cohort", "xgbvar_rankmap", "xgbvar_focal", "xgbvar_kmeans")
DELTA_MIN = 0.064


def load_reference(preds: Path, oid: str) -> pl.DataFrame:
    df = (pl.scan_parquet(preds).filter((pl.col("target") == oid) & pl.col("model").is_in(list(LGBM.values())))
          .select("user_id", pl.col("origin_day").alias("origin"), "target", pl.col("label_strict").alias("y"), "cohort", "model", "logit").collect()
          .pivot(on="model", index=["user_id", "origin", "target", "y", "cohort"], values="logit").rename({LGBM["q2"]: "s_lgbm_q2", LGBM["q5"]: "s_lgbm_q5"}))
    return df.select("user_id", "origin", "target", "y", "cohort", "s_lgbm_q2", "s_lgbm_q5")


def pred_path(out: Path, arm: str, fs: str, oid: str, seed: int) -> Path:
    return out / "preds" / f"{arm}_{fs}_{oid}_s{seed}.parquet"


def attach(df: pl.DataFrame, f: Path, col: str) -> pl.DataFrame:
    """Join one arm's scores onto the reference rows. Hard assertion: same key set, no duplicates, same labels."""
    x = pl.read_parquet(f).select("user_id", pl.col("origin").cast(df["origin"].dtype), pl.col("y").alias("_y"), pl.col("logit").alias(col))
    assert x.height == df.height, f"{f.name}: {x.height} rows, reference {df.height}"
    assert x.select(pl.struct("user_id", "origin").n_unique()).item() == x.height, f"{f.name}: duplicated keys"
    n0 = df.height
    df = df.join(x, on=["user_id", "origin"], how="left")
    assert df.height == n0 and df[col].null_count() == 0, f"{f.name}: key set differs from the LightGBM reference"
    assert (df["y"].cast(pl.Int64) == df["_y"].cast(pl.Int64)).all(), f"{f.name}: labels differ from the reference"
    return df.drop("_y")


# ------------------------------------------------------------------------------------------------ stage 0: the bootstrap gate
def run_gate(preds: Path, metrics_json: Path, out_json: Path, n_boot: int = 1000) -> dict:
    require_cuda()
    t0 = time.perf_counter()
    cpu = json.loads(metrics_json.read_text())["outcomes"]["A1"]["effects"]["steps"]["primary"]
    assert cpu["arm_a"] == "q2_act_tgt" and cpu["arm_b"] == "q5_all_tab"
    df = load_reference(preds, "A1")
    res = check_gate(df, "s_lgbm_q2", "s_lgbm_q5", cpu, n_boot=n_boot)
    res.update({"what": "val A1 Q2 -> Q5, CPU bootstrap of the main run vs the torch GPU bootstrap", "preds": str(preds), "n_rows": df.height, "wall_s": round(time.perf_counter() - t0, 1)})
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1))
    return res


# ------------------------------------------------------------------------------------------------ futility (amendment 1, b)
def futility(out_dir: Path, preds: Path = MAIN_PREDS, outcomes=OUTCOMES) -> dict:
    """c_L = AP_Q5(L) / AP_Q5(LGBM) - 1 at the point estimate (seed 17, val) for the P1 arms (TabM, XGBoost) on every outcome."""
    c, ap, avail = {}, {}, []
    for oid in outcomes:
        ref = load_reference(preds, oid)
        y, org = ref["y"].to_numpy(), ref["origin"].to_numpy()
        ap.setdefault("lgbm_q5", {})[oid] = float(lgbm.macro_ap(y, ref["s_lgbm_q5"].to_numpy(), org))
        for arm in P1:
            f = pred_path(out_dir, arm, "q5", oid, 17)
            if not all(pred_path(out_dir, arm, "q5", o, 17).exists() for o in outcomes):
                continue
            d = attach(ref.select("user_id", "origin", "target", "y", "cohort", "s_lgbm_q5"), f, "s_arm")
            ap.setdefault(arm, {})[oid] = float(lgbm.macro_ap(y, d["s_arm"].to_numpy(), org))
            c.setdefault(arm, {})[oid] = ap[arm][oid] / ap["lgbm_q5"][oid] - 1
    avail = sorted(c)
    res = {"time": time.strftime("%F %T"), "rule": "amendment 1 (b)", "arms_available": avail, "c_L": c, "ap_q5": ap}
    if not avail:
        res.update({"branch": "UNDETERMINED", "reason": "no P1 arm has complete Q5 seed-17 val scores"})
        return res
    any_nonneg = any(v >= 0 for a in c.values() for v in a.values())
    stop = not any_nonneg
    res["branch"] = "STOP" if stop else "CONTINUE"
    res["reason"] = ("no P1 arm has c_L >= 0 on any outcome" if stop else "at least one P1 arm has c_L >= 0 on some outcome") + f"; best c_L = {max(v for a in c.values() for v in a.values()):+.4f}"
    below = lambda arm: arm in c and c[arm].get("A1", 0.0) < -0.10  # prereg section 6 early stop: more than 10% below LightGBM Q5 on A1
    res["early_stop_10pct"] = {"tabm_below": below("tabm"), "xgb_below": below("xgb")}
    res["run_realmlp"] = (not stop) and not below("tabm")
    res["run_variants"] = (not stop) and not below("xgb")
    res["run_tabicl"] = not stop
    res["run_x1_rest"] = not stop
    return res


# ------------------------------------------------------------------------------------------------ ensemble
def _z_by_origin(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    return df.with_columns([((pl.col(c) - pl.col(c).mean().over("origin")) / (pl.col(c).std().over("origin") + 1e-12)).alias(c) for c in cols])


def _rank_by_origin(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    return df.with_columns([(pl.col(c).rank("average").over("origin") / pl.len().over("origin")).alias(c) for c in cols])


def simplex(k: int, step: int = 10):
    """All weight vectors of k members with weights in multiples of 1/step that sum to 1."""
    for c in itertools.product(range(step + 1), repeat=k - 1):
        if sum(c) <= step:
            yield np.array([*c, step - sum(c)]) / step


def ensemble(out_dir: Path, outcomes=OUTCOMES, fsets=("q2", "q5"), seeds=(17, 23, 42), arms=ARMS, log=print) -> dict:
    """Weights on the inner-val scores of the members (fitted on inner-train); fixed for val. Members = arms with inner-val and seed-17 val scores for the cell."""
    require_cuda()
    info: dict = {}
    for oid in outcomes:
        for fs in fsets:
            mem = [a for a in arms if (out_dir / "iv" / f"{a}_{fs}_{oid}.parquet").exists() and pred_path(out_dir, a, fs, oid, 17).exists()]
            if len(mem) < 2:
                log(f"ensemble {oid} {fs}: fewer than 2 members ({mem}), skipped")
                info[f"{oid}/{fs}"] = {"members": mem, "skipped": True}
                continue
            iv = pl.read_parquet(out_dir / "iv" / f"{mem[0]}_{fs}_{oid}.parquet").rename({"logit": f"s_{mem[0]}"})
            for a in mem[1:]:
                x = pl.read_parquet(out_dir / "iv" / f"{a}_{fs}_{oid}.parquet").select("user_id", "origin", pl.col("logit").alias(f"s_{a}"))
                iv = iv.join(x, on=["user_id", "origin"], how="left")
                assert iv[f"s_{a}"].null_count() == 0
            cols = [f"s_{a}" for a in mem]
            ivz = _z_by_origin(iv, cols)
            y, org = iv["y"].to_numpy(), iv["origin"].to_numpy()
            best, bw, grid_n = -1.0, None, 0
            for w in simplex(len(mem)):
                ap = gpu_macro_ap(y, ivz.select(cols).to_numpy() @ w, org)
                grid_n += 1
                if ap > best:
                    best, bw = ap, w
            info[f"{oid}/{fs}"] = {"members": mem, "weights": dict(zip(mem, map(float, bw), strict=True)), "inner_val_ap": float(best), "grid_points": grid_n, "weights_chosen_on": "inner-val {1213,1220}"}
            log(f"ensemble {oid} {fs}: members {mem}, weights {info[f'{oid}/{fs}']['weights']}")
            for seed in seeds:
                if not all(pred_path(out_dir, a, fs, oid, seed).exists() for a in mem):
                    continue
                v = pl.read_parquet(pred_path(out_dir, mem[0], fs, oid, seed)).rename({"logit": f"s_{mem[0]}"})
                for a in mem[1:]:
                    x = pl.read_parquet(pred_path(out_dir, a, fs, oid, seed)).select("user_id", "origin", pl.col("logit").alias(f"s_{a}"))
                    v = v.join(x, on=["user_id", "origin"], how="left")
                    assert v[f"s_{a}"].null_count() == 0
                vz, vr = _z_by_origin(v, cols), _rank_by_origin(v, cols)
                for name, frame, w in (("ensemble", vz, bw), ("ensemble_rank", vr, np.full(len(mem), 1 / len(mem)))):
                    s = frame.select(cols).to_numpy() @ w
                    p = pred_path(out_dir, name, fs, oid, seed)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    v.select("user_id", "origin", "y").with_columns(pl.Series("logit", s)).write_parquet(p)
    (out_dir / "ensemble.json").write_text(json.dumps(info, indent=1))
    return info


# ------------------------------------------------------------------------------------------------ report
def _sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def calibration(y: np.ndarray, z: np.ndarray, bins: int = 10) -> dict:
    from csr.modules.adoption.report_x1 import calibration as cal

    return cal(y, z, bins)


def available(out_dir: Path, outcomes=OUTCOMES) -> dict:
    """Arms with seed-17 val scores for every outcome (and both feature sets for the r_L family)."""
    r, c2 = [], []
    for a in (*ARMS, "ensemble", "ensemble_rank"):
        if all(pred_path(out_dir, a, "q5", o, 17).exists() for o in outcomes):
            c2.append(a)
            if all(pred_path(out_dir, a, "q2", o, 17).exists() for o in outcomes):
                r.append(a)
    v = [a for a in VARIANTS if all((out_dir / "preds" / f"{a}_q5_{o}_s17.parquet").exists() for o in outcomes)]
    return {"r": r, "c": c2 + v}


def build(out_dir: Path, preds: Path, outcomes=OUTCOMES, n_boot: int = 1000, seed: int = 17) -> dict:
    require_cuda()
    av = available(out_dir, outcomes)
    res: dict = {"n_boot": n_boot, "gpu_seed": seed, "arms_r": av["r"], "arms_c": av["c"], "outcomes": {}}
    for oid in outcomes:
        df = load_reference(preds, oid)
        cols = {"lgbm_q2": "s_lgbm_q2", "lgbm_q5": "s_lgbm_q5"}
        for a in av["c"]:
            for fs in ("q2", "q5"):
                if fs == "q2" and a not in av["r"]:
                    continue
                df = attach(df, pred_path(out_dir, a, fs, oid, 17), f"s_{a}_{fs}")
                cols[f"{a}_{fs}"] = f"s_{a}_{fs}"
        naive = df["cohort"].to_numpy() == "naive"
        bt = GBoot(df, list(cols.values()), {"naive": naive})
        pairs = [(m, c) for m in ("all", "naive") for c in cols.values()]
        point, reps = bt.run(pairs, n_boot, seed)
        ix = {p: i for i, p in enumerate(pairs)}

        def rel(a: str, b: str, m: str = "all") -> dict:
            ia, ib = ix[(m, cols[a])], ix[(m, cols[b])]
            return rel_stats(point[ia], point[ib], reps[:, ia], reps[:, ib])

        def r_rep(arm: str, m: str):
            ia, ib = ix[(m, cols[f"{arm}_q2"])], ix[(m, cols[f"{arm}_q5"])]
            return point[ib] / point[ia] - 1, reps[:, ib] / reps[:, ia] - 1

        y = df["y"].to_numpy().astype(np.float64)
        o = {"n": df.height, "positives": int(y.sum()), "naive_positives": int(y[naive].sum()), "ap": {k: float(point[ix[("all", c)]]) for k, c in cols.items()},
             "ap_naive": {k: float(point[ix[("naive", c)]]) for k, c in cols.items()}, "r_lgbm": rel("lgbm_q2", "lgbm_q5"), "r_lgbm_naive": rel("lgbm_q2", "lgbm_q5", "naive"), "r": {}, "r_naive": {},
             "r_minus_lgbm": {}, "c": {}, "c_naive": {}, "calibration": {}}
        i2, i5 = ix[("all", cols["lgbm_q2"])], ix[("all", cols["lgbm_q5"])]
        r0, rv = point[i5] / point[i2] - 1, reps[:, i5] / reps[:, i2] - 1
        for a in av["r"]:
            o["r"][a], o["r_naive"][a] = rel(f"{a}_q2", f"{a}_q5"), rel(f"{a}_q2", f"{a}_q5", "naive")
            ra, rva = r_rep(a, "all")
            d = rva - rv
            o["r_minus_lgbm"][a] = {"diff_pp": float((ra - r0) * 100), "lo_pp": float(np.nanpercentile(d, 2.5) * 100), "hi_pp": float(np.nanpercentile(d, 97.5) * 100)}
        for a in av["c"]:
            o["c"][a], o["c_naive"][a] = rel("lgbm_q5", f"{a}_q5"), rel("lgbm_q5", f"{a}_q5", "naive")
        for a in ("xgb", "tabm", "realmlp"):
            if a in av["c"]:
                o["calibration"][a] = calibration(y, df[cols[f"{a}_q5"]].to_numpy())
        o["calibration"]["lgbm"] = calibration(y, df["s_lgbm_q5"].to_numpy())
        res["outcomes"][oid] = o
        del df, reps, bt
    for key, fam in (("r", [(o, a) for o in res["outcomes"] for a in av["r"] if a != "ensemble_rank"]), ("c", [(o, a) for o in res["outcomes"] for a in av["c"] if a != "ensemble_rank"])):
        if not fam:
            continue
        adj = holm([res["outcomes"][o][key][a]["p"] for o, a in fam])
        for (o, a), q in zip(fam, adj, strict=True):
            v = res["outcomes"][o][key][a]
            v["p_holm"] = q
            if key == "c":
                v["better_than_lgbm"] = bool(v["r"] >= DELTA_MIN and v["r_lo"] > 0)
    res["holm_family_size"] = {"r": sum(1 for _ in [(o, a) for o in res["outcomes"] for a in av["r"] if a != "ensemble_rank"]), "c": sum(1 for _ in [(o, a) for o in res["outcomes"] for a in av["c"] if a != "ensemble_rank"])}
    return res


def _f(x: dict | None) -> str:
    return "n/a" if not x else f"{x['r']:+.1%} [{x['r_lo']:+.1%}, {x['r_hi']:+.1%}]"


def collect_runs(out_dir: Path) -> list[dict]:
    return [json.loads(f.read_text()) for f in sorted((out_dir / "runs").glob("*.json"))] if (out_dir / "runs").exists() else []


def render(res: dict, out_dir: Path) -> str:
    g = json.loads((out_dir / "gate_boot.json").read_text()) if (out_dir / "gate_boot.json").exists() else None
    fu = json.loads((out_dir / "futility.json").read_text()) if (out_dir / "futility.json").exists() else None
    L = ["# X4 on val: non-sequential learner classes (seed 17 headline, GPU only)\n",
         f"Prereg: `docs/prereg/a1_x4_learners.md` (tag `a1-x4-prereg`) and `docs/prereg/a1_x4_amendment_1.md`. Val origins 1235, 1242, 1249, tier S3 (all users); training on tier S2. Reference = LightGBM of the "
         f"main val run `{MAIN_PREDS.parent.name}` (no retraining, same rows asserted). {res['n_boot']} paired user-cluster replicates on the GPU (torch, seed {res['gpu_seed']}); r_L = AP_Q5 / AP_Q2 - 1 "
         "(reading 1, robustness of the gain), c_L = AP_Q5(L) / AP_Q5(LGBM) - 1 (reading 2, ceiling). The two readings are never merged; no claim is stated from a CI that contains 0.\n"]
    L += ["## Bootstrap validation gate\n"]
    if g:
        L += [f"Result: **{'PASS' if g['pass'] else 'FAIL'}**. CPU reference r = {g['cpu']['r']:+.6f} [{g['cpu']['r_lo']:+.6f}, {g['cpu']['r_hi']:+.6f}] (width {g['cpu_width']:.6f}); GPU seed {g['headline_seed']}: "
              f"point relative difference {g['point_rel_diff']:.2e}, endpoint differences {g['seeds'][str(g['headline_seed'])]['lo_diff_in_widths']:+.3f} / {g['seeds'][str(g['headline_seed'])]['hi_diff_in_widths']:+.3f} CI widths "
              f"(tolerance {g['tolerance_widths']}). Spread over {len(g['seeds'])} GPU seeds: lower endpoint range {g['spread']['r_lo_range_in_widths']:.3f} widths, upper {g['spread']['r_hi_range_in_widths']:.3f} widths.\n"]
    if fu:
        L += ["## Futility check (amendment 1, b)\n", f"Branch taken: **{fu['branch']}** ({fu.get('reason', '')}).\n", "| P1 arm | " + " | ".join(f"c_L {o}" for o in OUTCOMES) + " |", "| --- | --- | --- | --- |"]
        for a, v in fu.get("c_L", {}).items():
            L.append(f"| {LABEL[a]} | " + " | ".join(f"{v[o]:+.2%}" if o in v else "n/a" for o in OUTCOMES) + " |")
        L += ["", f"Run flags: RealMLP {fu.get('run_realmlp')}, TabICLv2 {fu.get('run_tabicl')}, XGBoost variants {fu.get('run_variants')}, remaining X1 {fu.get('run_x1_rest')}; 10%-below early stop on A1: {fu.get('early_stop_10pct')}.\n"]
    L += ["## Reading 1: r_L (Q2 -> Q5), per arm\n", f"Holm family: {res['holm_family_size']['r']} tests (arm x outcome, arms that ran). `r_L - r_LGBM` is descriptive and outside Holm.\n",
          "| Outcome | arm | AP Q2 | AP Q5 | r_L [95% CI] | p Holm | r_L - r_LGBM (pp) [CI] | r_L naive cohort |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for oid, o in res["outcomes"].items():
        L.append(f"| {oid} | LightGBM (locked, main run) | {o['ap']['lgbm_q2']:.5f} | {o['ap']['lgbm_q5']:.5f} | {_f(o['r_lgbm'])} | | reference | {_f(o['r_lgbm_naive'])} |")
        for a in res["arms_r"]:
            m = o["r_minus_lgbm"][a]
            ph = f"{o['r'][a]['p_holm']:.3f}" if "p_holm" in o["r"][a] else "(alternative, not in family)"
            L.append(f"| {oid} | {LABEL[a]} | {o['ap'][a + '_q2']:.5f} | {o['ap'][a + '_q5']:.5f} | {_f(o['r'][a])} | {ph} | {m['diff_pp']:+.2f} [{m['lo_pp']:+.2f}, {m['hi_pp']:+.2f}] | {_f(o['r_naive'][a])} |")
    L += ["", "p is floored at 1/1000 before Holm (1000 replicates); 0.009 = floor x 9 (the family size), so a Holm p of 0.009 means \"at the floor\", not an estimated value.", "", "## Reading 2: c_L = AP_Q5(L) / AP_Q5(LGBM) - 1\n", f"Holm family: {res['holm_family_size']['c']} tests (arm and variant x outcome, those that ran). \"Better than LightGBM\" needs c_L >= {DELTA_MIN:.1%} and CI lower bound > 0.\n",
          "| Outcome | arm | AP Q5 | c_L [95% CI] | p Holm | better than LGBM | c_L naive cohort |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for oid, o in res["outcomes"].items():
        for a in res["arms_c"]:
            v = o["c"][a]
            ph = f"{v['p_holm']:.3f}" if "p_holm" in v else "(alternative, not in family)"
            L.append(f"| {oid} | {LABEL[a]} | {o['ap'][a + '_q5']:.5f} | {_f(v)} | {ph} | {'yes' if v.get('better_than_lgbm') else 'no'} | {_f(o['c_naive'][a])} |")
    L += ["", "p is floored at 1/1000 before Holm (1000 replicates); 0.009 = floor x 9 (the family size), so a Holm p of 0.009 means \"at the floor\", not an estimated value.", "", "## Calibration (val, Q5 scores)\n", "| Outcome | arm | ECE (10 equal-mass bins) | slope of y on the logit |", "| --- | --- | --- | --- |"]
    for oid, o in res["outcomes"].items():
        for a, c in o["calibration"].items():
            L.append(f"| {oid} | {a} | {c['ece']:.5f} | {c['slope']:.3f} |")
    runs = collect_runs(out_dir)
    seed_ap: dict = {}
    for r in runs:
        if r.get("ap_val") is not None:
            seed_ap.setdefault((r["arm"], r["fs"], r["outcome"]), {})[r["seed"]] = r["ap_val"]
    if seed_ap:
        L += ["", "## AP by seed (val, S3; seeds 23 and 42 are compared with the LightGBM seed 17 and are descriptive only)\n", "| arm | feature set | outcome | seed 17 | seed 23 | seed 42 |", "| --- | --- | --- | --- | --- | --- |"]
        for (a, fs, oid), row in sorted(seed_ap.items()):
            L.append(f"| {a} | {fs} | {oid} | " + " | ".join(f"{row[s]:.5f}" if s in row else "n/a" for s in (17, 23, 42)) + " |")
    L += ["", "## Cost\n", "| arm | study | trials done (of 50) | cap 0.5 GPU-h hit | GPU-h | best inner-val AP |", "| --- | --- | --- | --- | --- | --- |"]
    for f in sorted((out_dir / "params").glob("*.json")) if (out_dir / "params").exists() else []:
        t = json.loads(f.read_text())
        for k, s in t.get("studies", {}).items():
            if "n_done" in s:
                L.append(f"| {t['arm']} | {k} | {s['n_done']} | {s['cap_hit']} | {s['gpu_hours']} | {s['best_value']:.5f} |")
    gi = out_dir / "params" / "tabicl_grid.json"
    if gi.exists():
        t = json.loads(gi.read_text())
        L += ["", f"TabICLv2 grid (context x n_estimators on a 25% user sample of inner-val): {t.get('gpu_hours_total')} GPU-h in total; chosen: " + "; ".join(f"{k}: {v['best']}" for k, v in t["studies"].items()) + "."]
    cap = out_dir / "tabicl_cap.json"
    if cap.exists():
        L += ["", f"TabICLv2 cap: {json.loads(cap.read_text())}."]
    L += ["", "Scoring rows/s, VRAM peak and mean GPU util are measured once per cell (arm x feature set x outcome): the three seeds are fitted and scored together in one monitored block, so these three columns are shared by seeds 17/23/42 of a cell (rows/s counts rows scored across the three seeds). GPU-h (fit + refit) is per seed.", "",
          "| run | GPU-h (fit + refit), per seed | scoring rows/s, per cell, shared by seeds | VRAM peak MiB, per cell, shared by seeds | mean GPU util %, per cell, shared by seeds | device |", "| --- | --- | --- | --- | --- | --- |"]
    for r in runs:
        L.append(f"| {r['arm']} {r['fs']} {r['outcome']} s{r['seed']} | {r['gpu_hours']} | {r.get('rows_per_s')} | {r.get('vram_peak_mib')} | {r.get('gpu_util_mean_pct')} | {r.get('device')} |")
    L += ["", "## Scorer proposed for article 2\n"]
    a1 = res["outcomes"].get("A1")
    if a1:
        cand = {a: v for a, v in a1["c"].items() if v.get("better_than_lgbm")}
        if cand:
            best = max(cand, key=lambda a: a1["c"][a]["r"])
            L.append(f"Rule: the arm with the largest c_L on A1 that is better than LightGBM (c_L >= {DELTA_MIN:.1%}, CI lower bound > 0). Proposed: **{LABEL[best]}** (c_L {_f(a1['c'][best])} on A1).")
        else:
            L.append("Rule: the arm with the largest c_L on A1 that is better than LightGBM (c_L >= 6.4%, CI lower bound > 0). No arm qualifies: **LightGBM Q5 stays the scorer of article 2**.")
    L += ["", "## Review notes\n",
          "- (a) The ensemble weights were chosen on the same inner-val origins {1213, 1220} on which the members were tuned. This favours the member that fits inner-val best (on A1 the TabM weight is 1.0 although XGBoost is better on val). Descriptive only; no conclusion depends on it.",
          "- (b) On A1 the z-score ensemble equals TabM, so the Holm families count that test twice (conservative).",
          "- (c) TabM seed spread on A1 Q5 is about 5% (see the AP by seed table); seed 17 is the headline, per the prereg.",
          "- (d) Section 8 (gap origin 1256) is deferred, so X4 has no confirmatory holdout.", "", "## Not run and deferred\n", "- Section 8 (gap origin 1256): **deferred**, not dropped (it needs a CPU LightGBM retraining that the user postponed; amendment 1, a). Origin 1256 and the test origins were not read.",
          "- Arms skipped by the futility rule or the early-stop rule are listed in the futility section above; they are removed from the Holm families.",
          "- Ensemble members exclude LightGBM and CatBoost (no inner-val predictions exist); the GBDT class in the ensemble is XGBoost-GPU.", ""]
    return "\n".join(L)
