"""Extension X1 report (prereg section 8; val first, then the test once): SASRec + head, TabM-mini on Q6, hybrid XGBoost-GPU Q6 + SASRec representation (substitution of
05/12/2026), late fusion of SASRec with LightGBM Q6, diagnostic GRU-L, all trained on tier S2 and scored on the tier-S3 rows of the split. Reference = LightGBM Q6 of the main S3
run of the split (same rows, same labels); the hybrid row is read against XGBoost-GPU Q6 of its own stage. Nothing here changes a Track Q result.

Reading rule (locked in the prereg): r = AP_arm / AP_ref - 1; "has value" = r >= delta_min (6.4%) and the 95% CI lower bound > 0; Holm over arm x outcome.
The bootstrap is the GPU one of ``core/eval/gpuboot.py`` (validated against the CPU bootstrap in ``artifacts/x4/gate_boot.json``); ``engine="cpu"`` is kept for the unit tests.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from csr.core.eval.boot import Boot, rel_stats
from csr.core.eval.multitest import holm

MAIN_VAL = "artifacts/runs/20261129-140148_a1-ladder-s3_96808d5/preds.parquet"
MAIN_TEST = "artifacts/runs/20261203-144104_a1-ladder-s3_90717d3/preds.parquet"

DELTA_MIN = 0.064
Q6, Q5, Q2 = "lightgbm_trans", "lightgbm", "lightgbm_act_tgt"
# column -> (file stem with {o} outcome and {s} seed, score column, label)
ARMS = {
    "sas_all": ("sasrec_{o}_all_s{s}", "logit", "SASRec, all domains"),
    "sas_tgt": ("sasrec_{o}_target_s{s}", "logit", "SASRec, target domain only (E1.11)"),
    "sas_shuf": ("sasrec_{o}_shuffle_s{s}", "logit", "SASRec, shuffled order (E1.6b)"),
    "tabm": ("tabm_{o}_all_s{s}", "logit", "TabM-mini on Q6"),
    "gru_l": ("gru_l_{o}_all_s{s}", "logit", "GRU-L (diagnostic)"),
    "xgb_q6": ("hybrid_sasrec_{o}_s{s}", "s_xgb_q6", "XGBoost-GPU Q6 (reference of the hybrid)"),
    "hyb_cf": ("hybrid_sasrec_{o}_s{s}", "s_hyb_cf", "XGBoost-GPU Q6 + SASRec repr. (cross-fitted)"),
    "hyb_in": ("hybrid_sasrec_{o}_s{s}", "s_hyb_in", "XGBoost-GPU Q6 + SASRec repr. (in-sample control)"),
    "fusion": ("hybrid_sasrec_{o}_s{s}", "s_fusion", "Late fusion LightGBM Q6 + SASRec"),
}
HOLM_ARMS = ("sas_all", "tabm", "hyb_cf", "fusion", "gru_l")  # the Holm family: arm x outcome vs its reference (LightGBM Q6; XGBoost-GPU Q6 for the hybrid)
XGB_REF = ("hyb_cf", "hyb_in")  # read against XGBoost-GPU Q6 (the substitution of 05/12/2026), when that column exists


def load_ref(main_preds: Path, oid: str) -> pl.DataFrame:
    return (pl.scan_parquet(main_preds).filter(pl.col("target") == oid)
            .select("user_id", pl.col("origin_day").alias("origin"), "target", pl.col("label_strict").alias("y"), "cohort", "model", "logit").collect()
            .pivot(on="model", index=["user_id", "origin", "target", "y", "cohort"], values="logit").rename({Q6: "s_q6", Q5: "s_q5", Q2: "s_q2"})
            .select("user_id", "origin", "target", "y", "cohort", "s_q6", "s_q5", "s_q2"))


def load(d: Path, main_preds: Path, oid: str, seed: int) -> pl.DataFrame:
    df = load_ref(main_preds, oid)
    n0 = df.height
    for k, (stem, col, _) in ARMS.items():
        f = d / f"preds_{stem.format(o=oid, s=seed)}.parquet"
        if not f.exists():
            continue
        if col not in pl.read_parquet_schema(f):  # e.g. a hybrid file written before the XGBoost column existed
            continue
        x = pl.read_parquet(f).select("user_id", pl.col("origin").cast(df["origin"].dtype), pl.col("y").alias("_y"), pl.col(col).alias(f"s_{k}"))
        df = df.join(x, on=["user_id", "origin"], how="left")
        assert df.height == n0, f"{k}: duplicated keys"
        assert df[f"s_{k}"].null_count() == 0, f"{k}: eval rows missing for {oid}"
        assert (df["y"] == df["_y"]).all(), f"{k}: labels differ from the LightGBM reference"
        df = df.drop("_y")
    return df


def _sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def calibration(y: np.ndarray, z: np.ndarray, bins: int = 10) -> dict:
    """ECE (equal-mass bins, probabilities = sigmoid of the logit) and slope of y on the logit (Newton, with intercept). Rows are subsampled negatives (w=0.1) in
    training for every model alike, so the intercept is shifted for all arms; the slope and the arms' ECE relative to Q6 are what is read."""
    p = _sig(z)
    o = np.argsort(p)
    ece = float(sum(len(c) / len(p) * abs(y[c].mean() - p[c].mean()) for c in np.array_split(o, bins)))
    X = np.c_[np.ones_like(z), z]
    b = np.array([0.0, 1.0])
    for _ in range(25):
        q = _sig(X @ b)
        g = X.T @ (y - q)
        H = (X * (q * (1 - q))[:, None]).T @ X + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, g)
        b = b + step
        if np.abs(step).max() < 1e-8:
            break
    return {"ece": ece, "slope": float(b[1]), "intercept": float(b[0])}


def build(d: Path, main_preds: Path, outcomes: list[str], seed: int, n_boot: int, seeds: list[int], split: str = "val", engine: str = "gpu") -> dict:
    res: dict = {"seed": seed, "n_boot": n_boot, "delta_min": DELTA_MIN, "outcomes": {}, "split": split, "engine": engine, "main_preds": str(main_preds)}
    for oid in outcomes:
        df = load(d, main_preds, oid, seed)
        arms = [k for k in ARMS if f"s_{k}" in df.columns]
        if not arms:
            continue
        cols = ["s_q6", "s_q5", "s_q2"] + [f"s_{k}" for k in arms]
        naive = df["cohort"].to_numpy() == "naive"
        if engine == "gpu":
            from csr.core.eval.gpuboot import GBoot

            bt = GBoot(df, cols, {"naive": naive})
        else:
            bt = Boot(df, cols, {"naive": naive})
        pairs = [(m, c) for m in ("all", "naive") for c in cols]
        point, reps = bt.run(pairs, n_boot, seed)
        ix = {p: i for i, p in enumerate(pairs)}

        def rel(a: str, b: str, m: str = "all") -> dict:
            return rel_stats(point[ix[(m, a)]], point[ix[(m, b)]], reps[:, ix[(m, a)]], reps[:, ix[(m, b)]])

        y = df["y"].to_numpy().astype(np.float64)
        out = {"n": df.height, "positives": int(y.sum()), "naive_positives": int(y[naive].sum()), "arms": arms,
               "ap": {c[2:]: float(point[ix[("all", c)]]) for c in cols}, "ap_naive": {c[2:]: float(point[ix[("naive", c)]]) for c in cols},
               "vs_q6": {k: rel("s_q6", f"s_{k}") for k in arms}, "vs_q6_naive": {k: rel("s_q6", f"s_{k}", "naive") for k in arms},
               "ref": {k: ("xgb_q6" if (k in XGB_REF and "xgb_q6" in arms) else "q6") for k in arms},
               "lgbm_cross_domain": rel("s_q2", "s_q5"), "lgbm_cross_domain_naive": rel("s_q2", "s_q5", "naive"),
               "calibration": {k: calibration(y, df[f"s_{k}"].to_numpy()) for k in ["q6"] + arms}}
        out["vs_ref"] = {k: (rel(f"s_{out['ref'][k]}", f"s_{k}") if out["ref"][k] != "q6" else out["vs_q6"][k]) for k in arms}  # the reading comparison of each arm
        out["vs_ref_naive"] = {k: (rel(f"s_{out['ref'][k]}", f"s_{k}", "naive") if out["ref"][k] != "q6" else out["vs_q6_naive"][k]) for k in arms}
        if "sas_tgt" in arms and "sas_all" in arms:
            out["sas_cross_domain"] = rel("s_sas_tgt", "s_sas_all")
            out["sas_cross_domain_naive"] = rel("s_sas_tgt", "s_sas_all", "naive")
        if "sas_shuf" in arms and "sas_all" in arms:
            out["sas_order"] = rel("s_sas_shuf", "s_sas_all")
        res["outcomes"][oid] = out
        del df, reps
    fam = [(o, k) for o, v in res["outcomes"].items() for k in HOLM_ARMS if k in v["vs_ref"]]
    for (o, k), q in zip(fam, holm([res["outcomes"][o]["vs_ref"][k]["p"] for o, k in fam]), strict=True) if fam else []:
        v = res["outcomes"][o]["vs_ref"][k]
        v["p_holm"] = q
        v["has_value"] = bool(v["r"] >= DELTA_MIN and v["r_lo"] > 0)
    res["holm_family_size"] = len(fam)
    res["seed_ap"] = seed_ap(d, outcomes, seeds)
    res["cost"] = cost(d)
    return res


def seed_ap(d: Path, outcomes: list[str], seeds: list[int]) -> dict:
    rows: dict = {}
    for f in sorted(d.glob("*_s*.json")):
        r = json.loads(f.read_text())
        if r.get("outcome") in outcomes and "ap_val" in r and r.get("kind") in ("sasrec", "tabm", "gru"):
            rows.setdefault((r["outcome"], r["tag"], r.get("variant", "all")), {})[r["seed"]] = r["ap_val"]
    return {"seeds": seeds, "rows": {" / ".join(k): v for k, v in rows.items()}}


def cost(d: Path) -> dict:
    """GPU-hours of the final fit + refit (official, one job at a time: concurrent=false) and of the tuning; scoring seconds on S3."""
    runs, tun = [], {}
    for f in sorted(d.glob("*_s*.json")):
        r = json.loads(f.read_text())
        if "gpu_hours" in r and "outcome" in r:
            runs.append({"run": f.stem, "gpu_hours": r["gpu_hours"], "score_s": r.get("score_s", r.get("seq_s")), "concurrent": r.get("concurrent"), "peak_gpu_gb": r.get("peak_gpu_gb"),
                         "device": r.get("device")})
    for f in sorted(d.parent.glob("x1_params_*.json")):
        if ".partial" in f.name:
            continue
        t = json.loads(f.read_text())
        tun[f.stem] = {"gpu_hours_total": t["gpu_hours_total"], "n_trials": t["n_trials"], "budget_gpu_h": t["budget_gpu_h"], "concurrent": t.get("concurrent"), "caps_hit":
                       [k for k, s in t["studies"].items() if s["cap_hit"]], "n_done": {k: s["n_done"] for k, s in t["studies"].items()},
                       "probe_ap": {k: v["inner_val_ap"] for k, v in t["probe"].items()}, "best_ap": {k: s["best_value"] for k, s in t["studies"].items()}}
    return {"runs": runs, "tuning": tun}


def _f(x: dict | None) -> str:
    if not x:
        return "n/a"
    return f"{x['r']:+.1%} [{x['r_lo']:+.1%}, {x['r_hi']:+.1%}]"


def render(res: dict) -> str:
    sp = res.get("split", "val")
    ref_run = "the core test run" if sp == "test" else "the main S3 run (`20261129-140148_a1-ladder-s3_96808d5`)"
    L = [f"# X1 on {sp}: sequence models, TabM, hybrid and late fusion vs LightGBM Q6 (seed {res['seed']}, {res['n_boot']} paired user-cluster replicates, {res.get('engine', 'gpu').upper()} bootstrap)\n",
         f"Trained on tier S2 (train origins), scored on the tier-S3 {sp} rows (same rows and labels as Q6 of {ref_run}, preds `{res.get('main_preds', '')}`). "
         "r = AP_arm / AP_reference - 1 with the 95% percentile CI of the paired user-cluster bootstrap. The reference is LightGBM Q6 for every arm except the feature-level hybrid, "
         "which is read against XGBoost-GPU Q6 of the same stage (same rows, seed and parameters; substitution of 05/12/2026). "
         f"Reading rule (prereg section 8): *has value* = r >= {res['delta_min']:.1%} and CI lower bound > 0; Holm over arm x outcome ({res['holm_family_size']} comparisons).\n",
         "## r vs the reference\n", "| Outcome | arm | AP | reference | r [95% CI] | p Holm | has value | r on the naive cohort | r vs LightGBM Q6 (descriptive) |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for oid, o in res["outcomes"].items():
        L.append(f"| {oid} | LightGBM Q6 | {o['ap']['q6']:.5f} | | reference | | | AP {o['ap_naive']['q6']:.5f} ({o['naive_positives']} positives) | |")
        for k in o["arms"]:
            v = o["vs_ref"][k]
            hv = "yes" if v.get("has_value") else ("no" if "has_value" in v else "not in the family")
            ph = f"{v['p_holm']:.3f}" if "p_holm" in v else ""
            ref = "XGBoost-GPU Q6" if o["ref"][k] == "xgb_q6" else "LightGBM Q6"
            L.append(f"| {oid} | {k} | {o['ap'][k]:.5f} | {ref} | {_f(v)} | {ph} | {hv} | {_f(o['vs_ref_naive'][k])} | {_f(o['vs_q6'][k])} |")
    L += ["", "## Cross-domain gain (E1.11) and order (E1.6b)\n", "| Outcome | LightGBM Q2 -> Q5 | SASRec target only -> all domains | same, naive cohort (LightGBM / SASRec) | SASRec shuffled -> ordered |", "| --- | --- | --- | --- | --- |"]
    for oid, o in res["outcomes"].items():
        L.append(f"| {oid} | {_f(o['lgbm_cross_domain'])} | {_f(o.get('sas_cross_domain'))} | {_f(o['lgbm_cross_domain_naive'])} / {_f(o.get('sas_cross_domain_naive'))} | {_f(o.get('sas_order'))} |")
    L += ["", "The target-only and shuffled arms were tuned for their own inputs (separate Optuna studies), so the differences above are not upper bounds.\n",
          f"## Calibration ({sp}, S3)\n", "| Outcome | arm | ECE (10 equal-mass bins) | slope of y on the logit |", "| --- | --- | --- | --- |"]
    for oid, o in res["outcomes"].items():
        for k, c in o["calibration"].items():
            L.append(f"| {oid} | {k} | {c['ece']:.5f} | {c['slope']:.3f} |")
    s = res["seed_ap"]
    if s["rows"]:
        L += ["", f"## AP by seed ({sp}, S3)\n", "| run | " + " | ".join(f"seed {k}" for k in s["seeds"]) + " |", "| --- | " + " | ".join("---" for _ in s["seeds"]) + " |"]
        for k, row in s["rows"].items():
            L.append(f"| {k} | " + " | ".join("n/a" if row.get(q) is None else f"{row[q]:.5f}" for q in s["seeds"]) + " |")
    c = res["cost"]
    L += ["", "## Cost\n", "Official cost = the final fit + refit of each run, one job at a time on the GPU (`concurrent` false). Tuning ran alone on the GPU as well (the queue is serial); its GPU-hours are the tuning cost.\n",
          "| tuning | trials per study | GPU-h used / budget | cap hit | concurrent |", "| --- | --- | --- | --- | --- |"]
    for k, t in c["tuning"].items():
        L.append(f"| {k} | {t['n_trials']} (done: {', '.join(f'{a} {b}' for a, b in t['n_done'].items())}) | {t['gpu_hours_total']} / {t['budget_gpu_h']} | {', '.join(t['caps_hit']) or 'none'} | {t['concurrent']} |")
    L += ["", "| run | GPU-h (fit + refit) | scoring s | peak GPU GB | concurrent |", "| --- | --- | --- | --- | --- |"]
    for r in c["runs"]:
        L.append(f"| {r['run']} | {r['gpu_hours']} | {r['score_s']} | {r['peak_gpu_gb']} | {r['concurrent']} |")
    L += ["", "## Deviations and limitations of X1 (the dated entries of 05/12/2026 in `docs/prereg/a1_signal.md` are the record; summarised here)\n",
          "1. **X1 is run after X4 by decision of the user (05/12/2026).** The protocol locked on 02/12 is unchanged and no X4 result was used to set an X1 choice. The tuned parameters lost with the "
          "worktree on 03/12 were re-derived from scratch with the same spaces, probe trial 0, trial-count rule, budgets (SASRec 4.5 GPU-h, TabM 3 GPU-h) and seed; the numbers of this report are those "
          "of this tuning. No budget was raised.",
          "2. **Hybrid on the GPU.** The feature-level hybrid uses XGBoost-GPU (tuned X4 Q5 parameters of the outcome, rounds re-chosen on inner-val) instead of LightGBM, so the row measures the increment of "
          "the SASRec representation against XGBoost-GPU Q6, not against LightGBM Q6. The pair XGBoost-GPU Q6 vs LightGBM Q6 is shown for the record in the descriptive column.",
          "3. **Late fusion weight.** The weight (grid 0 to 1, step 0.1) is chosen on inner-val {1213, 1220} with the inner-train models; no LightGBM Q6 fit exists on those origins and none was made, so the base of "
          "that choice is the XGBoost-GPU Q6 inner-train model, and the chosen weight is applied to the standardised logits of the existing LightGBM Q6 predictions and of SASRec.",
          "4. **Tuning parity.** SASRec is tuned with the number of trials its cost rule allows (table above), against 50 for XGBoost and TabM in X4; this is a limitation of the comparison, not corrected: "
          "the budget was not raised after seeing results.",
          "5. **Scoring in chunks and GPU bootstrap (code only).** The S3 rows are scored in slices of 400,000 rows to stay inside the memory guard; scores do not depend on the slicing. The bootstrap is the "
          "GPU reimplementation validated in `artifacts/x4/gate_boot.json` (same point estimates, CI endpoints within 10% of the CPU CI width); its replicates differ from the numpy ones by Monte-Carlo error."]
    return "\n".join(L) + "\n"
