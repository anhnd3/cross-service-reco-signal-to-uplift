"""Extension X1 report (prereg section 8, val only): SASRec + head, TabM-mini on Q6, hybrid LightGBM Q6 + SASRec, diagnostic GRU-L, all trained on tier S2
and scored on the tier-S3 val rows of the ladder. Reference = LightGBM Q6 of the main S3 run (same rows, same labels). Nothing here changes a Track Q result.

Reading rule (locked in the prereg): r = AP_arm / AP_Q6 - 1; "has value" = r >= delta_min (6.4%) and the 95% CI lower bound > 0; Holm over arm x outcome.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from csr.core.eval.boot import Boot, rel_stats
from csr.core.eval.multitest import holm

DELTA_MIN = 0.064
Q6, Q5, Q2 = "lightgbm_trans", "lightgbm", "lightgbm_act_tgt"
# column -> (file stem with {o} outcome and {s} seed, score column, label)
ARMS = {
    "sas_all": ("sasrec_{o}_all_s{s}", "logit", "SASRec, all domains"),
    "sas_tgt": ("sasrec_{o}_target_s{s}", "logit", "SASRec, target domain only (E1.11)"),
    "sas_shuf": ("sasrec_{o}_shuffle_s{s}", "logit", "SASRec, shuffled order (E1.6b)"),
    "tabm": ("tabm_{o}_all_s{s}", "logit", "TabM-mini on Q6"),
    "gru_l": ("gru_l_{o}_all_s{s}", "logit", "GRU-L (diagnostic)"),
    "hyb_cf": ("hybrid_sasrec_{o}_s{s}", "s_hyb_cf", "LGBM Q6 + SASRec repr. (cross-fitted)"),
    "hyb_in": ("hybrid_sasrec_{o}_s{s}", "s_hyb_in", "LGBM Q6 + SASRec repr. (in-sample control)"),
    "fusion": ("hybrid_sasrec_{o}_s{s}", "s_fusion", "Late fusion Q6 + SASRec"),
}
HOLM_ARMS = ("sas_all", "tabm", "hyb_cf", "fusion", "gru_l")  # the Holm family: arm x outcome vs Q6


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


def build(d: Path, main_preds: Path, outcomes: list[str], seed: int, n_boot: int, seeds: list[int]) -> dict:
    res: dict = {"seed": seed, "n_boot": n_boot, "delta_min": DELTA_MIN, "outcomes": {}}
    for oid in outcomes:
        df = load(d, main_preds, oid, seed)
        arms = [k for k in ARMS if f"s_{k}" in df.columns]
        if not arms:
            continue
        cols = ["s_q6", "s_q5", "s_q2"] + [f"s_{k}" for k in arms]
        naive = df["cohort"].to_numpy() == "naive"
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
               "lgbm_cross_domain": rel("s_q2", "s_q5"), "lgbm_cross_domain_naive": rel("s_q2", "s_q5", "naive"),
               "calibration": {k: calibration(y, df[f"s_{k}"].to_numpy()) for k in ["q6"] + arms}}
        if "sas_tgt" in arms and "sas_all" in arms:
            out["sas_cross_domain"] = rel("s_sas_tgt", "s_sas_all")
            out["sas_cross_domain_naive"] = rel("s_sas_tgt", "s_sas_all", "naive")
        if "sas_shuf" in arms and "sas_all" in arms:
            out["sas_order"] = rel("s_sas_shuf", "s_sas_all")
        res["outcomes"][oid] = out
        del df, reps
    fam = [(o, k) for o, v in res["outcomes"].items() for k in HOLM_ARMS if k in v["vs_q6"]]
    for (o, k), q in zip(fam, holm([res["outcomes"][o]["vs_q6"][k]["p"] for o, k in fam]), strict=True) if fam else []:
        v = res["outcomes"][o]["vs_q6"][k]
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
    L = [f"# X1 on val: sequence models and TabM vs LightGBM Q6 (seed {res['seed']}, {res['n_boot']} paired user-cluster replicates)\n",
         "Trained on tier S2, scored on the tier-S3 val rows of the ladder (same rows and labels as Q6 of the main S3 run). r = AP_arm / AP_Q6 - 1, 95% CI. "
         f"Reading rule (prereg section 8): *has value* = r >= {res['delta_min']:.1%} and CI lower bound > 0; Holm over arm x outcome ({res['holm_family_size']} comparisons).\n",
         "## r vs LightGBM Q6\n", "| Outcome | arm | AP | r [95% CI] | p Holm | has value | r on the naive cohort |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for oid, o in res["outcomes"].items():
        L.append(f"| {oid} | LightGBM Q6 | {o['ap']['q6']:.5f} | reference | | | AP {o['ap_naive']['q6']:.5f} ({o['naive_positives']} positives) |")
        for k in o["arms"]:
            v = o["vs_q6"][k]
            hv = "yes" if v.get("has_value") else ("no" if "has_value" in v else "not in the family")
            ph = f"{v['p_holm']:.3f}" if "p_holm" in v else ""
            L.append(f"| {oid} | {k} | {o['ap'][k]:.5f} | {_f(v)} | {ph} | {hv} | {_f(o['vs_q6_naive'][k])} |")
    L += ["", "## Cross-domain gain (E1.11) and order (E1.6b)\n", "| Outcome | LightGBM Q2 -> Q5 | SASRec target only -> all domains | same, naive cohort (LightGBM / SASRec) | SASRec shuffled -> ordered |", "| --- | --- | --- | --- | --- |"]
    for oid, o in res["outcomes"].items():
        L.append(f"| {oid} | {_f(o['lgbm_cross_domain'])} | {_f(o.get('sas_cross_domain'))} | {_f(o['lgbm_cross_domain_naive'])} / {_f(o.get('sas_cross_domain_naive'))} | {_f(o.get('sas_order'))} |")
    L += ["", "The target-only and shuffled arms were tuned for their own inputs (separate Optuna studies), so the differences above are not upper bounds.\n",
          "## Calibration (val, S3)\n", "| Outcome | arm | ECE (10 equal-mass bins) | slope of y on the logit |", "| --- | --- | --- | --- |"]
    for oid, o in res["outcomes"].items():
        for k, c in o["calibration"].items():
            L.append(f"| {oid} | {k} | {c['ece']:.5f} | {c['slope']:.3f} |")
    s = res["seed_ap"]
    if s["rows"]:
        L += ["", "## AP by seed (val, S3)\n", "| run | " + " | ".join(f"seed {k}" for k in s["seeds"]) + " |", "| --- | " + " | ".join("---" for _ in s["seeds"]) + " |"]
        for k, row in s["rows"].items():
            L.append(f"| {k} | " + " | ".join("n/a" if row.get(q) is None else f"{row[q]:.5f}" for q in s["seeds"]) + " |")
    c = res["cost"]
    L += ["", "## Cost\n", "Official cost = the final fit + refit of each run, one job at a time on the GPU (`concurrent` false). Tuning ran concurrently with the CPU stream (`concurrent` true); its GPU-hours are not an official cost.\n",
          "| tuning | trials per study | GPU-h used / budget | cap hit | concurrent |", "| --- | --- | --- | --- | --- |"]
    for k, t in c["tuning"].items():
        L.append(f"| {k} | {t['n_trials']} (done: {', '.join(f'{a} {b}' for a, b in t['n_done'].items())}) | {t['gpu_hours_total']} / {t['budget_gpu_h']} | {', '.join(t['caps_hit']) or 'none'} | {t['concurrent']} |")
    L += ["", "| run | GPU-h (fit + refit) | scoring s | peak GPU GB | concurrent |", "| --- | --- | --- | --- | --- |"]
    for r in c["runs"]:
        L.append(f"| {r['run']} | {r['gpu_hours']} | {r['score_s']} | {r['peak_gpu_gb']} | {r['concurrent']} |")
    L += ["", "## Deviations and limitations of X1 (recorded here, not in the prereg file, which was frozen at the tag)\n",
          "1. **Re-tuning after a loss of the first tuned parameters (03/12/2026).** The execution worktree was deleted by an automatic clean-up on 03/12 before the tuned parameters "
          "(`x1_params_sasrec.json`, `x1_params_tabm.json`) were committed or backed up. No X1 result on val existed at that time: the four final stages (SASRec, TabM, hybrid, GRU-L) had been "
          "killed by the 10 GB memory guard while loading the S3 scoring data, so the first tuning was not informed by any X1 score. SASRec and TabM were tuned again under exactly the protocol of "
          "the implementation record (prereg section 8, commit a6feb09): same search spaces, Optuna TPE with seed 17, trial count derived once from the probe, caps proportional to the probe cost, "
          "same budgets (SASRec 4.5 GPU-h, TabM 3 GPU-h), no budget was raised. The re-derived parameters can differ from the lost ones (GPU non-determinism), so the numbers of this report "
          "are those of the second tuning.",
          "2. **Tuning parity.** SASRec got about 8 trials per study under the cost rule (about 30 minutes per trial), against 50 trials for LightGBM and for TabM. This is a limitation of the "
          "comparison, not corrected: the budget was not raised after seeing results. The number of trials actually done per study is in the tuning table above.",
          "3. **Scoring in chunks (code only).** The S3 rows are scored in slices of 400,000 rows (token files reopened per slice) to stay inside the memory guard. Scores do not depend on the slicing."]
    return "\n".join(L) + "\n"
