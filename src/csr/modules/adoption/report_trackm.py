"""Track M Tier 1 report (val) and gate G2d (plan 7, 25.4): GRU / hybrid vs LightGBM Q6, E1.6b order shuffle, E1.11 cross-domain gain."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from csr.core.eval.boot import Boot, rel_stats

DELTA_MIN = 0.064
GRU_TAGS = {"gru": "GRU all domains", "gru_tgt": "GRU target domain only (E1.11)", "gru_shuf": "GRU shuffled order (E1.6b)"}


def _load(d: Path, oid: str, seed: int) -> pl.DataFrame | None:
    f = d / f"preds_lgbm_{oid}_s{seed}.parquet"
    if not f.exists():
        return None
    df = pl.read_parquet(f)
    for tag in GRU_TAGS:
        g = d / f"preds_{tag}_{oid}_s{seed}.parquet"
        if g.exists():
            x = pl.read_parquet(g).select("user_id", "origin", pl.col("logit").alias(f"s_{tag}"), pl.col("y").alias(f"y_{tag}"))
            df = df.join(x, on=["user_id", "origin"], how="left")
            assert (df.filter(pl.col(f"s_{tag}").is_not_null())["y"] == df.filter(pl.col(f"s_{tag}").is_not_null())[f"y_{tag}"]).all(), "labels differ between LightGBM and GRU rows"
            df = df.drop(f"y_{tag}")
    h = d / f"preds_hybrid_{oid}_s{seed}.parquet"
    if h.exists():
        x = pl.read_parquet(h).select("user_id", "origin", "s_hyb_cf", "s_hyb_in", "s_fusion")
        df = df.join(x, on=["user_id", "origin"], how="left")
    return df.with_columns(pl.lit(oid).alias("target"))


def build(d: Path, outcomes: list[str], seed: int, n_boot: int, split: str = "val") -> dict:
    res: dict = {"split": split, "seed": seed, "n_boot": n_boot, "delta_min": DELTA_MIN, "outcomes": {}}
    for oid in outcomes:
        df = _load(d, oid, seed)
        if df is None:
            continue
        cols = [c for c in df.columns if c.startswith("s_") and df[c].null_count() == 0]
        if "s_q6_all_tab_trans" not in cols:
            continue
        point, reps = Boot(df, cols).run([("all", c) for c in cols], n_boot, seed)
        ix = {c: i for i, c in enumerate(cols)}

        def rel(a: str, b: str) -> dict | None:
            if a not in ix or b not in ix:
                return None
            return rel_stats(point[ix[a]], point[ix[b]], reps[:, ix[a]], reps[:, ix[b]])

        q6 = "s_q6_all_tab_trans"
        out = {
            "n": df.height, "positives": int(df["y"].sum()),
            "ap": {c[2:]: float(point[ix[c]]) for c in cols},
            "vs_q6": {c[2:]: rel(q6, c) for c in cols if c not in (q6, "s_q2_act_tgt", "s_q5_all_tab")},
            "lgbm_cross_domain": rel("s_q2_act_tgt", "s_q5_all_tab"),
            "gru_cross_domain": rel("s_gru_tgt", "s_gru"),
            "gru_order": rel("s_gru_shuf", "s_gru"),
        }
        res["outcomes"][oid] = out
    res["g2d"] = g2d(res)
    tp = d / "gru_tuned_params.json"
    if tp.exists():
        t = json.loads(tp.read_text())
        res["tuning"] = {"n_trials": t["n_trials"], "budget_gpu_h": t["budget_gpu_h"], "gpu_hours_total": t["gpu_hours_total"], "device": t["device"], "torch": t["torch"],
                         "cuda": t["cuda"], "params": t["params"], "best_ap": {o: s["best_value"] for o, s in t["studies"].items()},
                         "probe_ap": {o: v["inner_val_ap"] for o, v in t["probe"].items()}, "cap_hit": {o: s["cap_hit"] for o, s in t["studies"].items()}, "n_done": {o: s["n_done"] for o, s in t["studies"].items()},
                         "caps": t.get("caps_gpu_h", {}), "gpu_h": {o: s["gpu_hours"] for o, s in t["studies"].items()}}
    return res


def _sign(x: dict | None) -> int | None:
    return None if x is None else (1 if x["r"] > 0 else -1 if x["r"] < 0 else 0)


def g2d(res: dict) -> dict:
    """G2d (plan 7): GRU or hybrid with r >= delta_min vs Q6 on val, or a cross-domain gain of the sequence family with another sign than LightGBM."""
    why, per = [], {}
    for oid, o in res["outcomes"].items():
        best = {k: v["r"] for k, v in o["vs_q6"].items() if v and k in ("gru", "hyb_cf", "hyb_in", "fusion")}
        top = max(best, key=best.get) if best else None
        a = top is not None and best[top] >= DELTA_MIN
        sg, sl = _sign(o["gru_cross_domain"]), _sign(o["lgbm_cross_domain"])
        b = sg is not None and sl is not None and sg != sl
        per[oid] = {"best_arm": top, "best_r": best.get(top), "delta_rule": bool(a), "sign_rule": bool(b), "gru_gain_sign": sg, "lgbm_gain_sign": sl}
        if a:
            why.append(f"{oid}: {top} r = {best[top]:+.1%} >= {DELTA_MIN:.1%} vs Q6")
        if b:
            why.append(f"{oid}: cross-domain gain of the GRU has sign {sg:+d}, LightGBM {sl:+d}")
    return {"per_outcome": per, "pass": bool(why), "reasons": why}


def _f(x: dict | None) -> str:
    if not x:
        return "n/a"
    return f"{x['r']:+.1%} [{x['r_lo']:+.1%}, {x['r_hi']:+.1%}]"


def render(res: dict, gpu: list[dict] | None = None) -> str:
    test = res.get("split") == "test"
    L = [f"# Track M Tier 1 on {'the LOCKED TEST (descriptive, no gate)' if test else 'val'}: GRU / hybrid vs LightGBM Q6 (seed {res['seed']}, {res['n_boot']} paired user-cluster replicates)\n"]
    if test:
        L.append("Prereg section 5: Track M is scored once on the test with the parameters tuned on val; the result is descriptive. Gate G2d was decided on val and is not re-evaluated here.\n")
    L.append("S4 = the 20% subset of users of tier S2. Same samples, labels, calendar and history slice as Track Q. r = AP_arm / AP_Q6 - 1, 95% CI.\n")
    names = {"gru": "GRU", "gru_tgt": "GRU target only", "gru_shuf": "GRU shuffled", "hyb_cf": "LGBM Q6 + GRU repr. (cross-fitted)", "hyb_in": "LGBM Q6 + GRU repr. (in-sample control)", "fusion": "Late fusion"}
    L += ["| Outcome | positives | AP Q6 | " + " | ".join(names.values()) + " |", "| --- | --- | --- | " + " | ".join("---" for _ in names) + " |"]
    for oid, o in res["outcomes"].items():
        L.append(f"| {oid} | {o['positives']} | {o['ap']['q6_all_tab_trans']:.5f} | " + " | ".join(_f(o["vs_q6"].get(k)) for k in names) + " |")
    L += ["", "## Cross-domain gain (E1.11) and order (E1.6b)\n", "| Outcome | LightGBM Q2 -> Q5 | GRU target only -> all domains | GRU shuffled -> ordered |", "| --- | --- | --- | --- |"]
    for oid, o in res["outcomes"].items():
        L.append(f"| {oid} | {_f(o['lgbm_cross_domain'])} | {_f(o['gru_cross_domain'])} | {_f(o['gru_order'])} |")
    g = res["g2d"]
    if not test:
        L += ["", f"## Gate G2d (delta_min = {res['delta_min']:.1%}): **{'passed' if g['pass'] else 'not passed'}**\n"]
        L += [f"* {w}" for w in g["reasons"]] or ["* no outcome has r >= delta_min for the GRU or a hybrid, and no cross-domain gain with a different sign from LightGBM."]
        L += ["", "| Outcome | best arm | r | delta rule | sign rule |", "| --- | --- | --- | --- | --- |"]
        for oid, p in g["per_outcome"].items():
            br = "n/a" if p["best_r"] is None else f"{p['best_r']:+.1%}"
            L.append(f"| {oid} | {p['best_arm']} | {br} | {p['delta_rule']} | {p['sign_rule']} |")
    t = res.get("tuning")
    if t:
        L += ["", f"## GRU tuning (plan 27.3): {t['n_trials']} Optuna TPE trials per outcome, {t['gpu_hours_total']} of {t['budget_gpu_h']} GPU-hours, {t['device']}, torch {t['torch']} / CUDA {t['cuda']}\n",
              "| Outcome | inner-val AP default (probe) | inner-val AP tuned | trials done | GPU-h used / cap | cap hit | tuned parameters |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for o, p in t["params"].items():
            L.append(f"| {o} | {t['probe_ap'][o]:.5f} | {t['best_ap'][o]:.5f} | {t['n_done'][o]} | {t['gpu_h'][o]:.2f} / {t['caps'].get(o, 0):.2f} | {t['cap_hit'][o]} | lr {p['lr']:.2e}, hidden {p['hidden']}, d_cell {p['d_cell']}, dropout {p['dropout']:.2f}, batch {p['batch']} |")
    if t:
        L += ["", "Only the arm `gru` was tuned; `gru_tgt` (E1.11) and `gru_shuf` (E1.6b) reuse its parameters. The cross-domain gain of the GRU family and the effect of the order are therefore upper bounds (the target-only and shuffled arms were not tuned for their own inputs). The G2d decision is not affected."]
    seeds = res.get("seed_ap")
    if seeds:
        L += ["", "## GRU AP by seed (val, S4)\n", "| Outcome | variant | " + " | ".join(f"seed {k}" for k in seeds["seeds"]) + " | AP Q6 (seed 17) |", "| --- | --- | " + " | ".join("---" for _ in seeds["seeds"]) + " | --- |"]
        for (oid, v), row in seeds["rows"].items():
            L.append(f"| {oid} | {v} | " + " | ".join("n/a" if row.get(k) is None else f"{row[k]:.5f}" for k in seeds["seeds"]) + f" | {res['outcomes'][oid]['ap']['q6_all_tab_trans']:.5f} |" if oid in res["outcomes"] else "")
    if gpu:
        L += ["", "## Cost\n", "| Run | seed | epochs | GPU-hours | peak GPU GB | torch / CUDA |", "| --- | --- | --- | --- | --- | --- |"]
        for r in gpu:
            L.append(f"| {r['outcome']} {r['tag']} | {r['seed']} | {r['best_epoch']} | {r['gpu_hours']} | {r['peak_gpu_gb']} | {r['torch']} / {r['cuda']} |")
    return "\n".join(L) + "\n"


def seed_ap(d: Path, outcomes: list[str]) -> dict | None:
    rows: dict = {}
    seeds: set[int] = set()
    for f in sorted(d.glob("gru*_*.json")):
        r = json.loads(f.read_text())
        if r.get("outcome") in outcomes and "ap_val" in r:
            rows.setdefault((r["outcome"], r["tag"]), {})[r["seed"]] = r["ap_val"]
            seeds.add(r["seed"])
    return {"seeds": sorted(seeds), "rows": rows} if len(seeds) > 1 else None


def collect_gpu(d: Path) -> list[dict]:
    runs = [json.loads(f.read_text()) for f in sorted(d.glob("gru_*.json"))]
    return [r for r in runs if "outcome" in r and "gpu_hours" in r]  # gru_tuned_params.json is not a run
