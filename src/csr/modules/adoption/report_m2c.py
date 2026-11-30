"""M2c aggregation: LR and CatBoost against LightGBM (G2c) and the E1.2 / E1.3 transfer matrix, all on val.

Model comparisons are paired user-cluster bootstraps of r = AP_other / AP_lightgbm - 1 on the same rows (joined from the exported preds).
G2c (plan 10): LightGBM must lie within +-delta_min of CatBoost on val, or be worse and the fact be recorded; the Track Q model never changes.
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from csr.core.eval.boot import Boot, rel_stats
from csr.core.eval.multitest import holm
from csr.modules.adoption.report_m2b import classify

SRC = {"A1": ("marketplace", "offers"), "B1": ("retail", "offers"), "B2": ("retail", "marketplace")}


def _latest(root: Path, pattern: str, need: str | None = None) -> Path | None:
    for d in sorted((root / "artifacts" / "runs").glob(pattern), reverse=True):
        if (d / "metrics.json").exists() and (
            need is None or need in (d / "metrics.json").read_text()
        ):
            return d
    return None


def load_scores(runs: dict[str, Path], models: dict[str, str]) -> pl.DataFrame:
    """Join the exported logits of several runs on (target, origin_day, user_id); ``models`` maps a column name to a model name."""
    base = None
    for run, d in runs.items():
        pr = pl.read_parquet(
            d / "preds.parquet",
            columns=["user_id", "target", "origin_day", "model", "logit", "label_strict"],
        )
        for col, mname in models.items():
            if not col.startswith(run + ":"):
                continue
            s = pr.filter(pl.col("model") == mname).select(
                "user_id",
                "target",
                "origin_day",
                pl.col("logit").alias(col.split(":", 1)[1]),
                pl.col("label_strict").alias("y"),
            )
            base = (
                s
                if base is None
                else base.join(s.drop("y"), on=["user_id", "target", "origin_day"], how="inner")
            )
    return base.rename({"origin_day": "origin"})


def compare(
    root: Path, delta_min: float, n_boot: int = 1000, seed: int = 17, tier: str = "S3"
) -> dict:
    t = tier.lower()
    main = _latest(root, f"*a1-ladder-{t}*", "strata_primary")
    lr = _latest(root, f"*a1-lr-{t}*")
    cb = _latest(root, f"*a1-catboost-{t}*")
    out: dict = {
        "runs": {
            "lightgbm": main.name if main else None,
            "lr": lr.name if lr else None,
            "catboost": cb.name if cb else None,
        },
        "delta_min": delta_min,
        "outcomes": {},
    }
    runs = {k: v for k, v in (("lgbm", main), ("lr", lr), ("cb", cb)) if v is not None}
    models = {"lgbm:lgbm_q2": "lightgbm_act_tgt", "lgbm:lgbm_q5": "lightgbm"}
    if lr:
        models |= {"lr:lr_q2": "lr_q2_act_tgt", "lr:lr_q5": "lr_q5_all_tab"}
    if cb:
        models |= {"cb:cb_q2": "catboost_q2_act_tgt", "cb:cb_q5": "catboost_q5_all_tab"}
    df = load_scores(runs, models)
    cols = [c.split(":", 1)[1] for c in models]
    for oid in ("A1", "B1", "B2"):
        d = df.filter(pl.col("target") == oid)
        bt = Boot(d, cols)
        pairs = [("all", c) for c in cols]
        point, reps = bt.run(pairs, n_boot, seed)
        ix = {c: i for i, (_, c) in enumerate(pairs)}

        def cmp(a: str, b: str) -> dict:
            return rel_stats(point[ix[a]], point[ix[b]], reps[:, ix[a]], reps[:, ix[b]])

        o: dict = {"ap": {c: float(point[ix[c]]) for c in cols}, "vs_lightgbm": {}, "gain": {}}
        for m in ("lr", "cb"):
            for q in ("q2", "q5"):
                if f"{m}_{q}" in ix:
                    o["vs_lightgbm"][f"{m}_{q}"] = cmp(f"lgbm_{q}", f"{m}_{q}")
        for m in ("lgbm", "lr", "cb"):
            if f"{m}_q5" in ix:
                st = cmp(f"{m}_q2", f"{m}_q5")
                o["gain"][m] = {
                    **st,
                    **classify(st["r"], st["r_lo"], st["r_hi"], st["r_lo90"], st["r_hi90"]),
                }
        if "cb_q5" in o["vs_lightgbm"]:
            r = o["vs_lightgbm"]["cb_q5"]["r"]
            o["g2c"] = {
                "r_catboost_vs_lightgbm": r,
                "lightgbm_within_delta_min_or_better": r <= delta_min,
                "note": "LightGBM within delta_min or better"
                if r <= delta_min
                else "LightGBM worse than CatBoost by more than delta_min: recorded; Track Q model unchanged",
            }
        out["outcomes"][oid] = o
    return out


def transfer(root: Path, tier: str = "S3") -> dict | None:
    d = _latest(root, f"*a1-ladder-{tier.lower()}*", "transfer_add_")
    if d is None:
        return None
    m = json.loads((d / "metrics.json").read_text())
    res: dict = {"run": d.name, "cells": {}}
    for oid, o in m["outcomes"].items():
        for name, st in o["effects"]["steps"].items():
            if name.startswith("transfer_"):
                kind, dom = name.split("_")[1], name.split("_", 2)[2]
                cl = classify(st["r"], st["r_lo"], st["r_hi"], st["r_lo90"], st["r_hi90"])
                # negative transfer: adding a source lowers AP (add: CI < 0) or removing it raises AP (loo: CI > 0)
                neg = st["r_hi"] < 0 if kind == "add" else st["r_lo"] > 0
                res["cells"][f"{oid}|{kind}|{dom}"] = {**st, **cl, "negative_transfer": bool(neg)}
    keys = list(res["cells"])
    for task in ("A", "B"):
        ks = [k for k in keys if k[0] == task]
        if ks:
            for k, q in zip(ks, holm([res["cells"][k]["p"] for k in ks]), strict=True):
                res["cells"][k]["p_holm"] = q
    return res


def render(cmpd: dict, tr: dict | None, lr_info: dict | None = None) -> str:
    pct = lambda x: f"{100 * x:+.1f}%"
    L = [
        "# M2c report: tabular alternatives and transfer matrix (val)",
        "",
        f"All numbers are on val. delta_min = {pct(cmpd['delta_min'])} (seeds_S3, plan 22.4). Runs: {cmpd['runs']}.",
        "",
        "## 1. Models on the same rows (tier S3, seed 17, w = 0.1)",
        "",
        "| Outcome | AP Q2 LGBM | AP Q5 LGBM | AP Q2 LR | AP Q5 LR | AP Q2 CatBoost | AP Q5 CatBoost |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for oid, o in cmpd["outcomes"].items():
        g = lambda k: f"{o['ap'][k]:.4f}" if k in o["ap"] else "n/a"
        L.append(
            f"| {oid} | {g('lgbm_q2')} | {g('lgbm_q5')} | {g('lr_q2')} | {g('lr_q5')} | {g('cb_q2')} | {g('cb_q5')} |"
        )
    L += [
        "",
        "### Other model vs LightGBM: r = AP_model / AP_LightGBM - 1 (paired bootstrap, 95% CI)",
        "",
        "| Outcome | Comparison | r | 95% CI |",
        "| --- | --- | --- | --- |",
    ]
    for oid, o in cmpd["outcomes"].items():
        for k, v in o["vs_lightgbm"].items():
            L.append(
                f"| {oid} | {k} vs lgbm_{k.split('_')[1]} | {pct(v['r'])} | [{pct(v['r_lo'])}, {pct(v['r_hi'])}] |"
            )
    L += [
        "",
        "### Cross-domain gain Q2 -> Q5 inside each model family (E1.11 input)",
        "",
        "| Outcome | Model | r | 95% CI | Direction | Practical meaning |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for oid, o in cmpd["outcomes"].items():
        for m, v in o["gain"].items():
            L.append(
                f"| {oid} | {m} | {pct(v['r'])} | [{pct(v['r_lo'])}, {pct(v['r_hi'])}] | {v['direction']} | {v['practical']} |"
            )
    L += ["", "## 2. G2c", ""]
    for oid, o in cmpd["outcomes"].items():
        if "g2c" in o:
            L.append(
                f"* {oid}: r(CatBoost vs LightGBM) = {pct(o['g2c']['r_catboost_vs_lightgbm'])}; {o['g2c']['note']}."
            )
    L.append("")
    if tr:
        L += [
            "## 3. E1.2 transfer matrix and E1.3 negative transfer",
            "",
            (
                f"Run `{tr['run']}`. `add`: r = AP(Q2 + one source) / AP(Q2) - 1. `loo`: r = AP(Q5 without that source) / AP(Q5) - 1 "
                "(negative = the source helps). Holm within task (A; B pooled over B1 and B2)."
            ),
            "",
            "| Target | Source | Mode | r | 95% CI | p (Holm) | Direction | Negative transfer |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for k, v in tr["cells"].items():
            oid, kind, dom = k.split("|")
            L.append(
                f"| {oid} | {dom} | {kind} | {pct(v['r'])} | [{pct(v['r_lo'])}, {pct(v['r_hi'])}] | {v.get('p_holm', float('nan')):.3f} | {v['direction']} | {'**yes**' if v['negative_transfer'] else 'no'} |"
            )
        L.append("")
    return "\n".join(L)
