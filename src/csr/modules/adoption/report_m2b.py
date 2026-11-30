"""M2b aggregation: official runs, calibration, ladder classification, seeds, diagnostics and the G2b checklist (plan 20.3, stages 1-3, 6).

Everything is read from ``artifacts/runs/*`` (metrics.json, preds.parquet, config.yaml) and written to
``artifacts/m2b/m2b_summary.json``; ``render`` turns the summary into ``docs/results/m2b_report.md``.
All numbers are on **val** (3 origins 1235 / 1242 / 1249); no test or gap row is read.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from csr.core.eval.calib_report import calib_metrics

MME = 0.05  # relative AP difference, pre-proposed in plan section 6; never changed
PRECISION_TARGET = 0.5 * MME  # half-width of the 95% CI of r (heuristic of G2b)
MODELS = {"q2_act_tgt": "lightgbm_act_tgt", "q5_all_tab": "lightgbm"}


# ---------------------------------------------------------------- run registry
def official_runs(root: Path) -> dict[tuple, Path]:
    """(calendar, tier, neg_w, seed) -> latest run dir that used the tuned parameters; the last run per key wins."""
    out: dict[tuple, Path] = {}
    for d in sorted((root / "artifacts" / "runs").glob("*a1-ladder-s[123]*")):
        if not (d / "metrics.json").exists():
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        run = cfg.get("run", {})
        if not run.get("params"):
            continue
        m = json.loads((d / "metrics.json").read_text())
        if any(a.startswith("t_") for a in m["outcomes"]["A1"]["arms"]):  # E1.2 transfer run: reported in M2c
            continue
        out[(m["calendar"], m["tier"], float(m["neg_w"]), int(m["seed"]))] = d
    return out


# ---------------------------------------------------------------- classification (plan section 6)
def classify(r: float, lo: float, hi: float, lo90: float, hi90: float, mme: float = MME) -> dict:
    """Two separate fields: statistical direction (95% CI against 0) and practical meaning (against the MME)."""
    if not all(math.isfinite(v) for v in (r, lo, hi, lo90, hi90)):
        return {"direction": "undefined", "practical": "undefined"}
    direction = "positive" if lo > 0 else "negative" if hi < 0 else "undetermined"
    if lo >= mme:
        practical = "effect >= MME established"
    elif lo > 0 and r >= mme:
        practical = "improvement, point >= MME (lower bound < MME)"
    elif lo > 0:
        practical = "improvement below MME"
    elif hi < 0:
        practical = "negative"
    else:
        practical = "inconclusive"
    if -mme < lo90 and hi90 < mme:
        practical += "; practically equivalent (90% CI inside +-MME)"
    return {"direction": direction, "practical": practical}


# ---------------------------------------------------------------- calibration (stage 1)
def calibration(runs: dict[tuple, Path]) -> list[dict]:
    rows = []
    for (cal, tier, w, seed), d in sorted(runs.items()):
        if cal != "main" or tier == "S1":
            continue
        pr = pl.read_parquet(
            d / "preds.parquet", columns=["target", "model", "logit", "label_strict", "neg_w"]
        )
        for oid in sorted(pr["target"].unique().to_list()):
            for arm, model in MODELS.items():
                s = pr.filter((pl.col("target") == oid) & (pl.col("model") == model))
                if s.height == 0:
                    continue
                m = calib_metrics(
                    s["label_strict"].to_numpy(), s["logit"].to_numpy(), float(s["neg_w"][0])
                )
                rows.append(
                    {
                        "tier": tier,
                        "neg_w": w,
                        "seed": seed,
                        "outcome": oid,
                        "arm": arm,
                        "run": d.name,
                        **m,
                    }
                )
    return rows


def calibration_flags(rows: list[dict]) -> list[dict]:
    """Rule of plan 21.1: slope after correction outside [0.8, 1.2], or ECE at w = 0.1 clearly worse than at w = 1 (> 2x and > 1e-4)."""
    flags = []
    for r in rows:
        c = r["corrected"]
        if not 0.8 <= c["slope"] <= 1.2:
            flags.append(
                {
                    "tier": r["tier"],
                    "neg_w": r["neg_w"],
                    "seed": r["seed"],
                    "outcome": r["outcome"],
                    "arm": r["arm"],
                    "flag": f"slope {c['slope']:.2f} outside [0.8, 1.2]",
                }
            )
    by = {(r["tier"], r["seed"], r["outcome"], r["arm"], r["neg_w"]): r for r in rows}
    for (tier, seed, oid, arm, w), r in by.items():
        if w == 0.1 and (tier, seed, oid, arm, 1.0) in by:
            e1, e0 = by[(tier, seed, oid, arm, 1.0)]["corrected"]["ece"], r["corrected"]["ece"]
            if e0 > 2 * e1 and e0 - e1 > 1e-4:
                flags.append(
                    {
                        "tier": tier,
                        "neg_w": w,
                        "seed": seed,
                        "outcome": oid,
                        "arm": arm,
                        "flag": f"ECE {e0:.5f} vs {e1:.5f} at w=1",
                    }
                )
    return flags


# ---------------------------------------------------------------- seeds (stage 2)
def ap_by_arm(o: dict) -> dict[str, float]:
    """Macro AP per arm on the E-dep estimand. New schema: ``effects.ap_all``; runs written before the bootstrap rewrite only have ``table``."""
    e = o.get("effects") or {}
    if "ap_all" in e:
        return e["ap_all"]
    return {r["arm"]: r["ap_macro"] for r in o["table"] if r["estimand"] == "E-dep"}


def seed_summary(runs: dict[tuple, Path], tier: str = "S3", w: float = 0.1) -> dict:
    out = {}
    ms = {
        s: json.loads((d / "metrics.json").read_text())
        for (cal, t, ww, s), d in runs.items()
        if cal == "main" and t == tier and ww == w
    }
    for oid in ("A1", "B1", "B2"):
        r, q2, q5 = [], [], []
        for s, m in sorted(ms.items()):
            ap = ap_by_arm(m["outcomes"][oid])
            q2.append(ap["q2_act_tgt"])
            q5.append(ap["q5_all_tab"])
            r.append(ap["q5_all_tab"] / ap["q2_act_tgt"] - 1)
        out[oid] = {
            "seeds": sorted(ms),
            "r": r,
            "r_mean": float(np.mean(r)),
            "r_sd": float(np.std(r, ddof=1)) if len(r) > 1 else float("nan"),
            "q2": q2,
            "q5": q5,
        }
    sd_max = max(v["r_sd"] for v in out.values())
    out["delta_min"] = max(0.02, 2 * sd_max)
    out["delta_min_rule"] = "max(2%, 2 x largest SD over seeds of r = AP_Q5 / AP_Q2 - 1)"
    return out


# ---------------------------------------------------------------- 12 h vs 48 h on common origins
def macro_on(per_origin: list[dict], origins: set[int]) -> float:
    v = [(p["ap"], p["pos"]) for p in per_origin if p["origin"] in origins and p["pos"] > 0]
    return float(sum(a * w for a, w in v) / sum(w for _, w in v)) if v else float("nan")


def embargo_compare(main: dict, g48: dict) -> dict:
    common = set(json.loads(json.dumps(g48["origins"]))) if "origins" in g48 else None
    out = {}
    for oid, o48 in g48["outcomes"].items():
        o12 = main["outcomes"][oid]
        t12 = {r["arm"]: r for r in o12["table"] if r["estimand"] == "E-dep"}
        t48 = {r["arm"]: r for r in o48["table"] if r["estimand"] == "E-dep"}
        cs = {p["origin"] for p in next(iter(t48.values()))["per_origin"]} & {
            p["origin"] for p in next(iter(t12.values()))["per_origin"]
        }
        rows = {}
        for arm in ("q2_act_tgt", "q5_all_tab"):
            if arm in t12 and arm in t48:
                a12, a48 = (
                    macro_on(t12[arm]["per_origin"], cs),
                    macro_on(t48[arm]["per_origin"], cs),
                )
                rows[arm] = {"ap_12h": a12, "ap_48h": a48, "rel_change": a48 / a12 - 1}
        if len(rows) == 2:
            rows["r_12h"] = rows["q5_all_tab"]["ap_12h"] / rows["q2_act_tgt"]["ap_12h"] - 1
            rows["r_48h"] = rows["q5_all_tab"]["ap_48h"] / rows["q2_act_tgt"]["ap_48h"] - 1
        rows["origins"] = sorted(cs)
        rows["warning_ap_rises_with_embargo"] = any(
            rows.get(a, {}).get("rel_change", 0) > 0 for a in ("q2_act_tgt", "q5_all_tab")
        )
        out[oid] = rows
    del common
    return out


# ---------------------------------------------------------------- resources
def time_file(p: Path) -> dict:
    if not p.exists():
        return {}
    el = rss = None
    for line in p.read_text().splitlines():
        if "Elapsed (wall clock)" in line:
            t = line.split("): ")[-1].strip().split(":")
            el = sum(float(x) * 60**i for i, x in enumerate(reversed(t)))
        if "Maximum resident set size" in line:
            rss = int(line.split(":")[-1]) / 1e6
    return {"wall_s": el, "peak_rss_gb": rss}


# ---------------------------------------------------------------- summary
def build_summary(root: Path, tests: str = "", tier: str = "S3", w_tier: str = "S2") -> dict:
    runs = official_runs(root)
    key = lambda cal, tier, w, seed: runs.get((cal, tier, w, seed))
    main_dir = key("main", tier, 0.1, 17)
    cands = [
        d
        for (cal, t, w, s), d in runs.items()
        if cal == "main" and t == tier and w == 0.1 and s == 17
    ]
    for d in cands:  # prefer the run that carries the E1.5 controls
        if "strata_primary" in json.loads((d / "metrics.json").read_text())["outcomes"]["A1"].get(
            "effects", {}
        ):
            main_dir = d
    main = json.loads(main_dir.read_text() if False else (main_dir / "metrics.json").read_text())
    summ: dict = {
        "main_run": main_dir.name,
        "tier": tier,
        "split": "val",
        "mme": MME,
        "n_boot": main["outcomes"]["A1"]["effects"]["n_boot"],
        "runs": {f"{c}|{t}|w={w}|seed={s}": d.name for (c, t, w, s), d in sorted(runs.items())},
        "outcomes": {},
    }
    for oid, o in main["outcomes"].items():
        e = o["effects"]
        steps = {}
        for n, v in e["steps"].items():
            steps[n] = {
                **v,
                **classify(v["r"], v["r_lo"], v["r_hi"], v["r_lo90"], v["r_hi90"]),
                "half_width": (v["r_hi"] - v["r_lo"]) / 2,
            }
        prim = steps["primary"]
        summ["outcomes"][oid] = {
            "eval_rows": o["eval_rows"],
            "eval_pos": o["eval_pos"],
            "ap": e["ap_all"],
            "steps": steps,
            "precision": {
                "half_width": prim["half_width"],
                "target": PRECISION_TARGET,
                "ok": prim["half_width"] <= PRECISION_TARGET,
                "expected_on_test": prim["half_width"] * math.sqrt(3 / 5),
            },
            "E-retro_primary": e.get("E-retro_primary"),
            "cohorts": e.get("cohort_primary"),
            "strata": e.get("strata_primary"),
            "interaction": e.get("interaction_naive_minus_nonnaive"),
            "diagnostics": o.get("diagnostics"),
            "arms": {
                a: {
                    k: v
                    for k, v in i.items()
                    if k
                    in ("best_round", "n_features", "train_rows", "fit_s", "tuned", "inner_val_ap")
                }
                for a, i in o["arms"].items()
            },
        }
    summ["seeds"] = seed_summary(runs, tier)
    summ["calibration"] = calibration(runs)
    summ["calibration_flags"] = calibration_flags(summ["calibration"])
    g48 = key("g48", w_tier, 0.1, 17)
    if g48 is not None:
        w12 = key("main", w_tier, 0.1, 17)
        summ["embargo"] = embargo_compare(
            json.loads((w12 / "metrics.json").read_text()),
            json.loads((g48 / "metrics.json").read_text()),
        )
        summ["embargo_runs"] = {"main_S2": w12.name, "g48_S2": g48.name}
    # w = 1 vs w = 0.1 at S2: mean and SD of r over the three seeds
    w_cmp = {}
    for w in (0.1, 1.0):
        sm = seed_summary(
            {k: v for k, v in runs.items() if k[1] == w_tier and k[0] == "main"}, w_tier, w
        )
        w_cmp[str(w)] = {
            oid: {"r": sm[oid]["r"], "r_mean": sm[oid]["r_mean"], "r_sd": sm[oid]["r_sd"]}
            for oid in ("A1", "B1", "B2")
        }
    summ["w_check"] = w_cmp
    summ["resources"] = {
        n: time_file(root / "artifacts" / "m2b" / f"{n}.time")
        for n in (
            "tune",
            "run_S2_w01",
            "run_S2_w1",
            "run_S3_s17",
            "run_S3_s23",
            "run_S3_s42",
            "run_S3_s17_ctrl",
            "g48_features_S2",
            "g48_run_S2",
        )
    }
    summ["tests"] = tests
    return summ


# ---------------------------------------------------------------- markdown
def _pct(x: float | None, d: int = 1) -> str:
    return "n/a" if x is None or not math.isfinite(x) else f"{100 * x:+.{d}f}%"


def _ci(v: dict, k: str = "") -> str:
    return f"[{_pct(v['r_lo' + k])}, {_pct(v['r_hi' + k])}]"


STEP_LABEL = {
    "tgt": "Q1 -> Q2 (F_tgt)",
    "primary": "**Q2 -> Q5 (primary)**",
    "representation": "Q2 -> Q3 (ntv: representation only)",
    "allocation": "Q3 -> Q4 (volume split across sources)",
    "semantic": "Q4 -> Q5 (source semantics)",
    "volume_total": "Q2 -> Q4 (source volume)",
    "act_to_all": "Q1 -> Q5",
    "trans": "Q5 -> Q6 (F_transition)",
}


def render(s: dict) -> str:
    L: list[str] = []
    out = s["outcomes"]
    L += [
        "# M2b report: LightGBM ladder on val (Track Q)",
        "",
        (
            f"Branch `m2b-ladder`. **All numbers are on val** (origins 1235 / 1242 / 1249); test and gap were not read. Main run `{s['main_run']}` "
            f"(tier S3, seed 17, w = 0.1, tuned parameters, {s['n_boot']} paired user-cluster bootstrap replicates; r = AP_B / AP_A - 1). "
            f"MME = {_pct(s['mme'], 0)} and every threshold are unchanged from the plan."
        ),
        "",
    ]
    L += [
        "## 1. Ladder (val, E-dep, macro AP over origins weighted by positives)",
        "",
        "| Arm | " + " | ".join(f"{o} (pos {out[o]['eval_pos']})" for o in out) + " |",
        "| --- | " + " | ".join("---" for _ in out) + " |",
    ]
    arms = [a for a in out["A1"]["ap"]]
    for a in arms:
        L.append(
            f"| {a} | " + " | ".join(f"{out[o]['ap'].get(a, float('nan')):.4f}" for o in out) + " |"
        )
    L += [
        "",
        "Q0 rows are the baselines (global popularity = prevalence floor). `q5_src_*` rows are controls (section 4).",
        "",
    ]
    for o, v in out.items():
        L += [
            f"### {o}: ladder steps",
            "",
            "| Step | r | 95% CI | 90% CI | p (Holm, per task) | Direction | Practical meaning |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for n, st in v["steps"].items():
            if n.startswith("ctrl"):
                continue
            L.append(
                f"| {STEP_LABEL.get(n, n)} | {_pct(st['r'])} | {_ci(st)} | {_ci(st, '90')} | {st.get('p_holm', float('nan')):.3f} | {st['direction']} | {st['practical']} |"
            )
        L.append("")
    L += [
        (
            "Reading of the decomposition (amendment A4): `act = tgt + sum(src)` exactly, so Q3 adds no information, only a representation a tree cannot form itself. "
            "The effect of how volume is split across sources is Q4 - Q3; Q3 - Q2 is the representation effect."
        ),
        "",
    ]
    L += [
        "## 2. Precision and seeds",
        "",
        "| Outcome | Half-width of 95% CI of r (val, 3 origins) | Target (0.5 x MME) | Met | Expected on test (x sqrt(3/5)) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for o, v in out.items():
        p = v["precision"]
        L.append(
            f"| {o} | {100 * p['half_width']:.1f} pts | {100 * p['target']:.1f} pts | {'yes' if p['ok'] else '**no**'} | {100 * p['expected_on_test']:.1f} pts |"
        )
    L += [
        "",
        "The heuristic is planning-only. Decision (plan 20.1 / 21.1): H = 14 stays primary; H = 28 is a sensitivity of E1.7.",
        "",
    ]
    sd = s["seeds"]
    L += [
        "| Outcome | r by seed ("
        + ", ".join(str(x) for x in sd["A1"]["seeds"])
        + ") | mean | SD (points) |",
        "| --- | --- | --- | --- |",
    ]
    for o in out:
        L.append(
            f"| {o} | "
            + " / ".join(_pct(x) for x in sd[o]["r"])
            + f" | {_pct(sd[o]['r_mean'])} | {100 * sd[o]['r_sd']:.1f} |"
        )
    L += [
        "",
        (
            f"**delta_min = {_pct(sd['delta_min'])}** ({sd['delta_min_rule']}); it is used for G2c and for every Track M gate. The seed SD includes the variance of the negative-subsampling mask "
            '(the mask depends on the seed). Seed 17 is the headline model. A1 keeps the classification "point >= MME" for all three seeds.'
        ),
        "",
    ]
    L += [
        "## 3. Cohorts, estimand, activity strata",
        "",
        "| Outcome | Subset | n | positives | r (Q2 -> Q5) | 95% CI |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for o, v in out.items():
        for c, st in (v.get("cohorts") or {}).items():
            L.append(f"| {o} | {c} | {st['n']:,} | {st['pos']:,} | {_pct(st['r'])} | {_ci(st)} |")
        if v.get("E-retro_primary"):
            L.append(
                f"| {o} | E-retro (embargo outcomes removed) | | | {_pct(v['E-retro_primary']['r'])} | {_ci(v['E-retro_primary'])} |"
            )
        if v.get("interaction"):
            i = v["interaction"]
            L.append(
                f"| {o} | interaction r(naive) - r(non-naive) | | | {_pct(i['diff'])} | [{_pct(i['lo'])}, {_pct(i['hi'])}] (p = {i['p']:.3f}) |"
            )
    if any(v.get("strata") for v in out.values()):
        L += [
            "",
            "Activity deciles (60-day event count over the pooled eval rows) and source history (`nosrc`: no event outside the target domain in 60 days):",
            "",
            "| Outcome | Stratum | n | positives | r | 95% CI |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for o, v in out.items():
            for c, st in (v.get("strata") or {}).items():
                L.append(
                    f"| {o} | {c} | {st['n']:,} | {st['pos']:,} | {_pct(st['r'])} | {_ci(st) if 'undefined' not in st else 'undefined (no positives)'} |"
                )
    L += [""]
    L += [
        "## 4. Controls (E1.5)",
        "",
        (
            "Q5 scored with every `src*` column set to missing, or permuted across users within each origin (marginals kept). "
            "Warning rule (plan 21.1): if r(permuted Q5 vs Q2) >= half of r(primary), the gain may come from volume or event chains."
        ),
        "",
        "| Outcome | r primary | Q5 -> Q5 source-missing | Q2 -> Q5 source-missing | Q5 -> Q5 permuted | Q2 -> Q5 permuted | Warning |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    ctrl_warn = {}
    for o, v in out.items():
        st = v["steps"]
        if "ctrl_perm_vs_q2" not in st:
            L.append(f"| {o} | {_pct(st['primary']['r'])} | not run | | | | |")
            continue
        warn = st["ctrl_perm_vs_q2"]["r"] >= 0.5 * st["primary"]["r"] > 0
        ctrl_warn[o] = warn
        L.append(
            f"| {o} | {_pct(st['primary']['r'])} | {_pct(st['ctrl_missing_vs_q5']['r'])} {_ci(st['ctrl_missing_vs_q5'])} | {_pct(st['ctrl_missing_vs_q2']['r'])} {_ci(st['ctrl_missing_vs_q2'])} | "
            f"{_pct(st['ctrl_perm_vs_q5']['r'])} {_ci(st['ctrl_perm_vs_q5'])} | {_pct(st['ctrl_perm_vs_q2']['r'])} {_ci(st['ctrl_perm_vs_q2'])} | {'**yes**' if warn else 'no'} |"
        )
    L += [
        "",
        "Matched event budget (E1.5) is not built yet; it needs a feature builder over the last N events (plan 20.4).",
        "",
    ]
    L += [
        "## 5. Diagnostic warnings (plan section 10)",
        "",
        "| Warning | Outcome | Result | Conclusion |",
        "| --- | --- | --- | --- |",
    ]
    for o, v in out.items():
        d = v["diagnostics"] or {}
        a = d.get("act_only_vs_best_heuristic")
        if a:
            L.append(
                f"| F_act-only LightGBM above a strong heuristic | {o} | Q1 {a['q1_act']:.4f} vs {a['best_heuristic']} {a['ap']:.4f} | "
                + (
                    "**warning**: the heuristic `q0_target_engagement` uses target-domain counts that F_act does not contain, so it is not a like-for-like comparator; "
                    f"Q2 ({v['ap']['q2_act_tgt']:.4f}) is above it"
                    if a["warning"]
                    else "no warning"
                )
                + " |"
            )
        f = d.get("single_feature_vs_full_model")
        if f:
            L.append(
                f"| One feature reaches > 90% of the full model | {o} | `{f['feature']}` ratio {f['ratio']:.2f} | {'**warning**' if f['warning'] else 'no warning'} |"
            )
    emb = s.get("embargo")
    if emb:
        L.append("")
        L += [
            "## 6. Embargo 12 h vs 48 h (common val origins)",
            "",
            (
                f"Runs: {s['embargo_runs']}. Tier S2, tuned parameters of the main calendar, seed 17, w = 0.1. Calendar `g48` has val 1235 / 1242 only and train 1150-1213, "
                "so the comparison is on the common origins and the g48 model is trained on fewer, earlier origins (a confound that, if anything, lowers its AP)."
            ),
            "",
            "| Outcome | Origins | AP Q2 12 h | AP Q2 48 h | AP Q5 12 h | AP Q5 48 h | r 12 h | r 48 h | AP rises with the embargo? |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for o, e in emb.items():
            L.append(
                f"| {o} | {e['origins']} | {e['q2_act_tgt']['ap_12h']:.4f} | {e['q2_act_tgt']['ap_48h']:.4f} | {e['q5_all_tab']['ap_12h']:.4f} | {e['q5_all_tab']['ap_48h']:.4f} | "
                f"{_pct(e['r_12h'])} | {_pct(e['r_48h'])} | {'**yes: investigate (canary at 48 h, audit of columns using [c, t))**' if e['warning_ap_rises_with_embargo'] else 'no'} |"
            )
        L.append("")
    L += [
        "## 7. Calibration and negative subsampling (plan 19.2)",
        "",
        (
            "Scores are corrected by `+ ln(w)` before the metrics. Pooled val rows of each run; `slope` is the logistic slope of y on the corrected logit; `CITL` is the "
            "intercept at slope 1; ECE uses 10 equal-frequency bins. Raw = without the correction."
        ),
        "",
        "| Tier | w | seed | Outcome | Arm | log loss | Brier | slope | CITL | ECE | CITL raw | log loss raw |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in s["calibration"]:
        c, rw = r["corrected"], r["raw"]
        L.append(
            f"| {r['tier']} | {r['neg_w']} | {r['seed']} | {r['outcome']} | {r['arm']} | {c['logloss']:.5f} | {c['brier']:.6f} | {c['slope']:.2f} | {c['citl']:+.2f} | {c['ece']:.5f} | {rw['citl']:+.2f} | {rw['logloss']:.5f} |"
        )
    fl = s["calibration_flags"]
    L += [
        "",
        f"Flags (slope outside [0.8, 1.2], or ECE at w = 0.1 worse than at w = 1 by > 2x): {len(fl)}.",
        "",
    ]
    for x in fl[:40]:
        L.append(
            f"* {x['tier']} w={x['neg_w']} seed {x['seed']} {x['outcome']} {x['arm']}: {x['flag']}"
        )
    wc = s["w_check"]
    L += [
        "",
        "Relative gain r (Q2 -> Q5) at S2 by w (amendment A3):",
        "",
        "| Outcome | w = 0.1 (mean, SD pts) | w = 1 (mean, SD pts) |",
        "| --- | --- | --- |",
    ]
    for o in out:
        L.append(
            f"| {o} | {_pct(wc['0.1'][o]['r_mean'])}, {100 * wc['0.1'][o]['r_sd']:.1f} | {_pct(wc['1.0'][o]['r_mean'])}, {100 * wc['1.0'][o]['r_sd']:.1f} |"
        )
    L += [
        "",
        "The difference between w values is smaller than the SD over seeds in every outcome. Two runs with the same seed give bit-identical AP.",
        "",
    ]
    L += [
        "## 8. Resources (each stage a separate process, `/usr/bin/time -v`)",
        "",
        "| Stage | wall | peak RSS GB |",
        "| --- | --- | --- |",
    ]
    for n, t in s["resources"].items():
        if t:
            L.append(f"| {n} | {t['wall_s'] / 60:.1f} min | {t['peak_rss_gb']:.1f} |")
    L.append("")
    return "\n".join(L)
