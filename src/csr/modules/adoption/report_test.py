"""Locked-test report of the core (prereg sections 1 to 3): primary Q2 -> Q5 with Holm over 3 outcomes, K1 (naive cohort and interaction, own Holm family of 6),
A2 strata (first_ts < 1196 / >= 1196), CatBoost, transfer cells. Reads the metrics of the runs made with ``--split test``; nothing is recomputed."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from csr.core.eval.multitest import holm
from csr.modules.adoption.report_m2b import classify


def find_run(root: Path, model: str, arm: str, tier: str = "S3", seed: int = 17) -> Path | None:
    """Latest run made with ``--split test`` for this model, tier and seed whose arm list contains ``arm``."""
    best = None
    for d in sorted((root / "artifacts" / "runs").glob("*")):
        c, m = d / "config.yaml", d / "metrics.json"
        if not (c.exists() and m.exists()):
            continue
        r = yaml.safe_load(c.read_text()).get("run", {})
        if r.get("split") == "test" and r.get("tier") == tier and r.get("model", "lgbm") == model and arm in r.get("arms", "").split(",") \
                and json.loads(m.read_text()).get("seed") == seed:
            best = d
    return best


def _pct(x, d=1):
    return "n/a" if x is None else f"{x * 100:+.{d}f}%"


def _ci(v):
    return f"[{_pct(v['r_lo'])}, {_pct(v['r_hi'])}]"


def build(root: Path, main: Path, cb: Path | None, tr: Path | None) -> dict:
    res: dict = {"main_run": main.name, "outcomes": {}}
    x = json.loads((main / "metrics.json").read_text())
    res["tier"], res["split"], res["seed"] = x["tier"], x["eval_split"], x["seed"]
    outs = list(x["outcomes"])
    prim = {o: x["outcomes"][o]["effects"]["steps"]["primary"] for o in outs}
    ph = holm([prim[o]["p"] for o in outs])
    for o, q in zip(outs, ph, strict=True):
        e = x["outcomes"][o]["effects"]
        p = prim[o]
        res["outcomes"][o] = {"n": x["outcomes"][o]["eval_rows"], "pos": x["outcomes"][o]["eval_pos"], "ap": e["ap_all"], "primary": {**p, "p_holm3": q, **classify(p["r"], p["r_lo"], p["r_hi"], p["r_lo90"], p["r_hi90"])},
                              "cohort": e["cohort_primary"], "interaction": e["interaction_naive_minus_nonnaive"], "strata": e.get("strata_primary", {})}
    k1 = [(o, "naive", res["outcomes"][o]["cohort"]["naive"]["p"]) for o in outs] + [(o, "interaction", res["outcomes"][o]["interaction"]["p"]) for o in outs]
    for (o, k, _), q in zip(k1, holm([p for *_, p in k1]), strict=True):
        res["outcomes"][o].setdefault("k1_holm6", {})[k] = q
    for name, d in (("catboost", cb), ("transfer", tr)):
        if d is None:
            continue
        y = json.loads((d / "metrics.json").read_text())
        res[name] = {"run": d.name, "outcomes": {o: {k: v for k, v in y["outcomes"][o]["effects"]["steps"].items() if k == "primary" or k.startswith("transfer_")} for o in y["outcomes"]}}
    return res


def render(res: dict) -> str:
    title = "Locked test of the core" if res["split"] == "test" else f"DRY RUN on split `{res['split']}` (not the locked test)"
    L = [f"# {title}, tier {res['tier']}, seed {res['seed']} (run `{res['main_run']}`)\n",
         "Every model was retrained identically on the CPU with the parameters locked at the tag (prereg 2b). r = AP_Q5 / AP_Q2 - 1; paired user-cluster bootstrap, 95% CI; Holm over the 3 outcomes.\n",
         "## Primary: Q2 -> Q5\n", "| Outcome | rows | positives | AP Q2 | AP Q5 | r [95% CI] | 90% CI | p | p Holm (3) | direction | reading |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for o, v in res["outcomes"].items():
        p = v["primary"]
        L.append(f"| {o} | {v['n']:,} | {v['pos']:,} | {p['a']:.5f} | {p['b']:.5f} | {_pct(p['r'])} {_ci(p)} | [{_pct(p['r_lo90'])}, {_pct(p['r_hi90'])}] | {p['p']:.3f} | {p['p_holm3']:.3f} | {p['direction']} | {p['practical']} |")
    L += ["", "## K1: naive cohort and interaction (own Holm family of 6; the interaction is read by its 95% CI against 0, not against the MME)\n",
          "| Outcome | naive r [95% CI] | naive positives | p Holm (6) | reading (naive) | interaction naive - non-naive (points) [95% CI] | p Holm (6) | direction |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for o, v in res["outcomes"].items():
        n, it = v["cohort"]["naive"], v["interaction"]
        c = classify(n["r"], n["r_lo"], n["r_hi"], n["r_lo90"], n["r_hi90"])
        d = "positive" if it["lo"] > 0 else "negative" if it["hi"] < 0 else "not determined"
        L.append(f"| {o} | {_pct(n['r'])} {_ci(n)} | {n['pos']:,} | {v['k1_holm6']['naive']:.3f} | {c['practical']} | {it['diff'] * 100:+.1f} [{it['lo'] * 100:+.1f}, {it['hi'] * 100:+.1f}] | {v['k1_holm6']['interaction']:.3f} | {d} |")
    L += ["", "## A2 strata: users first seen before / from day 1196 (descriptive)\n", "| Outcome | stratum | rows | positives | r (Q2 -> Q5) [95% CI] |", "| --- | --- | --- | --- | --- |"]
    for o, v in res["outcomes"].items():
        for k in ("old_users", "new_users"):
            s = v["strata"].get(k)
            if s:
                L.append(f"| {o} | {k} | {s['n']:,} | {s['pos']:,} | {_pct(s['r'])} {_ci(s)} |")
    for name, title in (("catboost", "CatBoost Q2 -> Q5 (robustness)"), ("transfer", "Transfer cells (Holm per target as computed in the run)")):
        if name not in res:
            continue
        L += ["", f"## {title} (run `{res[name]['run']}`)\n", "| Outcome | comparison | r [95% CI] | p Holm | reading |", "| --- | --- | --- | --- | --- |"]
        for o, st in res[name]["outcomes"].items():
            for k, p in st.items():
                c = classify(p["r"], p["r_lo"], p["r_hi"], p["r_lo90"], p["r_hi90"])
                L.append(f"| {o} | {k} | {_pct(p['r'])} {_ci(p)} | {p.get('p_holm', float('nan')):.3f} | {c['practical']} |")
    L += ["", "## Ladder AP (E-dep)\n", "| Outcome | " + " | ".join(a for a in ("q1_act", "q2_act_tgt", "q3_act_tgt_ntv", "q4_act_tgt_srcvol", "q5_all_tab", "q6_all_tab_trans")) + " |", "| --- | " + " | ".join("---" for _ in range(6)) + " |"]
    for o, v in res["outcomes"].items():
        L.append(f"| {o} | " + " | ".join(f"{v['ap'].get(a, float('nan')):.5f}" for a in ("q1_act", "q2_act_tgt", "q3_act_tgt_ntv", "q4_act_tgt_srcvol", "q5_all_tab", "q6_all_tab_trans")) + " |")
    return "\n".join(L) + "\n"
