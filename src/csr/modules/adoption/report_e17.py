"""E1.7 sensitivities (prereg section 3 item 5): Q2 -> Q5 under the sensitivity calendars (main_v1, B30, B90, W90, H28, g48), the E-retro estimand, and the refit
with the val origins. Robustness of sign and size, not new tests. Reads the metrics of the runs; nothing is recomputed."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from csr.modules.adoption.report_m2b import classify
from csr.modules.adoption.report_test import _ci, _pct

CALENDARS = ["main", "main_v1", "B30", "B90", "W90", "H28", "g48"]


def runs(root: Path, split: str) -> dict[tuple[str, str, bool], Path]:
    """(calendar, tier, refit_val) -> latest LightGBM run on ``split`` with tuned parameters, 1,000 replicates and arms Q2 and Q5."""
    out: dict[tuple[str, str, bool], Path] = {}
    for d in sorted((root / "artifacts" / "runs").glob("*a1-ladder-s[123]*")):
        c, m = d / "config.yaml", d / "metrics.json"
        if not (c.exists() and m.exists()):
            continue
        r = yaml.safe_load(c.read_text()).get("run", {})
        x = json.loads(m.read_text())
        arms = r.get("arms", "").split(",")
        if r.get("split") != split or not r.get("params") or r.get("model", "lgbm") != "lgbm" or "q2_act_tgt" not in arms or "q5_all_tab" not in arms:
            continue
        if any(a.startswith("t_") for a in arms) or x.get("seed") != 17:
            continue
        if next(iter(x["outcomes"].values()))["effects"].get("n_boot", 0) < 1000:
            continue
        out[(x["calendar"], x["tier"], bool(r.get("refit_val")))] = d
    return out


def build(root: Path, split: str) -> dict:
    res: dict = {"split": split, "rows": []}
    for (cal, tier, rv), d in sorted(runs(root, split).items(), key=lambda kv: (CALENDARS.index(kv[0][0]) if kv[0][0] in CALENDARS else 99, kv[0][1], kv[0][2])):
        x = json.loads((d / "metrics.json").read_text())
        for o, v in x["outcomes"].items():
            e = v["effects"]
            p, rt = e["steps"]["primary"], e.get("E-retro_primary")
            res["rows"].append({"calendar": cal, "tier": tier, "refit_val": rv, "outcome": o, "run": d.name, "rows": v["eval_rows"], "pos": v["eval_pos"], "primary": p,
                                "cls": classify(p["r"], p["r_lo"], p["r_hi"], p["r_lo90"], p["r_hi90"]), "retro": rt})
    return res


def render(res: dict) -> str:
    title = "locked test" if res["split"] == "test" else "val (dry run, not the test)"
    L = [f"# E1.7 sensitivities on the {title}: Q2 -> Q5, tuned parameters of the main calendar\n",
         "Robustness of the sign and size of the primary effect, not new tests (prereg section 3 item 5). r = AP_Q5 / AP_Q2 - 1, 95% CI from the paired user-cluster bootstrap (1,000 replicates), seed 17. "
         "Sensitivity calendars use tier S2 (the tuned parameters were found on S2); rows of `main` are the main calendar on the same tier S2 and on S3. "
         "The H28 and g48 calendars have other evaluation origins, so their AP levels are not comparable to the main calendar's; the sign and the size of r are.\n",
         "| Variant | tier | Outcome | rows | positives | r [95% CI] | p | direction | reading | E-retro r [95% CI] |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in res["rows"]:
        p, rt = r["primary"], r["retro"]
        name = r["calendar"] + (" + refit with val" if r["refit_val"] else "")
        er = "n/a" if not rt else f"{_pct(rt['r'])} {_ci(rt)}"
        L.append(f"| {name} | {r['tier']} | {r['outcome']} | {r['rows']:,} | {r['pos']:,} | {_pct(p['r'])} {_ci(p)} | {p['p']:.3f} | {r['cls']['direction']} | {r['cls']['practical']} | {er} |")
    ref = {(r["outcome"]): r for r in res["rows"] if r["calendar"] == "main" and r["tier"] == "S2" and not r["refit_val"]}
    if ref:
        L += ["", "## Sign agreement with the main calendar on S2\n", "| Variant | " + " | ".join(sorted(ref)) + " |", "| --- | " + " | ".join("---" for _ in ref) + " |"]
        for cal in {(r["calendar"], r["refit_val"]) for r in res["rows"] if r["tier"] == "S2" and r["calendar"] != "main"}:
            cells = []
            for o in sorted(ref):
                m = next((r for r in res["rows"] if r["calendar"] == cal[0] and r["refit_val"] == cal[1] and r["outcome"] == o and r["tier"] == "S2"), None)
                cells.append("n/a" if not m else ("same sign" if (m["primary"]["r"] > 0) == (ref[o]["primary"]["r"] > 0) else "OPPOSITE SIGN"))
            L.append(f"| {cal[0]}{' + refit with val' if cal[1] else ''} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"
