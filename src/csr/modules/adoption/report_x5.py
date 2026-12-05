"""X5 reports (val and test): r = AP(Q5 + P) / AP(Q5) - 1 with the GPU bootstrap. See docs/prereg/a1_x5_payments.md.

Primary: A1; secondary: B1, B2; Holm over the 3 outcomes of the **primary block** (P or P_noretail, decided by the registered leakage diagnostic of amendment 1,
`docs/prereg/a1_x5_amendment_1.md`); the other block is the registered sensitivity arm (own CI, unadjusted p, outside Holm). "Payments add value" needs r >= 5% (MME) and a 95% CI lower bound > 0. Equivalence: the 90% CI inside +-5%.
No claim is stated from a CI that contains 0. Refuses to run unless the GPU bootstrap gate of X4 passed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from csr.core.eval.boot import rel_stats
from csr.core.eval.gpuboot import GBoot, gpu_macro_ap, require_cuda
from csr.core.eval.multitest import holm
from csr.modules.adoption.experiments.x5 import OUTCOMES, SEEDS, model_path, preds_path
from csr.modules.adoption.report_m2b import classify

MME = 0.05
GATE = Path("artifacts/x4/gate_boot.json")


def gate_ok(gate: Path = GATE) -> bool:
    return gate.exists() and bool(json.loads(gate.read_text()).get("pass"))


def value_rule(r: float, lo: float) -> bool:
    """Registered rule: payments add value iff r >= MME and the lower bound of the 95% CI is above 0."""
    return bool(r >= MME and lo > 0)


def load_cell(out: Path, split: str, oid: str, seed: int = 17) -> pl.DataFrame:
    base = pl.read_parquet(preds_path(out, split, "q5", oid, seed)).rename({"logit": "s_q5"})
    for fs in ("q5p", "q5pn", "q2"):
        f = preds_path(out, split, fs, oid, seed)
        if not f.exists():
            continue
        x = pl.read_parquet(f).select("user_id", "origin", pl.col("y").alias("_y"), pl.col("has_pay").alias("_h"), pl.col("has_pay_nr").alias("_hn"), pl.col("logit").alias(f"s_{fs}"))
        assert x.height == base.height and x.select(pl.struct("user_id", "origin").n_unique()).item() == x.height, f"{fs} {oid}: row count or duplicated keys"
        n0 = base.height
        base = base.join(x, on=["user_id", "origin"], how="left")
        assert base.height == n0 and base[f"s_{fs}"].null_count() == 0, f"{fs} {oid}: key set differs from Q5"
        assert (base["y"] == base["_y"]).all() and (base["has_pay"] == base["_h"]).all() and (base["has_pay_nr"] == base["_hn"]).all(), f"{fs} {oid}: labels or payment flags differ from Q5"
        base = base.drop("_y", "_h", "_hn")
    return base.with_columns(pl.lit(oid).alias("target"))


def gain_share(model: Path, n_base: int) -> float | None:
    """Share of the total gain of a Q5 + P booster that falls on the P columns (the last columns), descriptive."""
    if not model.exists():
        return None
    import xgboost as xgb

    b = xgb.Booster()
    b.load_model(str(model))
    sc = b.get_score(importance_type="total_gain")
    tot = sum(sc.values())
    return float(sum(v for k, v in sc.items() if int(k[1:]) >= n_base) / tot) if tot > 0 else None


ARM = {"P": "q5p", "P_noretail": "q5pn"}
SUB = {"P": ("pay", "nopay"), "P_noretail": ("pay_nr", "nopay_nr")}  # subgroup masks of each block (its own has_pay flag)


def build(out: Path, split: str, n_boot: int = 1000, seed: int = 17, outcomes=OUTCOMES, primary: str = "P", diag: dict | None = None) -> dict:
    """``primary``: the block decided by the leakage diagnostic (amendment 1); the other block is the sensitivity arm. Holm is applied over the outcomes of the primary block only."""
    require_cuda()
    assert gate_ok(), "no CI is reported: the GPU bootstrap gate (artifacts/x4/gate_boot.json) has not passed"
    assert primary in ARM, primary
    sens = "P_noretail" if primary == "P" else "P"
    res: dict = {"split": split, "n_boot": n_boot, "gpu_seed": seed, "outcomes": {}, "primary_block": primary, "sensitivity_block": sens, "diagnostic": diag}
    for oid in outcomes:
        df = load_cell(out, split, oid)
        have_q2 = "s_q2" in df.columns
        cols = ["s_q5", "s_q5p", "s_q5pn"] + (["s_q2"] if have_q2 else [])
        naive, pay, payn = df["cohort"].to_numpy() == "naive", df["has_pay"].to_numpy() == 1, df["has_pay_nr"].to_numpy() == 1
        masks = {"naive": naive, "pay": pay, "nopay": ~pay, "pay_nr": payn, "nopay_nr": ~payn}
        bt = GBoot(df, cols, masks)
        pairs = [(m, c) for m in ("all", *masks) for c in cols]
        point, reps = bt.run(pairs, n_boot, seed)
        ix = {p: i for i, p in enumerate(pairs)}

        def rel(a: str, b: str, m: str = "all") -> dict:
            ia, ib = ix[(m, a)], ix[(m, b)]
            st = rel_stats(point[ia], point[ib], reps[:, ia], reps[:, ib])
            st["class"] = classify(st["r"], st["r_lo"], st["r_hi"], st["r_lo90"], st["r_hi90"], MME)
            st["adds_value"] = value_rule(st["r"], st["r_lo"])
            return st

        y = df["y"].to_numpy().astype(np.float64)
        def block(b: str) -> dict:
            a, (mp, mn) = "s_" + ARM[b], SUB[b]
            flag = payn if b == "P_noretail" else pay
            d = {"n_pay": int(flag.sum()), "pos_pay": int(y[flag].sum()), "share_rows_with_payments": float(flag.mean()), "ap": {c: float(point[ix[("all", c)]]) for c in cols}, "ap_pay": {c: float(point[ix[(mp, c)]]) for c in cols},
                 "r": rel("s_q5", a), "r_naive": rel("s_q5", a, "naive"), "r_pay": rel("s_q5", a, mp), "r_nopay": rel("s_q5", a, mn)}
            if have_q2:
                d["q2_to_q5p"] = rel("s_q2", a)
            d["seed_ap"] = {}
            for sd in SEEDS:
                if preds_path(out, split, "q5", oid, sd).exists() and preds_path(out, split, ARM[b], oid, sd).exists():
                    row = {}
                    for fs in ("q5", ARM[b]):
                        dd = pl.read_parquet(preds_path(out, split, fs, oid, sd))
                        row[fs] = float(gpu_macro_ap(dd["y"].to_numpy(), dd["logit"].to_numpy(), dd["origin"].to_numpy()))
                    d["seed_ap"][str(sd)] = {"q5": row["q5"], "q5p": row[ARM[b]], "r": row[ARM[b]] / row["q5"] - 1}
            meta = [json.loads(f.read_text()) for f in sorted((out / "runs").glob(f"{ARM[b]}_{oid}_s17.json"))]
            d["gain_share_P"] = gain_share(model_path(out, ARM[b], oid, 17), meta[0]["n_columns"] - meta[0]["n_pay_columns"]) if meta else None
            return d

        o = {"n": df.height, "positives": int(y.sum()), "pos_naive": int(y[naive].sum()), **block(primary)}
        if have_q2:
            o["q2_to_q5"] = rel("s_q2", "s_q5")
        o["sens"] = block(sens)
        res["outcomes"][oid] = o
        del df, bt, reps
    adj = holm([res["outcomes"][o]["r"]["p"] for o in outcomes])
    for o, q in zip(outcomes, adj, strict=True):
        res["outcomes"][o]["r"]["p_holm"] = q
        res["outcomes"][o]["sens"]["r"]["p_holm"] = None  # the sensitivity arm is outside the Holm family
    res["holm_family_size"] = len(outcomes)
    return res


def _f(x: dict | None) -> str:
    return "n/a" if not x or x["r"] != x["r"] else f"{x['r']:+.1%} [{x['r_lo']:+.1%}, {x['r_hi']:+.1%}]"


def collect(out: Path, key: str) -> list[dict]:
    return [json.loads(f.read_text()) for f in sorted((out / "runs").glob("*.json"))] if (out / "runs").exists() else []


def _dec(res: dict) -> list[str]:
    """Which block is primary and why (the numbers of the registered leakage diagnostic)."""
    pb, d = res.get("primary_block", "P"), res.get("diagnostic") or {}
    L = [f"**Primary block: {pb}.** Decided before any feature was built by the registered rule of amendment 1 (`docs/prereg/a1_x5_amendment_1.md`, tag `a1-x5-amend1`): "
         "P_noretail (payments at retail-catalogue brands removed) becomes primary iff, for A1, the risk ratio of having a retail-brand payment in the last 24 h before origin - g (positives over negatives, train origins) "
         "is >= 3 with a 95% CI lower bound >= 2."]
    if d.get("computed"):
        L.append(f"Diagnostic: {d['share_pos']:.2%} of the A1 positives against {d['share_neg']:.2%} of the negatives, RR {d['rr']:.2f} [{d['rr_lo']:.2f}, {d['rr_hi']:.2f}] -> {pb} is primary. "
                 "Full report: `docs/results/x5_leak_diagnostic.md`.")
    elif d:
        L.append(f"Diagnostic not computed: {d.get('reason', 'see docs/results/x5_leak_diagnostic.md')}")
    L.append(f"The other block ({res.get('sensitivity_block', 'P_noretail')}) is the registered **sensitivity arm**: same protocol, own CI and unadjusted p, outside the Holm family; no claim of \"payments add value\" is stated from it.\n")
    return L


def _rows(res: dict, key: str, label: str, holm_col: bool) -> list[str]:
    L = [f"| Outcome | AP Q5 | AP {label} | r [95% CI] | p {'Holm' if holm_col else '(unadjusted)'} | reading | adds value (r >= 5%, lb > 0) |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for oid, o in res["outcomes"].items():
        b = o if key == "primary" else o["sens"]
        arm = "s_" + ARM[res.get("primary_block", "P") if key == "primary" else res.get("sensitivity_block", "P_noretail")]
        pv = b["r"]["p_holm"] if holm_col else b["r"]["p"]
        L.append(f"| {oid}{' (primary)' if oid == 'A1' and key == 'primary' else ''} | {o['ap']['s_q5']:.5f} | {o['ap'][arm]:.5f} | {_f(b['r'])} | {pv:.3f} | {b['r']['class']['practical']} | {'yes' if b['r']['adds_value'] else 'no'} |")
    return L


def _sub(res: dict, key: str) -> list[str]:
    L = ["| Outcome | users-origins with payments in W | positives with payments | r naive cohort | r with payments | r without payments |", "| --- | --- | --- | --- | --- | --- |"]
    for oid, o in res["outcomes"].items():
        b = o if key == "primary" else o["sens"]
        L.append(f"| {oid} | {b['share_rows_with_payments']:.1%} | {b['pos_pay']} of {o['positives']} | {_f(b['r_naive'])} | {_f(b['r_pay'])} | {_f(b['r_nopay'])} |")
    return L


def render(res: dict, out: Path, val: dict | None = None) -> str:
    sp, pb = res["split"], res.get("primary_block", "P")
    sb = res.get("sensitivity_block", "P_noretail")
    has_sens = all("sens" in o for o in res["outcomes"].values())
    L = [f"# X5 on {sp}: payments as a source domain (XGBoost-GPU, seed 17 headline, GPU bootstrap)\n",
         f"Prereg: `docs/prereg/a1_x5_payments.md` (tag `a1-x5-prereg`) and amendment 1 (tag `a1-x5-amend1`). r = AP(Q5 + {pb}) / AP(Q5) - 1, both arms XGBoost on `device=cuda`, same tuning protocol, same S3 rows (asserted), "
         f"{res['n_boot']} paired user-cluster replicates (torch GPU, seed {res['gpu_seed']}), Holm over {res['holm_family_size']} outcomes of the primary block. \"Payments add value\" needs r >= +5% and a 95% CI lower "
         "bound > 0; equivalence needs the 90% CI inside +-5%; no claim is stated from a CI that contains 0.\n", *_dec(res)]
    if val and sp == "test":
        L += ["Val result for reference (headline A1, primary block): " + _f(val["outcomes"]["A1"]["r"]) + ".\n"]
    L += [f"## Primary block {pb} (A1 primary; B1, B2 secondary): Q5 -> Q5 + {pb}\n", *_rows(res, "primary", pb, True)]
    L += ["", "p is floored at 1/1001 (1000 replicates) before Holm.\n"]
    if has_sens:
        L += [f"## Sensitivity arm {sb} (registered, outside Holm, own CI): Q5 -> Q5 + {sb}\n", *_rows(res, "sens", sb, False), ""]
    L += [f"## Subgroups of the primary block {pb} (descriptive, outside Holm)\n", *_sub(res, "primary")]
    if has_sens:
        L += ["", f"## Subgroups of the sensitivity arm {sb} (descriptive; each block uses its own payments flag)\n", *_sub(res, "sens")]
    L += ["", "## Descriptive: Q2 -> Q5 and Q2 -> Q5 + block (XGBoost, X4 tuned Q2 configuration, no new tuning)\n", f"| Outcome | Q2 -> Q5 | Q2 -> Q5 + {pb} |" + (f" Q2 -> Q5 + {sb} |" if has_sens else ""),
          "| --- | --- | --- |" + (" --- |" if has_sens else "")]
    for oid, o in res["outcomes"].items():
        L.append(f"| {oid} | {_f(o.get('q2_to_q5'))} | {_f(o.get('q2_to_q5p'))} |" + (f" {_f(o['sens'].get('q2_to_q5p'))} |" if has_sens else ""))
    L += ["", "## AP by seed (seeds 23 and 42 are robustness only)\n", "| Block | Outcome | seed | AP Q5 | AP Q5+block | r |", "| --- | --- | --- | --- | --- | --- |"]
    for name, key in [(pb, "primary"), *([(sb, "sens")] if has_sens else [])]:
        for oid, o in res["outcomes"].items():
            for sd, v in (o if key == "primary" else o["sens"])["seed_ap"].items():
                L.append(f"| {name} | {oid} | {sd} | {v['q5']:.5f} | {v['q5p']:.5f} | {v['r']:+.1%} |")
    L += ["", "## Share of the total gain of the Q5 + block model (seed 17) on the payments columns (descriptive)\n"]
    for oid, o in res["outcomes"].items():
        g = lambda b: "n/a" if b.get("gain_share_P") is None else f"{b['gain_share_P']:.1%}"  # noqa: E731
        L.append(f"- {oid}: {pb} {g(o)}" + (f", {sb} {g(o['sens'])}" if has_sens else ""))
    runs = collect(out, "runs")
    if runs:
        L += ["", "## Cost\n", "| cell | GPU-h (fit + refit) | best round | columns | device |", "| --- | --- | --- | --- | --- |"]
        for r in runs:
            L.append(f"| {r['fs']} {r['outcome']} s{r['seed']} | {r['gpu_hours']} | {r['best_round']} | {r['n_columns']} | {r['device']} |")
    pj = out / "params" / "xgb_x5.json"
    if pj.exists():
        t = json.loads(pj.read_text())
        L += ["", "| study | trials done (of 50) | cap 0.5 GPU-h hit | GPU-h | best inner-val AP | best trial |", "| --- | --- | --- | --- | --- | --- |"]
        for k, s in t["studies"].items():
            L.append(f"| {k} | {s['n_done']} | {s['cap_hit']} | {s['gpu_hours']} | {s['best_value']:.5f} | {s['best_trial']} |")
    L += ["", "## Notes\n", "- Seeds 23 and 42 are descriptive; seed 17 is the headline (as in the core).",
          "- The test (if this is the test report) scored the boosters that scored val: no retraining, no tuning on the test origins.", ""]
    return "\n".join(L)
