"""X6 reports (val and test): E1 (primary, Holm over A1, B1, B2), E2, E3, E4 (lattice). See docs/prereg/a1_x6_signal_ext.md.

E1: r_L = AP(Q5L) / AP(Q2L) - 1. Reading rule as X5: MME = +5%; "the cross-service signal persists with a long lookback" only if r_L >= +5% and the lower bound of the 95% CI > 0; no claim from a CI that
contains 0. E2 / E3 / E4 are descriptive and outside the Holm family. Refuses to run unless the GPU bootstrap gate of X4 passed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from csr.core.eval.boot import rel_stats
from csr.core.eval.gpuboot import GBoot, gpu_macro_ap, require_cuda
from csr.core.eval.multitest import holm
from csr.modules.adoption import x6_arms as A
from csr.modules.adoption import x6_lattice as LAT
from csr.modules.adoption.report_m2b import classify

MME = 0.05
GATE = Path("artifacts/x4/gate_boot.json")
X5_OUT = Path("artifacts/x5")
ARMS = ("q2", "q2l", "q5", "q5l", "q5p", "q5pr", "q5prs", "q5ps")
REUSED = {"q5": "q5", "q5p": "q5p"}  # X6 name -> X5 name (q5pn when the X5 primary block is P_noretail)


def gate_ok(gate: Path = GATE) -> bool:
    return gate.exists() and bool(json.loads(gate.read_text()).get("pass"))


def persists(r: float, lo: float) -> bool:
    """Registered rule: the cross-service signal persists iff r >= MME and the lower bound of the 95% CI is above 0."""
    return bool(r >= MME and lo > 0)


def _preds(out: Path, split: str, fs: str, oid: str, seed: int, reuse: bool, x5_dir: Path, x5_fs: str) -> pl.DataFrame | None:
    from csr.modules.adoption.experiments.x6 import preds_path

    if reuse and fs in REUSED:
        f = x5_dir / f"preds_{split}" / f"{x5_fs if fs == 'q5p' else 'q5'}_{oid}_s{seed}.parquet"
        if not f.exists():
            return None
        return pl.read_parquet(f).select("user_id", "origin", "y", "cohort", *(["has_pay"] if fs == "q5p" else []), "logit")
    f = preds_path(out, split, fs, oid, seed)
    return pl.read_parquet(f) if f.exists() else None


def load_cell(out: Path, split: str, oid: str, reuse: bool = False, x5_dir: Path = X5_OUT, x5_fs: str = "q5p", seed: int = 17, arms=ARMS) -> pl.DataFrame | None:
    """One row per (user, origin): ``s_<arm>`` for every arm that exists (same key set and labels, asserted), the block flags and, if present, the E0 flags (returning, never, lapsed)."""
    base = None
    for fs in arms:
        d = _preds(out, split, fs, oid, seed, reuse, x5_dir, x5_fs)
        if d is None:
            continue
        flags = {c: c for c in ("has_pay", "has_rcpt", "has_rev") if c in d.columns}
        if fs == "q5prs":
            flags = {"has_rcpt": "has_rcpt_s"}
        x = d.select("user_id", "origin", pl.col("y").alias("_y"), *[pl.col(c).alias(n) for c, n in flags.items() if (n not in (base.columns if base is not None else []))], pl.col("logit").alias(f"s_{fs}"))
        if base is None:
            base = d.select("user_id", "origin", "y", "cohort").join(x.drop("_y"), on=["user_id", "origin"], how="left")
            assert base.select(pl.struct("user_id", "origin").n_unique()).item() == base.height, f"{oid} {fs}: duplicated keys"
            continue
        n0 = base.height
        assert x.height == n0, f"{oid} {fs}: row count differs from the first arm"
        base = base.join(x, on=["user_id", "origin"], how="left")
        assert base.height == n0 and base[f"s_{fs}"].null_count() == 0, f"{oid} {fs}: key set differs from the first arm"
        assert (base["y"] == base["_y"]).all(), f"{oid} {fs}: labels differ from the first arm"
        base = base.drop("_y")
    if base is None:
        return None
    ff = out / "flags" / f"{split}_{oid}.parquet"
    if ff.exists():
        n0 = base.height
        base = base.join(pl.read_parquet(ff).with_columns(pl.col("origin").cast(base["origin"].dtype)), on=["user_id", "origin"], how="left")
        assert base.height == n0
    return base.with_columns(pl.lit(oid).alias("target"))


def gain_by_group(model: Path, cols_json: Path, tdom: str, prefixes: dict[str, tuple[str, ...]] | None = None) -> dict | None:
    """Share of the total gain of a booster on column groups: the units (base, U1 .. U5) and, for ``prefixes``, name prefixes (e.g. matched and category columns of R)."""
    if not model.exists() or not cols_json.exists():
        return None
    import xgboost as xgb

    cols = json.loads(cols_json.read_text())["columns"]
    b = xgb.Booster()
    b.load_model(str(model))
    sc = b.get_score(importance_type="total_gain")
    tot = sum(sc.values())
    if tot <= 0:
        return None
    by = {}
    for k, v in sc.items():
        c = cols[int(k[1:])]
        by[A.unit_of(c, tdom)] = by.get(A.unit_of(c, tdom), 0.0) + v / tot
    extra = {n: sum(v for k, v in sc.items() if cols[int(k[1:])].startswith(p)) / tot for n, p in (prefixes or {}).items()}
    return {"units": by, "extra": extra}


def _stat(point, reps, ix, a: str, b: str, m: str = "all") -> dict:
    ia, ib = ix[(m, a)], ix[(m, b)]
    st = rel_stats(point[ia], point[ib], reps[:, ia], reps[:, ib])
    st["class"] = classify(st["r"], st["r_lo"], st["r_hi"], st["r_lo90"], st["r_hi90"], MME)
    st["persists"] = persists(st["r"], st["r_lo"])
    return st


def _diff_of_r(point, reps, ix, a1: str, b1: str, a2: str, b2: str, m: str = "all") -> dict:
    """r(a1 -> b1) - r(a2 -> b2) in percentage points with a percentile CI on the shared replicates."""
    r1 = reps[:, ix[(m, b1)]] / reps[:, ix[(m, a1)]] - 1
    r2 = reps[:, ix[(m, b2)]] / reps[:, ix[(m, a2)]] - 1
    d = (r1 - r2)
    d0 = (point[ix[(m, b1)]] / point[ix[(m, a1)]] - 1) - (point[ix[(m, b2)]] / point[ix[(m, a2)]] - 1)
    return {"diff_pp": float(d0 * 100), "lo_pp": float(np.nanpercentile(d, 2.5) * 100), "hi_pp": float(np.nanpercentile(d, 97.5) * 100)} if np.isfinite(d).any() else {"diff_pp": float("nan"), "lo_pp": float("nan"), "hi_pp": float("nan")}


def _masks(df: pl.DataFrame) -> dict[str, np.ndarray]:
    m = {"naive": df["cohort"].to_numpy() == "naive"}
    if "returning" in df.columns:
        ret = df["returning"].to_numpy() == 1
        m |= {"true_first": ~ret, "never": df["never"].to_numpy() == 1, "lapsed": df["lapsed"].to_numpy() == 1}
    for k, c in (("rcpt", "has_rcpt"), ("pay", "has_pay"), ("rev", "has_rev")):
        if c in df.columns:
            m[k], m[f"no_{k}"] = df[c].to_numpy() == 1, df[c].to_numpy() != 1
    if "has_rcpt_s" in df.columns:
        m["rcpt_s"], m["no_rcpt_s"] = df["has_rcpt_s"].to_numpy() == 1, df["has_rcpt_s"].to_numpy() != 1
    return m


def build(out: Path, split: str, n_boot: int = 1000, seed: int = 17, outcomes=A.OUTCOMES, primary_rcpt: str = "R", diag: dict | None = None, reuse: bool = False, x5_dir: Path = X5_OUT,
          x5_fs: str = "q5p", coverage: dict | None = None, cluster_info: dict | None = None, lattice: bool = True, force_fallback: bool = False) -> dict:
    require_cuda()
    assert gate_ok(), "no CI is reported: the GPU bootstrap gate (artifacts/x4/gate_boot.json) has not passed"
    res: dict = {"split": split, "n_boot": n_boot, "gpu_seed": seed, "outcomes": {}, "primary_rcpt": primary_rcpt, "sensitivity_rcpt": "R_nocat" if primary_rcpt == "R" else "R", "diagnostic": diag,
                 "reuse_x5": reuse, "coverage": coverage, "cluster_info": cluster_info}
    for oid in outcomes:
        df = load_cell(out, split, oid, reuse, x5_dir, x5_fs, seed)
        if df is None:
            res["outcomes"][oid] = {"missing": "no arm has a score"}
            continue
        arms = [a for a in ARMS if f"s_{a}" in df.columns]
        cols = [f"s_{a}" for a in arms]
        masks = _masks(df)
        bt = GBoot(df, cols, masks)
        pairs = [(m, c) for m in ("all", *masks) for c in cols]
        point, reps = bt.run(pairs, n_boot, seed)
        ix = {p: i for i, p in enumerate(pairs)}
        y = df["y"].to_numpy().astype(np.float64)
        have = set(arms)
        tdom = {"A1": "retail", "B1": "marketplace", "B2": "offers"}[oid]

        def st(a, b, m="all", have=have, point=point, reps=reps, ix=ix):
            return _stat(point, reps, ix, f"s_{a}", f"s_{b}", m) if {a, b} <= have and (m, f"s_{a}") in ix else None

        o: dict = {"n": df.height, "positives": int(y.sum()), "pos_naive": int(y[masks["naive"]].sum()), "arms": arms, "ap": {a: float(point[ix[("all", f"s_{a}")]]) for a in arms}}
        o["r_L"] = st("q2l", "q5l")
        o["r_short"] = st("q2", "q5")
        o["r_L_minus_r_short"] = _diff_of_r(point, reps, ix, "s_q2l", "s_q5l", "s_q2", "s_q5") if {"q2l", "q5l", "q2", "q5"} <= have else None
        o["r_L_sub"] = {m: st("q2l", "q5l", m) for m in ("naive", "never", "lapsed", "true_first") if m in masks}
        o["nonstationarity"] = {"q2l_over_q2": st("q2", "q2l"), "q5l_over_q5": st("q5", "q5l")}
        o["r_R"], o["r_R_sens"] = st("q5p", "q5pr"), st("q5p", "q5prs")
        o["r_R_sub"] = {m: st("q5p", "q5pr", m) for m in ("naive", "rcpt", "no_rcpt") if m in masks}
        o["r_R_sens_sub"] = {m: st("q5p", "q5prs", m) for m in ("rcpt_s", "no_rcpt_s") if m in masks}
        o["r_S"] = st("q5p", "q5ps")
        o["r_S_sub"] = {m: st("q5p", "q5ps", m) for m in ("naive", "pay", "no_pay") if m in masks}
        o["share_rows"] = {k: float(masks[k].mean()) for k in ("rcpt", "pay", "rev") if k in masks}
        o["subgroup_counts"] = {k: {"rows": int(v.sum()), "pos": int(y[v].sum())} for k, v in masks.items()}
        o["seed_ap"] = {}
        for sd in A.SEEDS:
            row = {}
            for a in arms:
                d = _preds(out, split, a, oid, sd, reuse, x5_dir, x5_fs)
                if d is not None:
                    row[a] = float(gpu_macro_ap(d["y"].to_numpy(), d["logit"].to_numpy(), d["origin"].to_numpy()))
            if row:
                o["seed_ap"][str(sd)] = row
        from csr.modules.adoption.experiments.x6 import model_path

        o["gain_q5l"] = gain_by_group(model_path(out, "q5l", oid, 17), out / "columns" / f"q5l_{oid}.json", tdom)
        o["gain_q5pr"] = gain_by_group(model_path(out, "q5pr", oid, 17), out / "columns" / f"q5pr_{oid}.json", tdom, {"matched": ("rcpt__n_m_",), "category": ("rcpt__cat",)})
        if lattice:
            o["lattice"] = lattice_block(out, split, oid, n_boot, seed, force_fallback)
        res["outcomes"][oid] = o
        del df, bt, reps
    done = [oid for oid in outcomes if res["outcomes"].get(oid, {}).get("r_L")]
    adj = holm([res["outcomes"][o]["r_L"]["p"] for o in done]) if done else []
    for o, q in zip(done, adj, strict=True):
        res["outcomes"][o]["r_L"]["p_holm"] = q
    res["holm_family_size"] = len(done)
    return res


def lattice_block(out: Path, split: str, oid: str, n_boot: int, seed: int, force_fallback: bool = False) -> dict | None:
    """E4 for one outcome: macro AP of the 32 subsets, exact Shapley values and interaction indices, CI by the paired bootstrap on all 32 columns in one pass; if the GPU cannot hold them
    (CUDA out of memory) the registered fallback bootstraps the 10 paired contrasts only (Shapley and interactions as points)."""
    from csr.modules.adoption.experiments.x6 import preds_path

    frames = []
    for m in range(32):
        f = preds_path(out, split, A.lattice_name(m), oid, 17)
        if not f.exists():
            return None
        d = pl.read_parquet(f).select("user_id", "origin", "y", pl.col("logit").alias(f"s{m}"))
        frames.append(d if m == 0 else d.select("user_id", "origin", f"s{m}"))
    df = frames[0]
    for f in frames[1:]:
        n0 = df.height
        df = df.join(f, on=["user_id", "origin"], how="left")
        assert df.height == n0 and df[f.columns[-1]].null_count() == 0, f"{oid}: lattice key sets differ"
    df = df.with_columns(pl.lit(oid).alias("target"))
    y, org = df["y"].to_numpy(), df["origin"].to_numpy()
    v0 = np.array([float(gpu_macro_ap(y, df[f"s{m}"].to_numpy(), org)) for m in range(32)])
    res: dict = {"v": v0.tolist(), "shapley": LAT.shapley(v0).tolist(), "interaction": LAT.interaction(v0).tolist(), "pairwise": LAT.pairwise(v0).tolist(), "efficiency_gap": float(LAT.shapley(v0).sum() - (v0[31] - v0[0])),
                 "contrasts": {k: float(v) for k, v in LAT.contrasts(v0).items()}}
    mode = "fallback" if force_fallback else "full"
    if mode == "full":
        bt = None
        try:
            import torch

            bt = GBoot(df, [f"s{m}" for m in range(32)], None)
            _, reps = bt.run([("all", f"s{m}") for m in range(32)], n_boot, seed)
            res["shapley_ci"] = [list(map(float, a)) for a in LAT.ci(LAT.shapley(reps))]
            res["interaction_ci"] = [np.asarray(a).tolist() for a in LAT.ci(LAT.interaction(reps))]
            res["n_boot"] = n_boot
            cr = LAT.contrasts(reps)
            res["contrasts_ci"] = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in cr.items()}
        except (RuntimeError, MemoryError) as e:  # torch.cuda.OutOfMemoryError is a RuntimeError
            if "out of memory" not in str(e).lower() and not isinstance(e, MemoryError):
                raise
            mode = "fallback"
            res["fallback_reason"] = f"{type(e).__name__}: {str(e)[:200]}"
        if mode == "fallback":  # outside the except block: the traceback (which holds the frames of the 32-column bootstrap) is gone, so its GPU tensors can be freed before the 12-column fallback
            bt = None
            import gc

            gc.collect()
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
    if mode == "fallback":
        ms = LAT.contrast_masks()
        bt = GBoot(df, [f"s{m}" for m in ms], None)
        _, reps12 = bt.run([("all", f"s{m}") for m in ms], n_boot, seed)
        full = np.full((n_boot, 32), np.nan)
        for j, m in enumerate(ms):
            full[:, m] = reps12[:, j]
        cr = LAT.contrasts(full)
        res["contrasts_ci"] = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in cr.items()}
        res["n_boot"] = n_boot
        res.pop("shapley_ci", None)
        res.pop("interaction_ci", None)
    res["boot_mode"] = mode
    return res


# ------------------------------------------------------------------------------------------------ rendering
def _f(x: dict | None) -> str:
    return "n/a" if not x or x["r"] != x["r"] else f"{x['r']:+.1%} [{x['r_lo']:+.1%}, {x['r_hi']:+.1%}]"


def _pp(x: dict | None) -> str:
    return "n/a" if not x or x["diff_pp"] != x["diff_pp"] else f"{x['diff_pp']:+.1f} [{x['lo_pp']:+.1f}, {x['hi_pp']:+.1f}]"


def _row(oid: str, o: dict, key: str, extra: str = "") -> str:
    s = o.get(key)
    if not s:
        return f"| {oid} | n/a | n/a | n/a | n/a | n/a |"
    return f"| {oid} | {_f(s)} | [{s['r_lo90']:+.1%}, {s['r_hi90']:+.1%}] | {s['p']:.3f} | {s['class']['practical']} | {extra or ('yes' if s['persists'] else 'no')} |"


def render(res: dict, out: Path, val: dict | None = None, e0b: str | None = None, costs: dict | None = None) -> str:
    sp, O = res["split"], res["outcomes"]
    pr, sr = res["primary_rcpt"], res["sensitivity_rcpt"]
    L = [f"# X6 on {sp}: long lookback, reviews, receipts, pseudo-sectors and a source lattice (XGBoost-GPU, seed 17 headline, GPU bootstrap)\n",
         f"Prereg: `docs/prereg/a1_x6_signal_ext.md` (tag `a1-x6-prereg`). {res['n_boot']} paired user-cluster replicates (torch GPU, seed {res['gpu_seed']}); MME = +5%. E1 is the only confirmatory family "
         f"(Holm over {res['holm_family_size']} outcomes); E2, E3, E4 and every subgroup, secondary and difference are descriptive. No claim is stated from a CI that contains 0.\n"]
    if res.get("reuse_x5"):
        L.append("`q5` and `q5p` are the X5 arms as saved (params, boosters, predictions; no rescoring): the identity checks of section 10 passed (`artifacts/x6/reuse_check.json`).\n")
    else:
        L.append("`q5` and `q5p` were re-tuned and refitted by X6 (the identity checks of section 10 did not pass).\n")
    if val and sp == "test":
        v = val["outcomes"].get("A1", {}).get("r_L")
        L.append("Val result for reference (headline A1, r_L): " + _f(v) + ".\n")
    L += ["## E1 (PRIMARY): r_L = AP(Q5L) / AP(Q2L) - 1, Holm over A1, B1, B2\n", "Q2L = Q2 + L(target); Q5L = Q5 + V + L(target) + L(sources). The signal persists with a long lookback only if r_L >= +5% and the lower bound of the 95% CI > 0.\n",
          "| Outcome | AP Q2L | AP Q5L | r_L [95% CI] | 90% CI | p | p Holm | reading | persists (r >= 5%, lb > 0) |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for oid, o in O.items():
        s = o.get("r_L")
        if not s:
            L.append(f"| {oid} | n/a | n/a | n/a | n/a | n/a | n/a | arm missing | n/a |")
            continue
        L.append(f"| {oid}{' (headline)' if oid == 'A1' else ''} | {o['ap']['q2l']:.5f} | {o['ap']['q5l']:.5f} | {_f(s)} | [{s['r_lo90']:+.1%}, {s['r_hi90']:+.1%}] | {s['p']:.3f} | {s.get('p_holm', float('nan')):.3f} | "
                 f"{s['class']['practical']} | {'yes' if s['persists'] else 'no'} |")
    L += ["", "### E1 secondary (descriptive, outside Holm)\n", "| Outcome | r_short = AP(Q5)/AP(Q2) - 1 | r_L - r_short (points) | r_L naive | r_L never | r_L lapsed | r_L true-first |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for oid, o in O.items():
        sub = o.get("r_L_sub", {})
        L.append(f"| {oid} | {_f(o.get('r_short'))} | {_pp(o.get('r_L_minus_r_short'))} | {_f(sub.get('naive'))} | {_f(sub.get('never'))} | {_f(sub.get('lapsed'))} | {_f(sub.get('true_first'))} |")
    L += ["", "Non-stationarity of L (descriptive, same bootstrap, no extra fits): the gain of the long windows over the arm without them.\n", "| Outcome | AP(Q2L)/AP(Q2) - 1 | AP(Q5L)/AP(Q5) - 1 |", "| --- | --- | --- |"]
    for oid, o in O.items():
        n = o.get("nonstationarity", {})
        L.append(f"| {oid} | {_f(n.get('q2l_over_q2'))} | {_f(n.get('q5l_over_q5'))} |")
    L += ["", "Share of the total gain of the Q5L booster (seed 17) by unit (descriptive): base = act, tgt, L(target); U1, U2 = core source columns and L of the two other domains; U3 = V and reviews L.\n"]
    for oid, o in O.items():
        g = o.get("gain_q5l")
        L.append(f"- {oid}: " + ("n/a" if not g else ", ".join(f"{k} {v:.1%}" for k, v in sorted(g["units"].items()))))
    L += ["", "Coverage of the L windows per origin (rows and users of the sample users with at least one event in the window):\n"]
    cov = (res.get("coverage") or {}).get("long_v1")
    if cov:
        keys = [k for k in cov[0] if k.startswith("rows__")]
        L += ["| origin | " + " | ".join(k.replace("rows__", "") for k in keys) + " |", "| --- | " + " | ".join("---" for _ in keys) + " |"]
        for c in cov:
            L.append(f"| {c['origin']} ({c['tier']}) | " + " | ".join(f"{c[k]:,} rows / {c[k.replace('rows__', 'users__')]:,} users" for k in keys) + " |")
    else:
        L.append("n/a")
    L += ["", "## E2 (descriptive): receipts, r_R = AP(Q5 + P + R*) / AP(Q5 + P) - 1\n", f"Primary receipts block **{pr}** (decided by the registered diagnostic, `docs/results/x6_leak_diagnostic.md`); sensitivity arm {sr}. "
          "No \"adds value\" claim is made; p is unadjusted.\n"]
    d = res.get("diagnostic") or {}
    if d.get("computed"):
        L.append(f"Diagnostic: {d['share_pos']:.2%} of the A1 positives against {d['share_neg']:.2%} of the negatives, RR {d['rr']:.2f} [{d['rr_lo']:.2f}, {d['rr_hi']:.2f}] -> {pr} is primary.\n")
    elif d:
        L.append(f"Diagnostic not computed: {d.get('reason', '')}\n")
    L += [f"| Outcome | r_R, primary ({pr}) [95% CI] | 90% CI | p (unadjusted) | reading | persists-style rule (descriptive) |", "| --- | --- | --- | --- | --- | --- |"]
    for oid, o in O.items():
        L.append(_row(oid, o, "r_R"))
    L += ["", f"Sensitivity arm ({sr}):\n", "| Outcome | r_R [95% CI] | 90% CI | p (unadjusted) | reading | rule |", "| --- | --- | --- | --- | --- | --- |"]
    for oid, o in O.items():
        L.append(_row(oid, o, "r_R_sens"))
    L += ["", "| Outcome | share of rows with a receipt in W | r_R naive | r_R with receipt | r_R without receipt | gain share on matched (n_m_*) / category columns |", "| --- | --- | --- | --- | --- | --- |"]
    for oid, o in O.items():
        sub, g = o.get("r_R_sub", {}), (o.get("gain_q5pr") or {}).get("extra")
        L.append(f"| {oid} | {o.get('share_rows', {}).get('rcpt', float('nan')):.1%} | {_f(sub.get('naive'))} | {_f(sub.get('rcpt'))} | {_f(sub.get('no_rcpt'))} | " + ("n/a" if not g else f"{g['matched']:.1%} / {g['category']:.1%}") + " |")
    L += ["", "Coverage of R per origin (rows, users, thin days inside the window):\n"]
    cr = (res.get("coverage") or {}).get("rcpt_v1")
    L += (["| origin | rows in W | users with a row | thin days in W |", "| --- | --- | --- | --- |"] + [f"| {c['origin']} ({c['tier']}) | {c['rows']:,} | {c['users_with_rows']:,} | {c.get('thin_days', 'n/a')} |" for c in cr]) if cr else ["n/a"]
    L += ["", "## E3 (descriptive, sensitivity): pseudo-sectors, r_S = AP(Q5 + P + S) / AP(Q5 + P) - 1\n", "| Outcome | r_S [95% CI] | 90% CI | p (unadjusted) | reading | r_S naive | r_S with payments |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for oid, o in O.items():
        s, sub = o.get("r_S"), o.get("r_S_sub", {})
        L.append(f"| {oid} | {_f(s)} | " + (f"[{s['r_lo90']:+.1%}, {s['r_hi90']:+.1%}] | {s['p']:.3f} | {s['class']['practical']}" if s else "n/a | n/a | n/a") + f" | {_f(sub.get('naive'))} | {_f(sub.get('pay'))} |")
    ci = res.get("cluster_info")
    if ci:
        L += ["", f"Cluster sizes (K = {ci.get('k')}, sha256 `{str(ci.get('sha256'))[:12]}`): {ci.get('kmeans', {}).get('sizes')}"]
    L += ["", "## E4 (descriptive): source lattice, exact Shapley values of macro AP over the 5 units (conditional on the shared `act__*` block)\n"]
    names = ["U1", "U2", "U3", "U4", "U5"]
    for oid, o in O.items():
        lat = o.get("lattice")
        if not lat:
            L.append(f"- {oid}: lattice not available.")
            continue
        tot = lat["v"][31] - lat["v"][0]
        L += [f"### {oid}: base AP(Q2L-node) {lat['v'][0]:.5f}, all units {lat['v'][31]:.5f}, difference {tot:+.5f} (bootstrap mode: **{lat['boot_mode']}**)\n", "| unit | Shapley value | share of the total | 95% CI |", "| --- | --- | --- | --- |"]
        for i, nm in enumerate(names):
            sci = lat.get("shapley_ci")
            L.append(f"| {nm} | {lat['shapley'][i]:+.5f} | {lat['shapley'][i] / tot if tot else float('nan'):.1%} | " + (f"[{sci[0][i]:+.5f}, {sci[1][i]:+.5f}]" if sci else "point only (fallback)") + " |")
        L += ["", "| contrast | value | 95% CI |", "| --- | --- | --- |"] + [f"| {k} | {v:+.5f} | [{lat['contrasts_ci'][k][0]:+.5f}, {lat['contrasts_ci'][k][1]:+.5f}] |" for k, v in lat["contrasts"].items()]
        L += ["", "Shapley interaction index (positive = synergy, negative = redundancy) and plain pairwise term, pairs of units:\n", "| pair | interaction index | pairwise v(ij)-v(i)-v(j)+v(base) |", "| --- | --- | --- |"]
        for i in range(5):
            for j in range(i + 1, 5):
                L.append(f"| {names[i]}-{names[j]} | {lat['interaction'][i][j]:+.6f} | {lat['pairwise'][i][j]:+.6f} |")
        L.append("")
    L += ["", "## AP by seed (seeds 23 and 42 are robustness only)\n", "| Outcome | seed | " + " | ".join(ARMS) + " |", "| --- | --- | " + " | ".join("---" for _ in ARMS) + " |"]
    for oid, o in O.items():
        for sd, row in o.get("seed_ap", {}).items():
            L.append(f"| {oid} | {sd} | " + " | ".join(f"{row[a]:.5f}" if a in row else "n/a" for a in ARMS) + " |")
    L += ["", "## Counts of rows and positives per subgroup (seed-17 rows)\n"]
    for oid, o in O.items():
        L.append(f"- {oid}: all {o.get('n', 0):,} rows / {o.get('positives', 0):,} positives; " + ", ".join(f"{k} {v['rows']:,} / {v['pos']:,}" for k, v in o.get("subgroup_counts", {}).items()))
    if costs:
        L += ["", "## Cost\n", f"GPU-hours so far (tuning + fits): {costs.get('gpu_hours')}; stage wall times and peak RSS (each timed stage ran alone): "] + [f"- {k}: {v['wall_s']} s, peak RSS {v['peak_rss_gb']} GB" for k, v in costs.get("stages", {}).items()]
    if e0b:
        L += ["", "## E0b (descriptive re-analysis of the already saved core predictions; the test was read before)\n", e0b]
    L += ["", "## Notes\n", "- Seeds 23 and 42 are descriptive; seed 17 is the headline.", "- The test (if this is the test report) scored the boosters that scored val: no retraining, no tuning on the test origins.", ""]
    return "\n".join(L)
