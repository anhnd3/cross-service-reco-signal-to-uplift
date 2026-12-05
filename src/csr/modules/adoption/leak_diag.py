"""X5 amendment 1 (docs/prereg/a1_x5_amendment_1.md): retail-brand leakage diagnostic at the TRAIN origins, the decision rule and the report.

No model, no feature table, no val / gap / test origin, no payment of day >= 1234. For A1 the brand set is the retail catalogue, for B2 (descriptive) the offers catalogue.
Quantities per (user, origin) row: ``c24`` / ``c48`` = a payment in the set in [c - 24 h, c) / [c - 48 h, c), c = origin - g (inside the feature window, same c for everybody);
``o24`` / ``o48`` = [p - 24 h, p) / [p - 48 h, p) with p = the first order (positives) or a matched random time point (negatives: drawn from the offsets o - t of the positives of the same
origin); ``o24f`` / ``o48f`` = the same windows cut at c (inside the feature window). Risk ratio = share(positives) / share(negatives), user-cluster bootstrap.
Decision (amendment section 4): A1 RR(c24) >= 3 and its 95% CI lower bound >= 2 -> P_noretail is primary; otherwise (or if not computable) P.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from csr.core.time.windows import DAY_US, HOUR_US
from csr.modules.adoption.payments import day_file

METRICS = ("c24", "c48", "o24", "o48", "o24f", "o48f")
TIER, UHASH_LT = "S2", 20
N_BOOT, SEED = 1000, 17
RR_MIN, LB_MIN = 3.0, 2.0
BINS_H = (12, 24, 48, 72, 168, 720, float("inf"))
OUTCOME_SET = {"A1": ("retail", 0), "B2": ("offers", 1)}  # outcome -> (brand set, k of the matched-point rng)
DIAG_KEYS = ("user_id", "origin", "y", *METRICS, "gap_h")


def day_range(cfg) -> tuple[int, int]:
    """First and last payment day file needed: the window start of the first train origin .. the last day of the horizon of the last train origin (all before the first val origin)."""
    tr = list(cfg.cal.train)
    lo = int((cfg.win.cutoff_us(min(tr)) - cfg.win.W_days * DAY_US) // DAY_US)
    hi = max(tr) + cfg.win.H_days - 1
    assert hi < min(cfg.cal.val) and not set(tr) & (set(cfg.cal.val) | set(cfg.cal.gap) | set(cfg.cal.test)), "the diagnostic reads train origins only"
    return lo, hi


def read_events(pay_root: Path, lo: int, hi: int, sets: dict[str, list[int]], uhash_lt: int = UHASH_LT) -> pl.DataFrame:
    """user_id, ts, retail (bool), offers (bool): the payments of the S2 users whose brand is in the retail or the offers set, days lo..hi."""
    files = [day_file(pay_root, d) for d in range(lo, hi + 1)]
    miss = [f.name for f in files if not f.exists()]
    if miss:
        raise FileNotFoundError(f"payments day files missing: {miss[:3]}")
    both = sorted(set(sets["retail"]) | set(sets["offers"]))
    return (pl.scan_parquet([str(f) for f in files]).filter((pl.col("uhash") < uhash_lt) & pl.col("brand_id").is_in(both).fill_null(False))
            .select("user_id", "ts", pl.col("brand_id").is_in(sets["retail"]).alias("retail"), pl.col("brand_id").is_in(sets["offers"]).alias("offers")).collect(engine="streaming"))


def origin_rows(s: pl.DataFrame, first_ts: pl.DataFrame, ev: pl.DataFrame, t: int, c: int, W_days: int, H_days: int, rng: np.random.Generator, origin: int) -> pl.DataFrame:
    """One origin. ``s``: user_id, y_strict (sorted by user_id); ``first_ts``: user_id, first_ts (the first outcome); ``ev``: user_id, ts of the payments of the brand set."""
    s = s.join(first_ts, on="user_id", how="left", maintain_order="left")
    y = s["y_strict"].to_numpy()
    assert s["y_strict"].null_count() == 0, f"origin {origin}: y_strict has nulls"
    fts = s["first_ts"].fill_null(0).to_numpy()
    pos = y == 1
    if not pos.any():
        raise ValueError(f"origin {origin}: no positive")
    assert ((fts[pos] >= t) & (fts[pos] < t + H_days * DAY_US)).all(), f"origin {origin}: a positive has its first outcome outside [t, t + H)"
    p = np.where(pos, fts, t + rng.choice(fts[pos] - t, size=len(s)))
    rows = pl.DataFrame({"user_id": s["user_id"], "y": pl.Series(y.astype(np.int8)), "p": pl.Series(p.astype(np.int64))})
    ev = ev.filter((pl.col("ts") >= c - W_days * DAY_US) & (pl.col("ts") < t + H_days * DAY_US)).select("user_id", "ts")
    ts, pp = pl.col("ts"), pl.col("p")
    h24, h48 = 24 * HOUR_US, 48 * HOUR_US
    agg = (rows.lazy().join(ev.lazy(), on="user_id", how="inner").group_by("user_id").agg(
        ((ts >= c - h24) & (ts < c)).any().alias("c24"), ((ts >= c - h48) & (ts < c)).any().alias("c48"),
        ((ts >= pp - h24) & (ts < pp)).any().alias("o24"), ((ts >= pp - h48) & (ts < pp)).any().alias("o48"),
        ((ts >= pp - h24) & (ts < pp) & (ts < c)).any().alias("o24f"), ((ts >= pp - h48) & (ts < pp) & (ts < c)).any().alias("o48f"),
        ts.filter((ts >= c - W_days * DAY_US) & (ts < c)).max().alias("last_c")).collect(engine="streaming"))
    out = rows.join(agg, on="user_id", how="left", maintain_order="left")
    return out.with_columns(*[pl.col(m).fill_null(False) for m in METRICS], ((pl.col("p") - pl.col("last_c")) / HOUR_US).cast(pl.Float64).alias("gap_h"),
                            pl.lit(origin, dtype=pl.Int32).alias("origin")).select(*DIAG_KEYS)


def _q(a: np.ndarray) -> dict:
    if not len(a):
        return {"n": 0}
    return {"n": int(len(a)), **{f"p{q}": float(np.percentile(a, q)) for q in (5, 25, 50, 75, 95)},
            "bins_h": {f"[{lo},{hi})": int(((a >= lo) & (a < hi)).sum()) for lo, hi in zip(BINS_H[:-1], BINS_H[1:], strict=True)}}


def summarize(rows: pl.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Shares and risk ratios per quantity from rows (user_id, y, METRICS bool, gap_h), with a user-cluster percentile bootstrap (one weight vector per replicate for all quantities)."""
    y = rows["y"].to_numpy() == 1
    users, inv = np.unique(rows["user_id"].to_numpy(), return_inverse=True)
    n_users = len(users)
    cols = [y.astype(np.float64), (~y).astype(np.float64)]
    for m in METRICS:
        f = rows[m].to_numpy().astype(bool)
        cols += [(f & y).astype(np.float64), (f & ~y).astype(np.float64)]
    mat = np.stack([np.bincount(inv, weights=v, minlength=n_users) for v in cols], axis=1)
    tot = mat.sum(axis=0)
    rng = np.random.default_rng(seed)
    reps = np.empty((n_boot, len(cols)))
    for b in range(n_boot):
        reps[b] = np.bincount(rng.integers(0, n_users, n_users), minlength=n_users).astype(np.float64) @ mat

    def rr(v: np.ndarray, j: int) -> float | np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return (v[..., 2 + 2 * j] / v[..., 0]) / (v[..., 3 + 2 * j] / v[..., 1])

    out: dict = {"n_rows": int(len(rows)), "n_users": int(n_users), "n_pos": int(tot[0]), "n_neg": int(tot[1]), "metrics": {}}
    for j, m in enumerate(METRICS):
        r, rb = float(rr(tot, j)), rr(reps, j)
        fin = rb[np.isfinite(rb)]
        out["metrics"][m] = {"k_pos": int(tot[2 + 2 * j]), "n_pos": int(tot[0]), "share_pos": float(tot[2 + 2 * j] / tot[0]), "k_neg": int(tot[3 + 2 * j]), "n_neg": int(tot[1]), "share_neg": float(tot[3 + 2 * j] / tot[1]),
                             "rr": r, "rr_lo": float(np.percentile(fin, 2.5)) if len(fin) else float("nan"), "rr_hi": float(np.percentile(fin, 97.5)) if len(fin) else float("nan"), "n_boot": n_boot, "n_nonfinite_boot": int(n_boot - len(fin))}
    g = rows["gap_h"].to_numpy()
    out["gap_h"] = {"pos": _q(g[y & np.isfinite(g)]), "neg": _q(g[~y & np.isfinite(g)])}
    return out


def run_diagnostic(store, cfg, pay_root: Path, sets: dict[str, list[int]], n_boot: int = N_BOOT, seed: int = SEED, outcomes=("A1", "B2"), tier: str = TIER, uhash_lt: int = UHASH_LT, log=print) -> dict:
    from csr.modules.adoption.pipeline import sample_path

    lo, hi = day_range(cfg)
    t0 = time.perf_counter()
    ev = read_events(pay_root, lo, hi, sets, uhash_lt)
    assert ev.height == 0 or int(ev["ts"].max()) < (hi + 1) * DAY_US
    log(f"leak diagnostic: {ev.height:,} payments at retail or offers brands, days {lo}..{hi}, {time.perf_counter() - t0:.0f} s")
    fo_all = pl.read_parquet(store.index_dir / "first_outcome_dev.parquet", columns=["outcome_id", "user_id", "first_ts"])  # scope dev: events of days < 1264 only
    res: dict = {"scope": {"tier": tier, "origins": list(cfg.cal.train), "payment_days": [lo, hi], "first_outcome_index": "first_outcome_dev", "n_boot": n_boot, "seed": seed, "g_hours": cfg.win.embargo_hours,
                           "W_days": cfg.win.W_days, "H_days": cfg.win.H_days, "payments_at_sets": ev.height}}
    for oid in outcomes:
        dom, k = OUTCOME_SET[oid]
        e = ev.filter(pl.col(dom)).select("user_id", "ts")
        fo = fo_all.filter(pl.col("outcome_id") == oid).select("user_id", "first_ts")
        parts = []
        for d in cfg.cal.train:
            s = pl.read_parquet(sample_path(store, tier, cfg, oid, d), columns=["user_id", "y_strict"])
            parts.append(origin_rows(s, fo, e, cfg.win.origin_us(d), cfg.win.cutoff_us(d), cfg.win.W_days, cfg.win.H_days, np.random.default_rng([seed, d, k]), d))
        rows = pl.concat(parts)
        r = summarize(rows, n_boot, seed)
        r["brand_set"] = dom
        res[oid] = r
        m = r["metrics"]["c24"]
        log(f"leak diagnostic {oid} ({dom}): c24 positives {m['k_pos']}/{m['n_pos']} = {m['share_pos']:.2%}, negatives {m['k_neg']}/{m['n_neg']} = {m['share_neg']:.2%}, RR {m['rr']:.2f} [{m['rr_lo']:.2f}, {m['rr_hi']:.2f}]")
    res["wall_s"] = round(time.perf_counter() - t0, 1)
    return res


# ------------------------------------------------------------------------------------------------ decision
def decide(diag: dict | None, reason: str = "") -> dict:
    """The registered rule: A1 RR(c24) >= 3 and its 95% CI lower bound >= 2 -> P_noretail primary; otherwise, and whenever the diagnostic is not computable, P stays primary."""
    if not diag or "A1" not in diag:
        return {"primary_block": "P", "computed": False, "reason": f"the diagnostic could not be computed ({reason or 'no result file'}): P stays primary, P_noretail is the sensitivity arm (amendment 1 section 4)"}
    m = diag["A1"]["metrics"]["c24"]
    rr, lo = m["rr"], m["rr_lo"]
    if not (np.isfinite(rr) and np.isfinite(lo)) or m["n_pos"] == 0 or m["n_neg"] == 0:
        return {"primary_block": "P", "computed": False, "reason": f"risk ratio or its lower bound is not finite (RR {rr}, lower {lo}): P stays primary, P_noretail is the sensitivity arm (amendment 1 section 4)"}
    hit = bool(rr >= RR_MIN and lo >= LB_MIN)
    return {"primary_block": "P_noretail" if hit else "P", "computed": True, "rr": rr, "rr_lo": lo, "rr_hi": m["rr_hi"], "share_pos": m["share_pos"], "share_neg": m["share_neg"],
            "rule": f"RR(c24) >= {RR_MIN:g} and 95% CI lower bound >= {LB_MIN:g} -> P_noretail primary",
            "reason": (f"A1: {m['share_pos']:.2%} of the positives and {m['share_neg']:.2%} of the negatives have a retail-brand payment in the last 24 h before origin - g: RR {rr:.2f} [{lo:.2f}, {m['rr_hi']:.2f}] "
                       + ("meets the registered rule (RR >= 3 and lower bound >= 2): P_noretail is the primary block, P is the sensitivity arm" if hit else
                          "does not meet the registered rule (RR >= 3 and lower bound >= 2): P stays the primary block, P_noretail is the sensitivity arm"))}


# ------------------------------------------------------------------------------------------------ report
def _pct(x: float) -> str:
    return f"{x:.2%}"


def render_md(diag: dict | None, dec: dict) -> str:
    L = ["# X5 leakage diagnostic (amendment 1) and the primary-block decision\n",
         "Registered in `docs/prereg/a1_x5_amendment_1.md` (tag `a1-x5-amend1`) before any X5 result. Train origins 1150 to 1220 only, tier S2, no model, no val / gap / test origin. "
         "A1 uses the 8 retail-catalogue brands, B2 (descriptive) the 5,683 offers-catalogue brands.\n", f"## Decision: **{dec['primary_block']}** is the primary block\n", dec["reason"] + "\n"]
    if not diag or "A1" not in diag:
        return "\n".join(L + ["The diagnostic was not computed; nothing else to report.", ""])
    sc = diag["scope"]
    L += [f"Rule: {dec.get('rule', '')}. Origins {sc['origins'][0]}..{sc['origins'][-1]} ({len(sc['origins'])}), payments of days {sc['payment_days'][0]}..{sc['payment_days'][1]}, {sc['n_boot']} user-cluster bootstrap "
          f"replicates (seed {sc['seed']}), percentile 95% CI. Wall time {diag.get('wall_s')} s.\n"]
    names = {"c24": "[c-24h, c) (**decision**)", "c48": "[c-48h, c)", "o24": "[p-24h, p)", "o48": "[p-48h, p)", "o24f": "[p-24h, p) and < c", "o48f": "[p-48h, p) and < c"}
    for oid in ("A1", "B2"):
        if oid not in diag:
            continue
        r = diag[oid]
        L += [f"## {oid} ({r['brand_set']} brands): {r['n_pos']:,} positive and {r['n_neg']:,} negative rows, {r['n_users']:,} users\n",
              "p = order time (positives) or a matched random time point (negatives); c = origin - 12 h. Share = rows with at least one payment at a brand of the set in the window.\n",
              "| window | positives k / n | share pos | negatives k / n | share neg | risk ratio [95% CI] |", "| --- | --- | --- | --- | --- | --- |"]
        for m in METRICS:
            x = r["metrics"][m]
            L.append(f"| {names[m]} | {x['k_pos']:,} / {x['n_pos']:,} | {_pct(x['share_pos'])} | {x['k_neg']:,} / {x['n_neg']:,} | {_pct(x['share_neg'])} | {x['rr']:.2f} [{x['rr_lo']:.2f}, {x['rr_hi']:.2f}] |")
        L += ["", "Gap p - (last payment at a brand of the set before c, within 60 days), hours; rows that have one:\n", "| group | n | p5 | p25 | p50 | p75 | p95 | bins [h) |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for g, lab in (("pos", "positives (to the order)"), ("neg", "negatives (to the matched point)")):
            q = r["gap_h"][g]
            L.append(f"| {lab} | {q['n']:,} | " + (" | ".join(f"{q[k]:.0f}" for k in ("p5", "p25", "p50", "p75", "p95")) + " | " + ", ".join(f"{k}: {v}" for k, v in q["bins_h"].items()) if q["n"] else "- | - | - | - | - | -") + " |")
        L.append("")
    L += ["Reading: only the A1 `c24` line decides. The order-anchored lines (`o*`) show whether payments at these brands pile up just before the order (for positives) compared with a random time point; "
          "the lines cut at c are what a feature can see. B2 is descriptive.", ""]
    return "\n".join(L)


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.rename(path)
