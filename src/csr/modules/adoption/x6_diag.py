"""X6 receipts leakage diagnostic (docs/prereg/a1_x6_signal_ext.md section 7.1), mirroring X5 amendment 1 (``leak_diag``): train origins 1150 to 1220 only, tier S2, no feature table, no model.

A1: receipt rows matched to the Small retail catalogue; B1 (descriptive): rows matched to the marketplace catalogue; plus a **descriptive-only** row for A1: reviews at the 8 retail-catalogue
brands. The decision rule reads only the A1 receipts ``c24``: RR >= 3 and the 95% CI lower bound >= 2 -> R_nocat is the primary receipts block, otherwise R (also when not computable).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import polars as pl

from csr.core.hashing import uhash_v1
from csr.core.time.windows import DAY_US
from csr.modules.adoption import leak_diag as LD
from csr.modules.adoption import x6_data as D
from csr.modules.adoption.x6_blocks import rcpt_file

K_RNG = {"A1": 0, "B1": 1}  # k of numpy.random.default_rng([17, origin, k]); the reviews row of A1 uses the same stream (same matched points)
RR_MIN, LB_MIN = LD.RR_MIN, LD.LB_MIN


def read_receipt_events(root: Path, lo: int, hi: int, item_ids: pl.Series, uhash_lt: int = LD.UHASH_LT) -> pl.DataFrame:
    """user_id, ts of the receipts of the S2 users (``uhash < uhash_lt``) whose ``approximate_item_id`` is in ``item_ids``, days lo..hi (a missing day is a hard error)."""
    files = [rcpt_file(root, d) for d in range(lo, hi + 1)]
    miss = [f.name for f in files if not f.exists()]
    if miss:
        raise FileNotFoundError(f"receipt day files missing: {miss[:3]}")
    ids = pl.DataFrame({"approximate_item_id": item_ids}).lazy()
    return (pl.scan_parquet([str(f) for f in files]).filter(pl.col("uhash") < uhash_lt)
            .select(pl.col("user_id").cast(pl.Int64), pl.col("timestamp").dt.total_microseconds().alias("ts"), "approximate_item_id")
            .join(ids, on="approximate_item_id", how="semi").select("user_id", "ts").collect(engine="streaming"))


def read_review_events(lay: D.Layout, lo: int, hi: int, brands: list[int], uhash_lt: int = LD.UHASH_LT) -> pl.DataFrame:
    """user_id, ts of the reviews of the S2 users at the given brands, days lo..hi (Small reviews files)."""
    files = [lay.reviews_raw / f"{d:05d}.pq" for d in range(lo, hi + 1)]
    miss = [f.name for f in files if not f.exists()]
    if miss:
        raise FileNotFoundError(f"reviews day files missing: {miss[:3]}")
    return (pl.scan_parquet([str(f) for f in files]).select(pl.col("user_id").cast(pl.Int64), pl.col("timestamp").dt.total_microseconds().alias("ts"), pl.col("brand_id").cast(pl.Int64))
            .filter(pl.col("brand_id").is_in(brands)).with_columns(uhash_v1(pl.col("user_id")).alias("_h")).filter(pl.col("_h") < uhash_lt).select("user_id", "ts").collect(engine="streaming"))


def _rows(store, cfg, tier: str, oid: str, ev: pl.DataFrame, fo_all: pl.DataFrame, k: int, seed: int) -> pl.DataFrame:
    from csr.modules.adoption.pipeline import sample_path

    fo = fo_all.filter(pl.col("outcome_id") == oid).select("user_id", "first_ts")
    parts = []
    for d in cfg.cal.train:
        s = pl.read_parquet(sample_path(store, tier, cfg, oid, d), columns=["user_id", "y_strict"])
        parts.append(LD.origin_rows(s, fo, ev, cfg.win.origin_us(d), cfg.win.cutoff_us(d), cfg.win.W_days, cfg.win.H_days, np.random.default_rng([seed, d, k]), d))
    return pl.concat(parts)


def run_diagnostic(lay: D.Layout, cfg, catalog: pl.DataFrame, retail_brands: list[int], n_boot: int = LD.N_BOOT, seed: int = LD.SEED, tier: str = LD.TIER, uhash_lt: int = LD.UHASH_LT,
                   log=print) -> dict:
    """Receipts at retail-matched items (A1), at marketplace-matched items (B1), and reviews at the retail brands (A1, descriptive). Reads train origins and days <= the horizon of the last train origin."""
    store = lay.store
    lo, hi = LD.day_range(cfg)
    t0 = time.perf_counter()
    fo_all = pl.read_parquet(store.index_dir / "first_outcome_dev.parquet", columns=["outcome_id", "user_id", "first_ts"])  # scope dev: events of days < 1264 only
    res: dict = {"scope": {"tier": tier, "origins": list(cfg.cal.train), "days": [lo, hi], "first_outcome_index": "first_outcome_dev", "n_boot": n_boot, "seed": seed, "g_hours": cfg.win.embargo_hours,
                           "W_days": cfg.win.W_days, "H_days": cfg.win.H_days}}
    sources = {"A1": ("receipts matched to the retail catalogue", catalog.filter(pl.col("m_retail"))["item_id"]), "B1": ("receipts matched to the marketplace catalogue", catalog.filter(pl.col("m_mkt"))["item_id"])}
    for oid, (label, ids) in sources.items():
        if oid not in cfg.outcomes:
            continue
        ev = read_receipt_events(lay.rcpt, lo, hi, ids, uhash_lt)
        assert ev.height == 0 or int(ev["ts"].max()) < (hi + 1) * DAY_US
        r = LD.summarize(_rows(store, cfg, tier, oid, ev, fo_all, K_RNG[oid], seed), n_boot, seed)
        r["brand_set"] = label
        r["events"] = ev.height
        res[oid] = r
        m = r["metrics"]["c24"]
        log(f"x6 diagnostic {oid} ({label}): {ev.height:,} receipts, c24 positives {m['k_pos']}/{m['n_pos']} = {m['share_pos']:.2%}, negatives {m['share_neg']:.2%}, RR {m['rr']:.2f} [{m['rr_lo']:.2f}, {m['rr_hi']:.2f}]")
    if "A1" in cfg.outcomes:
        ev = read_review_events(lay, lo, hi, retail_brands, uhash_lt)
        r = LD.summarize(_rows(store, cfg, tier, "A1", ev, fo_all, K_RNG["A1"], seed), n_boot, seed)
        r["brand_set"] = "reviews at the 8 retail-catalogue brands (descriptive only)"
        r["events"] = ev.height
        res["A1_reviews"] = r
        m = r["metrics"]["c24"]
        log(f"x6 diagnostic A1 reviews at retail brands: {ev.height:,} reviews, c24 RR {m['rr']:.2f} [{m['rr_lo']:.2f}, {m['rr_hi']:.2f}] (descriptive)")
    res["wall_s"] = round(time.perf_counter() - t0, 1)
    return res


def decide(diag: dict | None, reason: str = "") -> dict:
    """The registered rule: A1 receipts RR(c24) >= 3 and its 95% CI lower bound >= 2 -> R_nocat primary; otherwise, and whenever the diagnostic is not computable, R stays primary."""
    if not diag or "A1" not in diag:
        return {"primary_block": "R", "computed": False, "reason": f"the diagnostic could not be computed ({reason or 'no result file'}): R stays primary, R_nocat is the sensitivity arm (section 7.1)"}
    m = diag["A1"]["metrics"]["c24"]
    rr, lo = m["rr"], m["rr_lo"]
    if not (np.isfinite(rr) and np.isfinite(lo)) or m["n_pos"] == 0 or m["n_neg"] == 0 or m["share_neg"] == 0:
        return {"primary_block": "R", "computed": False, "reason": f"risk ratio or its lower bound is not finite or the share of negatives is 0 (RR {rr}, lower {lo}): R stays primary, R_nocat is the sensitivity arm (section 7.1)"}
    hit = bool(rr >= RR_MIN and lo >= LB_MIN)
    return {"primary_block": "R_nocat" if hit else "R", "computed": True, "rr": rr, "rr_lo": lo, "rr_hi": m["rr_hi"], "share_pos": m["share_pos"], "share_neg": m["share_neg"],
            "rule": f"A1 receipts RR(c24) >= {RR_MIN:g} and 95% CI lower bound >= {LB_MIN:g} -> R_nocat primary",
            "reason": (f"A1: {m['share_pos']:.2%} of the positives and {m['share_neg']:.2%} of the negatives have a receipt matched to the retail catalogue in the last 24 h before origin - g: RR {rr:.2f} "
                       f"[{lo:.2f}, {m['rr_hi']:.2f}] " + ("meets the registered rule: R_nocat is the primary receipts block, R is the sensitivity arm" if hit else
                                                          "does not meet the registered rule: R stays the primary receipts block, R_nocat is the sensitivity arm"))}


def _pct(x: float) -> str:
    return f"{x:.2%}"


def render_md(diag: dict | None, dec: dict) -> str:
    L = ["# X6 receipts leakage diagnostic and the primary receipts-block decision\n",
         "Registered in `docs/prereg/a1_x6_signal_ext.md` section 7.1 (tag `a1-x6-prereg`) before any receipts feature. Train origins 1150 to 1220 only, tier S2, no model, no val / gap / test origin. "
         "A1 uses receipts matched to the Small retail catalogue, B1 (descriptive) those matched to the marketplace catalogue; the reviews row (A1, descriptive) uses reviews at the 8 retail-catalogue brands "
         "(a review needs a prior experience, not the future order) and never changes a decision.\n", f"## Decision: **{dec['primary_block']}** is the primary receipts block\n", dec["reason"] + "\n"]
    if not diag or "A1" not in diag:
        return "\n".join(L + ["The diagnostic was not computed; nothing else to report.", ""])
    sc = diag["scope"]
    L += [f"Rule: {dec.get('rule', '')}. Origins {sc['origins'][0]}..{sc['origins'][-1]} ({len(sc['origins'])}), days {sc['days'][0]}..{sc['days'][1]}, {sc['n_boot']} user-cluster bootstrap replicates "
          f"(seed {sc['seed']}), percentile 95% CI. Wall time {diag.get('wall_s')} s.\n"]
    names = {"c24": "[c-24h, c) (**decision**)", "c48": "[c-48h, c)", "o24": "[p-24h, p)", "o48": "[p-48h, p)", "o24f": "[p-24h, p) and < c", "o48f": "[p-48h, p) and < c"}
    for key, head in (("A1", "A1"), ("B1", "B1 (descriptive)"), ("A1_reviews", "A1, reviews at the retail-catalogue brands (descriptive only)")):
        if key not in diag:
            continue
        r = diag[key]
        L += [f"## {head}: {r['brand_set']}: {r['n_pos']:,} positive and {r['n_neg']:,} negative rows, {r['n_users']:,} users, {r['events']:,} events\n",
              "p = order time (positives) or a matched random time point (negatives); c = origin - 12 h. Share = rows with at least one event in the window.\n",
              "| window | positives k / n | share pos | negatives k / n | share neg | risk ratio [95% CI] |", "| --- | --- | --- | --- | --- | --- |"]
        for m in LD.METRICS:
            x = r["metrics"][m]
            L.append(f"| {names[m]} | {x['k_pos']:,} / {x['n_pos']:,} | {_pct(x['share_pos'])} | {x['k_neg']:,} / {x['n_neg']:,} | {_pct(x['share_neg'])} | {x['rr']:.2f} [{x['rr_lo']:.2f}, {x['rr_hi']:.2f}] |")
        L += ["", "Gap p - (last event before c within 60 days), hours; rows that have one:\n", "| group | n | p5 | p25 | p50 | p75 | p95 | bins [h) |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for g, lab in (("pos", "positives (to the order)"), ("neg", "negatives (to the matched point)")):
            q = r["gap_h"][g]
            L.append(f"| {lab} | {q['n']:,} | " + (" | ".join(f"{q[k]:.0f}" for k in ("p5", "p25", "p50", "p75", "p95")) + " | " + ", ".join(f"{k}: {v}" for k, v in q["bins_h"].items()) if q["n"] else "- | - | - | - | - | -") + " |")
        L.append("")
    L += ["Reading: only the A1 receipts `c24` line decides. The order-anchored lines (`o*`) show whether events pile up just before the order compared with a random time point; the lines cut at c are what a "
          "feature can see. B1 and the reviews row are descriptive.", ""]
    return "\n".join(L)
