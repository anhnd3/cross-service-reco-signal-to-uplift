"""X6 E0: label and cohort audit (docs/prereg/a1_x6_signal_ext.md section 5). Descriptive only; no model is trained, no choice of E1 to E4 depends on it.

* **E0a** (train S2 and val S3 sample tables, before any X6 model): per outcome and split the share of positives and of eligible rows that are ``returning`` (a qualifying target outcome in the history
  files before day 1082), positives by class, positive rates, the ``never`` / ``lapsed`` split of the ``naive`` cohort, and the number of users whose first event in the full history is earlier than in
  the Small files.
* **E0b** (after the val report is committed): the same table for the test origins and the re-analysis of the already saved core LightGBM predictions (descriptive; the test was read before).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from csr.core.eval.boot import Boot, rel_stats
from csr.core.time.windows import DAY_US
from csr.modules.adoption import x6_data as D

Q2_MODEL, Q5_MODEL = "lightgbm_act_tgt", "lightgbm"  # model names of the core runs (export.MODEL_NAME)


def load_indexes(lay: D.Layout, scope: str) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
    fo = pl.read_parquet(D.index_path(lay.store, "first_outcome_hist"))
    fe = {d: pl.read_parquet(D.index_path(lay.store, f"first_event_{d}", scope), columns=["user_id", "first_ts", "first_ts_hist", "first_ts_small"]) for d in D.INTERACTION}
    return fo, fe


def e0_rows(lay: D.Layout, cfg, tier: str, origins: list[int], oid: str, scope: str, idx: tuple[pl.DataFrame, dict[str, pl.DataFrame]] | None = None) -> pl.DataFrame:
    """One row per (user, origin) of the sample table of ``oid``: user_id, origin, y, cohort, returning, never, lapsed (int8)."""
    from csr.modules.adoption.pipeline import sample_path

    fo_all, fe = idx or load_indexes(lay, scope)
    dom = cfg.outcomes[oid].domain
    fo = fo_all.filter(pl.col("outcome_id") == oid).select("user_id", pl.lit(1, dtype=pl.Int8).alias("returning"))
    fdom = fe[dom].select("user_id", pl.col("first_ts").alias("_f"))
    parts = []
    for d in origins:
        s = pl.read_parquet(sample_path(lay.store, tier, cfg, oid, d), columns=["user_id", "y_strict", "cohort"])
        assert s["y_strict"].null_count() == 0, f"origin {d}: y_strict has nulls"
        c, w = cfg.win.cutoff_us(d), cfg.win.W_days * DAY_US
        x = s.join(fo, on="user_id", how="left", maintain_order="left").join(fdom, on="user_id", how="left", maintain_order="left")
        naive = pl.col("cohort") == "naive"
        never = naive & (pl.col("_f").is_null() | (pl.col("_f") >= c))
        lapsed = naive & (pl.col("_f") < c - w)
        parts.append(x.select("user_id", pl.lit(d, dtype=pl.Int32).alias("origin"), pl.col("y_strict").cast(pl.Int8).alias("y"), "cohort", pl.col("returning").fill_null(0).cast(pl.Int8),
                              never.cast(pl.Int8).alias("never"), lapsed.cast(pl.Int8).alias("lapsed"), (naive & pl.col("_f").is_not_null() & (pl.col("_f") >= c - w) & (pl.col("_f") < c)).cast(pl.Int8).alias("_incons")))
    return pl.concat(parts)


def summarize_e0(rows: pl.DataFrame) -> dict:
    y = rows["y"].to_numpy() == 1
    ret = rows["returning"].to_numpy() == 1
    naive = rows["cohort"].to_numpy() == "naive"
    nev, lap = rows["never"].to_numpy() == 1, rows["lapsed"].to_numpy() == 1

    def rate(m: np.ndarray) -> float:
        return float(y[m].sum() / m.sum()) if m.sum() else float("nan")

    return {"n_rows": len(y), "n_pos": int(y.sum()), "returning_rows": int(ret.sum()), "returning_share_rows": float(ret.mean()), "returning_pos": int((y & ret).sum()),
            "returning_share_pos": float((y & ret).sum() / y.sum()) if y.sum() else float("nan"), "true_first_pos": int((y & ~ret).sum()), "rate_returning": rate(ret), "rate_true_first": rate(~ret),
            "naive_rows": int(naive.sum()), "naive_pos": int((y & naive).sum()), "naive_rate": rate(naive), "never_rows": int(nev.sum()), "never_share_naive": float(nev.sum() / naive.sum()) if naive.sum() else float("nan"),
            "never_pos": int((y & nev).sum()), "rate_never": rate(nev), "lapsed_rows": int(lap.sum()), "lapsed_share_naive": float(lap.sum() / naive.sum()) if naive.sum() else float("nan"),
            "lapsed_pos": int((y & lap).sum()), "rate_lapsed": rate(lap), "naive_inconsistent_rows": int(rows["_incons"].sum()) if "_incons" in rows.columns else None}


def burn_in_counts(lay: D.Layout, scope: str, end_day: int | None = None) -> dict:
    """Users whose first event in the full history (history files plus Small files) is earlier than their first event in the Small files (the core ``first_event`` index), per domain and over the
    three interaction domains. Descriptive: the size of the burn-in ambiguity. ``end_day``: exclusive end of the scope; the core ``first_event`` index covers every Small day (up to 1308), so for
    scope ``dev`` it is cut at ``end_day`` (a first event is a minimum, so the cut keeps exactly the users first seen before ``end_day``): E0a must not see users who first appear in the test days."""
    core = pl.read_parquet(D.index_path(lay.store, "first_event"), columns=["user_id", "first_ts"])
    if end_day is not None:
        core = core.filter(pl.col("first_ts") < end_day * DAY_US)
    out: dict = {"core_first_event_users": core.height, "per_domain": {}}
    hist_min = None
    for dom in D.INTERACTION:
        f = pl.read_parquet(D.index_path(lay.store, f"first_event_{dom}", scope), columns=["user_id", "first_ts_hist", "first_ts_small"])
        out["per_domain"][dom] = {"users_with_history_event": int(f["first_ts_hist"].is_not_null().sum()), "users_with_small_event": int(f["first_ts_small"].is_not_null().sum()),
                                  "users_with_both": int((f["first_ts_hist"].is_not_null() & f["first_ts_small"].is_not_null()).sum()), "users_history_only": int((f["first_ts_hist"].is_not_null() & f["first_ts_small"].is_null()).sum())}
        h = f.filter(pl.col("first_ts_hist").is_not_null()).select("user_id", pl.col("first_ts_hist").alias(f"h_{dom}"))
        hist_min = h if hist_min is None else hist_min.join(h, on="user_id", how="full", coalesce=True)
    hm = hist_min.select("user_id", pl.min_horizontal(*[c for c in hist_min.columns if c != "user_id"]).alias("hist_first"))
    j = core.join(hm, on="user_id", how="left")
    earlier = j.filter(pl.col("hist_first").is_not_null() & (pl.col("hist_first") < pl.col("first_ts")))
    out["users_first_event_earlier_in_history"] = earlier.height
    out["share_of_core_first_event_users"] = float(earlier.height / core.height) if core.height else float("nan")
    out["users_history_only_any_domain"] = int(hm.join(core, on="user_id", how="anti").height)
    return out


def run_e0(lay: D.Layout, cfg, splits: dict[str, tuple[str, list[int]]], scope: str, flags_dir: Path | None = None, with_burn_in: bool = True) -> dict:
    """``splits``: name -> (tier, origins). Writes the per-row flags (``flags_dir/<split>_<oid>.parquet``) that the reports join on (user_id, origin)."""
    idx = load_indexes(lay, scope)
    res: dict = {"scope": scope, "splits": {k: {"tier": t, "origins": o} for k, (t, o) in splits.items()}, "outcomes": {}}
    for oid in cfg.outcomes:
        res["outcomes"][oid] = {}
        for name, (tier, origins) in splits.items():
            rows = e0_rows(lay, cfg, tier, origins, oid, scope, idx)
            res["outcomes"][oid][name] = summarize_e0(rows)
            if flags_dir is not None:
                flags_dir.mkdir(parents=True, exist_ok=True)
                rows.select("user_id", "origin", "returning", "never", "lapsed").write_parquet(flags_dir / f"{name}_{oid}.parquet", compression="zstd")
    if with_burn_in:
        res["burn_in"] = burn_in_counts(lay, scope, D.scope_end(scope, cfg.dev_end, cfg.t_end) if scope == "dev" else None)
    return res


def _p(x: float) -> str:
    return "n/a" if x != x else f"{x:.2%}"


def render_e0(res: dict, title: str, note: str) -> str:
    L = [f"# {title}\n", note + "\n", "All numbers are descriptive; no E0 result changes any choice of E1 to E4. `returning` = a qualifying target outcome (A1 retail `order`, B1 marketplace `clickout`, B2 offers "
         "`clickout`) in the history files before day 1082 (retail from 730, marketplace from 516, offers from 1022: the B2 audit is weak). `never` / `lapsed` split the `naive` cohort by the existence of "
         "a target-domain event of any action before c - W in all available history.\n"]
    for oid, per in res["outcomes"].items():
        L += [f"## {oid}\n", "| split | rows | positives | returning share of rows | returning share of positives | positives returning / true-first | rate returning | rate true-first |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for sp, s in per.items():
            L.append(f"| {sp} | {s['n_rows']:,} | {s['n_pos']:,} | {_p(s['returning_share_rows'])} | {_p(s['returning_share_pos'])} | {s['returning_pos']:,} / {s['true_first_pos']:,} | {_p(s['rate_returning'])} | {_p(s['rate_true_first'])} |")
        L += ["", "| split | naive rows | naive positives | naive rate | never share of naive | rate never | positives never | lapsed share of naive | rate lapsed | positives lapsed |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for sp, s in per.items():
            L.append(f"| {sp} | {s['naive_rows']:,} | {s['naive_pos']:,} | {_p(s['naive_rate'])} | {_p(s['never_share_naive'])} | {_p(s['rate_never'])} | {s['never_pos']:,} | {_p(s['lapsed_share_naive'])} | {_p(s['rate_lapsed'])} | {s['lapsed_pos']:,} |")
        L.append("")
    b = res.get("burn_in")
    if b:
        L += ["## Burn-in ambiguity (descriptive)\n", "The core `first_event` index is built from the Small files (days 1082 to 1308) only. Number of Small users whose first event in the full history (history files plus Small "
              "files, retail, marketplace and offers) is earlier than their first event in the Small files:\n", f"- **{b['users_first_event_earlier_in_history']:,}** of {b['core_first_event_users']:,} users "
              f"({_p(b['share_of_core_first_event_users'])}); {b['users_history_only_any_domain']:,} further users have history events only and are not in the core index.", "",
              "| domain | users with a history event | users with a Small event | both | history only |", "| --- | --- | --- | --- | --- |"]
        for d, v in b["per_domain"].items():
            L.append(f"| {d} | {v['users_with_history_event']:,} | {v['users_with_small_event']:,} | {v['users_with_both']:,} | {v['users_history_only']:,} |")
        L.append("")
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------ E0b: re-analysis of the saved core predictions
def manifest_sha(run_dir: Path) -> str:
    return hashlib.sha256((run_dir / "manifest.json").read_bytes()).hexdigest()


def check_core_run(run_dir: Path, expected_sha: str | None) -> dict:
    """The run directory is checked by the sha256 of its manifest at the start of E0b (a stored value that differs, or is missing, is a hard error)."""
    got = manifest_sha(run_dir)
    if not expected_sha:
        raise PermissionError(f"{run_dir.name}: no registered manifest sha256 (configs/x6/core_runs.json)")
    assert got == expected_sha, f"{run_dir.name}: the manifest sha256 differs from the registered one"
    return {"run": run_dir.name, "manifest_sha256": got}


def _r(point, reps, mask: str, ix: dict) -> tuple[float, np.ndarray, dict]:
    ia, ib = ix[(mask, "s_q2")], ix[(mask, "s_q5")]
    return point[ib] / point[ia] - 1, reps[:, ib] / reps[:, ia] - 1, rel_stats(point[ia], point[ib], reps[:, ia], reps[:, ib])


def _diff(r1: tuple, r2: tuple) -> dict:
    d = r1[1] - r2[1]
    return {"diff": float(r1[0] - r2[0]), "lo": float(np.nanpercentile(d, 2.5)), "hi": float(np.nanpercentile(d, 97.5))} if np.isfinite(d).any() else {"diff": float("nan"), "lo": float("nan"), "hi": float("nan")}


def reanalysis(preds: pl.DataFrame, flags: dict[str, pl.DataFrame], outcomes: tuple[str, ...], n_boot: int = 1000, seed: int = 17, threads: int = 6) -> dict:
    """Primary r = AP(Q5) / AP(Q2) - 1 and K1 recomputed on (a) the true-first population (returning users removed from both arms) and (b) the naive cohort split into never and lapsed, from the stored
    scores of a core run (``preds.parquet``: user_id, target, origin_day, label_strict, cohort, model, logit). ``flags``: outcome -> (user_id, origin, returning, never, lapsed). Paired user-cluster
    bootstrap on the CPU (``core.eval.boot``), no model trained."""
    out: dict = {"n_boot": n_boot, "seed": seed, "outcomes": {}}
    for oid in outcomes:
        p = preds.filter(pl.col("target") == oid)
        a = p.filter(pl.col("model") == Q2_MODEL).select("user_id", "origin_day", pl.col("logit").alias("s_q2"), pl.col("label_strict").alias("y"), "cohort")
        b = p.filter(pl.col("model") == Q5_MODEL).select("user_id", "origin_day", pl.col("logit").alias("s_q5"))
        df = a.join(b, on=["user_id", "origin_day"], how="inner")
        assert df.height == a.height == b.height, f"{oid}: the Q2 and Q5 rows differ"
        fl = flags[oid].rename({"origin": "origin_day"}).with_columns(pl.col("origin_day").cast(pl.Int32))
        n0 = df.height
        df = df.join(fl, on=["user_id", "origin_day"], how="left", maintain_order="left")
        assert df.height == n0 and df["returning"].null_count() == 0, f"{oid}: a row of the core predictions has no E0 flags"
        df = df.rename({"origin_day": "origin"}).with_columns(pl.lit(oid).alias("target"))
        coh, ret = df["cohort"].to_numpy(), df["returning"].to_numpy() == 1
        nev, lap = df["never"].to_numpy() == 1, df["lapsed"].to_numpy() == 1
        naive = coh == "naive"
        masks = {"naive": naive, "nonnaive": ~naive, "tf": ~ret, "naive_tf": naive & ~ret, "nonnaive_tf": ~naive & ~ret, "never": nev, "lapsed": lap}
        bt = Boot(df, ["s_q2", "s_q5"], masks)
        pairs = [(m, c) for m in ("all", *masks) for c in ("s_q2", "s_q5")]
        point, reps = bt.run(pairs, n_boot, seed, threads)
        ix = {q: i for i, q in enumerate(pairs)}
        y = df["y"].to_numpy()
        rr = {m: _r(point, reps, m, ix) for m in ("all", *masks)}
        o = {"rows": int(df.height), "positives": int(y.sum()), "pos_returning": int(y[ret].sum()), "n_returning": int(ret.sum()),
             "primary": rr["all"][2], "k1_naive": rr["naive"][2], "k1_interaction": _diff(rr["naive"], rr["nonnaive"]),
             "true_first": {"r": rr["tf"][2], "n": int((~ret).sum()), "pos": int(y[~ret].sum()), "k1_naive": rr["naive_tf"][2], "k1_naive_pos": int(y[naive & ~ret].sum()),
                            "k1_interaction": _diff(rr["naive_tf"], rr["nonnaive_tf"])},
             "naive_split": {"never": {**rr["never"][2], "n": int(nev.sum()), "pos": int(y[nev].sum())}, "lapsed": {**rr["lapsed"][2], "n": int(lap.sum()), "pos": int(y[lap].sum())},
                             "never_minus_lapsed_pp": {k: v * 100 for k, v in _diff(rr["never"], rr["lapsed"]).items()}}}
        out["outcomes"][oid] = o
        del df, bt, reps
    return out


def _ci(x: dict) -> str:
    return "n/a" if not x or x["r"] != x["r"] else f"{x['r']:+.1%} [{x['r_lo']:+.1%}, {x['r_hi']:+.1%}]"


def render_reanalysis(res: dict, split: str, run: dict) -> str:
    L = [f"### Core predictions re-analysed on {split} (run `{run['run']}`, manifest sha256 `{run['manifest_sha256'][:12]}`)\n",
         "Descriptive re-analysis of stored scores (no model trained): r = AP(Q5) / AP(Q2) - 1, paired user-cluster bootstrap on the CPU, "
         f"{res['n_boot']} replicates, seed {res['seed']}, percentile 95% CI; read by the CI against 0 only, no Holm family, no classification.\n",
         "| outcome | rows / positives | returning rows / positives | r (all) | r naive (K1) | interaction naive - non-naive (points) | r true-first | r naive, true-first | interaction, true-first (points) | r never | r lapsed | never - lapsed (points) |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for oid, o in res["outcomes"].items():
        tf, ns = o["true_first"], o["naive_split"]
        it, itt, dd = o["k1_interaction"], tf["k1_interaction"], ns["never_minus_lapsed_pp"]
        L.append(f"| {oid} | {o['rows']:,} / {o['positives']:,} | {o['n_returning']:,} / {o['pos_returning']:,} | {_ci(o['primary'])} | {_ci(o['k1_naive'])} | {it['diff'] * 100:+.1f} [{it['lo'] * 100:+.1f}, {it['hi'] * 100:+.1f}] | "
                 f"{_ci(tf['r'])} | {_ci(tf['k1_naive'])} | {itt['diff'] * 100:+.1f} [{itt['lo'] * 100:+.1f}, {itt['hi'] * 100:+.1f}] | {_ci(ns['never'])} | {_ci(ns['lapsed'])} | "
                 f"{dd['diff']:+.1f} [{dd['lo']:+.1f}, {dd['hi']:+.1f}] |")
    return "\n".join(L + [""])


def core_runs_cfg(path: Path) -> dict:
    """The registered core runs by split (``{"val": {"run", "manifest_sha256"}, "test": {...}}``); the file also carries a free-text ``note`` key, which is not a run."""
    return {k: v for k, v in json.loads(path.read_text()).items() if isinstance(v, dict)}
