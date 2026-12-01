"""E1.5 matched event budget (plan 5.4): are source events worth more than extra target events at the same budget?

Subpopulation of an outcome with target domain D: eligible users (the same samples as every other arm) with, inside the history window
``[c - W, c)``, at least N events in D and at least N/2 events outside D. Two arms see exactly N events of each user:

* ``T``  the last N events of D only;
* ``M``  the last N/2 events of D plus the last N/2 events outside D.

Both arms use the same feature function on the selected events (counts per (domain, action) cell of the vocabulary, distinct items, recency, span,
active days), the same LightGBM protocol (pilot parameters, early stop on the inner-val origins, refit) and the same paired user-cluster bootstrap, so
r = AP_M / AP_T - 1 isolates the composition of the budget. The result is a **subpopulation analysis**: coverage (share of eligible rows and of positives)
is reported for every N and the primary population is not replaced. The reference r(Q2 -> Q5) of the main run on the same rows is added when its
exported scores are given. Val only; training rows come from ``tier_train`` (default S2), evaluation rows from ``tier_eval`` (S3).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import polars as pl

from csr.core.eval.boot import Boot, rel_stats
from csr.core.features.base import Ctx, window_events
from csr.core.models import lgbm
from csr.core.time.windows import DAY_US, HOUR_US
from csr.modules.adoption.config_a1 import A1Config
from csr.modules.adoption.pipeline import CHUNK_BUCKETS, META, sample_path
from csr.modules.adoption.store import TIERS, Store

EV_COLS = ("user_id", "ts", "domain", "subdomain", "action", "item_id")


# ---------------------------------------------------------------- selection and features (pure)
def select_arms(ev: pl.DataFrame, target: str, n: int) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """``ev``: events of the history window. Returns (eligible users, arm T events, arm M events); each arm holds exactly ``n`` events per user."""
    is_t = pl.col("domain") == target
    cnt = ev.group_by("user_id").agg(is_t.sum().alias("n_t"), (~is_t).sum().alias("n_s"))
    elig = cnt.filter((pl.col("n_t") >= n) & (pl.col("n_s") >= n // 2)).select("user_id")
    e = (
        ev.join(elig, on="user_id", how="semi")
        .with_columns(is_t.alias("_t"))
        .sort(["user_id", "ts", "item_id"], descending=[False, True, True])  # newest first, deterministic ties
        .with_columns(pl.int_range(pl.len()).over(["user_id", "_t"]).alias("_r"))  # 0 = newest of its side
    )
    t_arm = e.filter(pl.col("_t") & (pl.col("_r") < n))
    m_arm = e.filter(pl.col("_r") < n // 2)
    return elig, t_arm, m_arm


def cell_pairs(cfg: A1Config) -> list[tuple[str, str]]:
    return list(dict.fromkeys((d, a) for d, _, a in cfg.vocab.cells))


def budget_columns(pairs: list[tuple[str, str]]) -> list[str]:
    return [f"bud_{d}_{a}" for d, a in pairs] + [
        "bud_items_tgt", "bud_items_src", "bud_cells", "bud_recency_h", "bud_recency_tgt_h",
        "bud_recency_src_h", "bud_span_h", "bud_active_days",
    ]


def budget_features(sel: pl.DataFrame, c: int, target: str, pairs: list[tuple[str, str]]) -> pl.DataFrame:
    """Same columns for both arms (source-only columns are 0 / missing in arm T). ``sel`` is never allowed to hold ts >= c."""
    assert sel.height == 0 or int(sel["ts"].max()) < c, "event at or after the information cutoff"
    t = pl.col("domain") == target
    aggs = [((pl.col("domain") == d) & (pl.col("action") == a)).sum().alias(f"bud_{d}_{a}") for d, a in pairs]
    aggs += [
        pl.col("item_id").filter(t).n_unique().alias("bud_items_tgt"),
        pl.col("item_id").filter(~t).n_unique().alias("bud_items_src"),
        pl.struct("domain", "subdomain").n_unique().alias("bud_cells"),
        ((c - pl.col("ts").max()) / HOUR_US).alias("bud_recency_h"),
        ((c - pl.col("ts").filter(t).max()) / HOUR_US).alias("bud_recency_tgt_h"),
        ((c - pl.col("ts").filter(~t).max()) / HOUR_US).alias("bud_recency_src_h"),
        ((pl.col("ts").max() - pl.col("ts").min()) / HOUR_US).alias("bud_span_h"),
        (pl.col("ts") // DAY_US).n_unique().alias("bud_active_days"),
    ]
    cols = budget_columns(pairs)
    return sel.group_by("user_id").agg(aggs).select("user_id", *[pl.col(x).cast(pl.Float32) for x in cols])


# ---------------------------------------------------------------- one origin of one tier
def origin_rows(
    store: Store, cfg: A1Config, tier: str, day: int, oids: list[str], ns: tuple[int, ...]
) -> dict[tuple[str, int], dict]:
    """(outcome, N) -> {"meta": samples of the eligible users, "T": features, "M": features, "n_samples": eligible rows of the outcome}."""
    ctx = Ctx(day, cfg.win)
    lo_us, hi_us = ctx.bounds()
    pairs = cell_pairs(cfg)
    samples = {o: pl.read_parquet(sample_path(store, tier, cfg, o, day)).select(*META) for o in oids}
    users = pl.concat([s.select("user_id") for s in samples.values()]).unique()
    acc: dict[tuple[str, int], dict[str, list]] = {(o, n): {"T": [], "M": []} for o in oids for n in ns}
    top = TIERS[tier]
    for lo in range(0, top, CHUNK_BUCKETS):
        hi = min(lo + CHUNK_BUCKETS, top)
        ev = (
            window_events(store.events(hi, lo_us // DAY_US, (hi_us - 1) // DAY_US, uhash_lo=lo), ctx)
            .join(users.lazy(), on="user_id", how="semi")
            .select(*EV_COLS)
            .collect(engine="streaming")
        )
        if ev.height == 0:
            continue
        for o in oids:
            tgt = cfg.outcomes[o].domain
            ev_o = ev.join(samples[o].select("user_id"), on="user_id", how="semi")
            for n in ns:
                _, t_arm, m_arm = select_arms(ev_o, tgt, n)
                acc[(o, n)]["T"].append(budget_features(t_arm, ctx.c, tgt, pairs))
                acc[(o, n)]["M"].append(budget_features(m_arm, ctx.c, tgt, pairs))
        del ev
    out = {}
    for (o, n), arms in acc.items():
        ft = pl.concat(arms["T"]) if arms["T"] else pl.DataFrame()
        fm = pl.concat(arms["M"]) if arms["M"] else pl.DataFrame()
        users_ok = ft.select("user_id") if ft.height else pl.DataFrame({"user_id": []}, schema={"user_id": pl.Int64})
        meta = samples[o].join(users_ok, on="user_id", how="semi").sort("user_id")
        ft, fm = ft.sort("user_id"), fm.sort("user_id")
        assert ft["user_id"].to_list() == fm["user_id"].to_list() == meta["user_id"].to_list(), "arms must score the same users"
        out[(o, n)] = {"meta": meta, "T": ft, "M": fm, "n_samples": samples[o].height, "pos_samples": int(samples[o]["y_strict"].sum())}
    return out


def _stack(rows: dict[int, dict], key: tuple[str, int], arm: str, cols: list[str]):
    metas = [r[key]["meta"] for r in rows.values()]
    xs = [r[key][arm].select(cols).to_numpy(order="c").astype(np.float32) if r[key][arm].height else np.empty((0, len(cols)), np.float32) for r in rows.values()]
    return pl.concat(metas), np.concatenate(xs)


# ---------------------------------------------------------------- the experiment
def run_budget(
    store: Store,
    cfg: A1Config,
    tier_train: str = "S2",
    tier_eval: str = "S3",
    oids: list[str] | None = None,
    ns: tuple[int, ...] = (20, 50, 100),
    n_boot: int = 1000,
    seed: int = 17,
    neg_w: float = 0.1,
    ref_run: Path | None = None,
    min_pos: int = 30,
    verbose: bool = True,
) -> dict:
    cal = cfg.cal
    oids = oids or list(cfg.outcomes)
    pairs = cell_pairs(cfg)
    cols = budget_columns(pairs)
    t0 = time.perf_counter()
    tr_days = list(cal.train)
    ev_days = [o for o in cal.val if cfg.split_of(o) == "val"]
    tr = {d: origin_rows(store, cfg, tier_train, d, oids, ns) for d in tr_days}
    ev = {d: origin_rows(store, cfg, tier_eval, d, oids, ns) for d in ev_days}
    if verbose:
        print(f"E1.5 rows built in {time.perf_counter() - t0:.0f} s", flush=True)
    ref = None
    if ref_run is not None:
        ref = (
            pl.scan_parquet(ref_run / "preds.parquet")
            .filter(pl.col("model").is_in(["lightgbm_act_tgt", "lightgbm"]))
            .select("user_id", "target", pl.col("origin_day").cast(pl.Int32).alias("origin"), "model", "logit")
            .collect()
        )
    res: dict = {
        "split": "val", "tier_train": tier_train, "tier_eval": tier_eval, "ns": list(ns), "neg_w": neg_w, "seed": seed, "n_boot": n_boot,
        "train_origins": tr_days, "val_origins": ev_days, "columns": cols, "outcomes": {},
    }
    for o in oids:
        res["outcomes"][o] = {}
        for n in ns:
            key = (o, n)
            m_tr, x_tr_t = _stack(tr, key, "T", cols)
            _, x_tr_m = _stack(tr, key, "M", cols)
            m_ev, x_ev_t = _stack(ev, key, "T", cols)
            _, x_ev_m = _stack(ev, key, "M", cols)
            n_all = sum(ev[d][key]["n_samples"] for d in ev_days)
            pos_all = sum(ev[d][key]["pos_samples"] for d in ev_days)
            y_ev = m_ev["y_strict"].to_numpy()
            cell: dict = {
                "n_eval": m_ev.height,
                "pos_eval": int(y_ev.sum()),
                "coverage_rows": m_ev.height / max(n_all, 1),
                "coverage_pos": int(y_ev.sum()) / max(pos_all, 1),
                "n_train": m_tr.height,
                "pos_train": int(m_tr["y_strict"].sum()),
            }
            it = m_tr["origin"].is_in(list(cal.inner_train)).to_numpy()
            iv = m_tr["origin"].is_in(list(cal.inner_val)).to_numpy()
            y_tr = m_tr["y_strict"].to_numpy()
            if int(y_ev.sum()) < min_pos or y_tr[iv].sum() < 5 or y_tr[it].sum() < min_pos:
                cell["skipped"] = f"too few positives (eval {int(y_ev.sum())}, inner-val {int(y_tr[iv].sum())}, inner-train {int(y_tr[it].sum())})"
                res["outcomes"][o][str(n)] = cell
                continue
            sub = lgbm.negative_mask(y_tr, neg_w, seed)  # as in the main ladder: negatives subsampled in train, inner-val scored whole
            itr = it & sub
            scores: dict[str, np.ndarray] = {}
            for arm, xt, xe in (("T", x_tr_t, x_ev_t), ("M", x_tr_m, x_ev_m)):
                fit = lgbm.fit_early_stop(xt[itr], y_tr[itr], xt[iv], y_tr[iv], seed, None, m_tr["origin"].to_numpy()[iv])
                b = lgbm.refit(xt[sub], y_tr[sub], fit.best_round, seed, None)
                scores[arm] = lgbm.predict_logit(b, xe)
                cell[f"best_round_{arm}"] = fit.best_round
            df = m_ev.select("user_id", pl.col("origin").cast(pl.Int32), "y_strict").rename({"y_strict": "y"}).with_columns(
                pl.lit(o).alias("target"), pl.Series("s_T", scores["T"]), pl.Series("s_M", scores["M"])
            )
            bcols = ["s_T", "s_M"]
            if ref is not None:
                for name, col in (("lightgbm_act_tgt", "s_q2"), ("lightgbm", "s_q5")):
                    r = ref.filter((pl.col("target") == o) & (pl.col("model") == name)).select("user_id", "origin", pl.col("logit").alias(col))
                    df = df.join(r, on=["user_id", "origin"], how="left")
                if df["s_q2"].null_count() == 0 and df["s_q5"].null_count() == 0:
                    bcols += ["s_q2", "s_q5"]
            bt = Boot(df, bcols)
            pr = [("all", c) for c in bcols]
            point, reps = bt.run(pr, n_boot, seed)
            ix = {c: i for i, c in enumerate(bcols)}
            cell["ap_T"], cell["ap_M"] = float(point[ix["s_T"]]), float(point[ix["s_M"]])
            cell["prevalence"] = float(y_ev.mean())
            cell["M_vs_T"] = rel_stats(point[ix["s_T"]], point[ix["s_M"]], reps[:, ix["s_T"]], reps[:, ix["s_M"]])
            if "s_q5" in ix:
                cell["ref_q2_to_q5"] = rel_stats(point[ix["s_q2"]], point[ix["s_q5"]], reps[:, ix["s_q2"]], reps[:, ix["s_q5"]])
            res["outcomes"][o][str(n)] = cell
            if verbose:
                print(f"  {o} N={n}: rows {m_ev.height}, pos {int(y_ev.sum())}, r(M vs T) {cell['M_vs_T']['r']:+.3f}", flush=True)
    res["wall_s"] = round(time.perf_counter() - t0, 1)
    return res


def render(res: dict) -> str:
    pct = lambda x: "n/a" if x is None or not np.isfinite(x) else f"{100 * x:+.1f}%"
    lines = [
        "# E1.5 matched event budget (val)",
        "",
        f"Subpopulation analysis, **val only**. Eligible users with >= N events in the target domain and >= N/2 outside it inside the 60-day window; "
        f"arm T sees the last N target events, arm M the last N/2 target and the last N/2 source events (same features, same LightGBM protocol, "
        f"pilot parameters, seed {res['seed']}, negatives kept with w = {res['neg_w']} in train). Train rows from tier {res['tier_train']}, evaluation rows from tier "
        f"{res['tier_eval']}, {res['n_boot']} paired user-cluster bootstrap replicates; r = AP_M / AP_T - 1. Coverage is the share of the outcome's val "
        "rows (and of its positives) that fall into the subpopulation; the primary population is unchanged.",
        "",
        "| Outcome | N | eval rows | positives | coverage rows | coverage positives | AP T | AP M | r (M vs T) [95% CI] | reference r (Q2 -> Q5) on the same rows |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for o, by_n in res["outcomes"].items():
        for n, c in by_n.items():
            if "skipped" in c:
                lines.append(f"| {o} | {n} | {c['n_eval']:,} | {c['pos_eval']:,} | {100 * c['coverage_rows']:.1f}% | {100 * c['coverage_pos']:.1f}% | | | skipped: {c['skipped']} | |")
                continue
            m = c["M_vs_T"]
            ref = c.get("ref_q2_to_q5")
            lines.append(
                f"| {o} | {n} | {c['n_eval']:,} | {c['pos_eval']:,} | {100 * c['coverage_rows']:.1f}% | {100 * c['coverage_pos']:.1f}% | "
                f"{c['ap_T']:.4f} | {c['ap_M']:.4f} | {pct(m['r'])} [{pct(m['r_lo'])}, {pct(m['r_hi'])}] | "
                + (f"{pct(ref['r'])} [{pct(ref['r_lo'])}, {pct(ref['r_hi'])}]" if ref else "")
                + " |"
            )
    lines += [
        "",
        "Reading: r > 0 with a CI above 0 means that, at the same number of events, replacing half of the target events by source events ranks adopters better; "
        "a CI containing 0 means the data do not separate the two compositions (not equivalence). The reference column is the Q2 -> Q5 gain of the main "
        "ladder on the same users and origins (different features, so it is context, not a test of the same hypothesis).",
        f"Wall time {res.get('wall_s')} s.",
    ]
    return "\n".join(lines) + "\n"
