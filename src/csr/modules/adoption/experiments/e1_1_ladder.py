"""E1.1 information ladder of Track Q (plan sections 5.3, 6, 7): Q0 baselines and Q1-Q7 LightGBM arms.

* arms are nested block sets (``features.registry.ARMS``), same training budget and the same eval rows;
* pilot protocol: start parameters, 1 seed, early stop on the macro AP of the inner-val origins (100% of users, min 50 rounds)
  after training on inner-train, then refit on all train origins for the chosen number of rounds. With ``params``
  (``"<outcome>/<arm>"`` -> Optuna result of ``adoption tune``) the same protocol runs with the tuned parameters;
* the population is E-dep (users with an outcome in the embargo interval stay with y = 0);
  E-retro (sensitivity) is the same scores restricted to ``embargo_outcome == 0``;
* only the ``val`` split can be evaluated before the pre-registration is frozen (checked by the CLI).
"""

from __future__ import annotations

import re
import time

import numpy as np
import polars as pl

from csr.core.eval.boot import Boot, rel_stats
from csr.core.eval.bootstrap import grouped_ap
from csr.core.eval.metrics import lift_at_k, pr_auc, roc_auc, weighted_macro
from csr.core.eval.multitest import holm
from csr.core.models import cboost, lgbm, linear
from csr.modules.adoption.config_a1 import A1Config
from csr.modules.adoption.features import registry as R
from csr.modules.adoption.pipeline import load_arm
from csr.core.time.windows import DAY_US
from csr.modules.adoption.store import Store

BASELINES = ("q0_global_pop", "q0_cohort_pop", "q0_frequency", "q0_recency", "q0_target_engagement")
PRIMARY = ("q2_act_tgt", "q5_all_tab")  # Arm A vs Arm B


def _metrics(y: np.ndarray, s: np.ndarray) -> dict:
    return {
        "n": len(y),
        "pos": int(y.sum()),
        "prevalence": float(y.mean()),
        "ap": pr_auc(y, s),
        "auc": roc_auc(y, s),
        **{f"lift@{int(k * 100)}": lift_at_k(y, s, k) for k in (0.01, 0.05, 0.10)},
    }


def baseline_scores(
    meta: pl.DataFrame,
    x: np.ndarray,
    cols: list[str],
    train: pl.DataFrame,
    users: pl.DataFrame | None,
    neg_w: float = 1.0,
) -> dict[str, np.ndarray]:
    """Q0: scores for the eval rows. ``x`` comes from the act_tgt arm, ``train`` holds (user_id, y) of train rows
    (negatives kept with probability ``neg_w``: rates are corrected by weighting them 1 / neg_w)."""
    ix = {c: i for i, c in enumerate(cols)}
    out = {
        "q0_global_pop": np.zeros(len(meta)),  # one constant: AP equals prevalence (floor)
        "q0_frequency": x[:, ix["act__n_30d"]].astype(np.float64),
        "q0_recency": -np.nan_to_num(x[:, ix["act__recency_h"]], nan=1e9).astype(np.float64),
        "q0_target_engagement": x[:, ix["tgt__n_30d"]].astype(np.float64)
        + 0.1 * x[:, ix["tgt__n_7d"]],
    }
    if users is not None:
        a = (
            train.join(users, on="user_id", how="left")
            .group_by("region", "socdem_cluster")
            .agg(
                pl.col("y_strict").sum().alias("p"),
                ((pl.len() - pl.col("y_strict").sum()) / neg_w).alias("n0"),
            )
        )
        pos, neg = (
            float(train["y_strict"].sum()),
            float((train.height - train["y_strict"].sum()) / neg_w),
        )
        base = pos / (pos + neg)
        a = a.with_columns(
            ((pl.col("p") + 20 * base) / (pl.col("p") + pl.col("n0") + 20)).alias("rate")
        )  # smoothed cell rate
        j = (
            meta.select("user_id")
            .join(users, on="user_id", how="left")
            .join(
                a.select("region", "socdem_cluster", "rate"),
                on=["region", "socdem_cluster"],
                how="left",
            )
        )
        out["q0_cohort_pop"] = j["rate"].fill_null(base).to_numpy()
    return out


def run_ladder(
    store: Store,
    cfg: A1Config,
    tier: str,
    outcomes: list[str],
    arms: list[str],
    eval_split: str = "val",
    seed: int = 17,
    neg_w: float = 1.0,
    n_boot: int = 200,
    params: dict[str, dict] | None = None,
    users: pl.DataFrame | None = None,
    verbose: bool = True,
    threads: int = 8,
    model: str = "lgbm",
    strata: bool = True,
    new_user_day: int | None = None,
    refit_val: bool = False,
) -> dict:
    import os

    assert not refit_val or eval_split == "test" or os.environ.get("CSR_SMOKE"), "--refit-val trains on the val origins: only meaningful on the test (smoke excepted)"
    cal = cfg.cal
    ev_origins = list(getattr(cal, eval_split))
    ev_origins = [o for o in ev_origins if cfg.split_of(o) == eval_split]
    res: dict = {
        "tier": tier,
        "eval_split": eval_split,
        "seed": seed,
        "neg_w": neg_w,
        "calendar": cal.name,
        "model": model,
        "outcomes": {},
    }
    scored_all = []
    for oid in outcomes:
        t0 = time.perf_counter()
        meta_ev, x_ev2, cols2 = load_arm(store, cfg, tier, oid, ev_origins, "q2_act_tgt")
        meta_tr, _, _ = load_arm(
            store,
            cfg,
            tier,
            oid,
            [o for o in cal.train if o not in cal.inner_val],
            "q2_act_tgt",
            neg_w,
            seed,
        )
        y_ev = meta_ev["y_strict"].to_numpy()
        scores: dict[str, np.ndarray] = baseline_scores(
            meta_ev, x_ev2, cols2, meta_tr, users, neg_w
        )
        info: dict = {}
        diag_x: tuple[np.ndarray, list[str]] | None = None
        for arm in arms:
            if arm.startswith("q0") or not R.applicable(arm, cfg.outcomes[oid].domain):
                continue
            t1 = time.perf_counter()
            try:
                m_tr, x_tr, cols = load_arm(
                    store, cfg, tier, oid, list(cal.train), arm, neg_w, seed, tuple(cal.inner_val)
                )
            except NotImplementedError as e:
                info[arm] = {"skipped": str(e)}
                continue
            _, x_ev, _ = load_arm(store, cfg, tier, oid, ev_origins, arm)
            y_tr = m_tr["y_strict"].to_numpy()
            it = m_tr["origin"].is_in(list(cal.inner_train)).to_numpy()
            iv = m_tr["origin"].is_in(list(cal.inner_val)).to_numpy()
            # train rows were subsampled at load, except inner-val (full, so that its AP is not biased); subsample it for the refit
            keep = ~iv | lgbm.negative_mask(y_tr, neg_w, seed)
            prm = (params or {}).get(f"{oid}/{arm}")
            o_iv = m_tr["origin"].to_numpy()[iv]
            extra: dict = {}
            if model == "lgbm":
                fit = lgbm.fit_early_stop(x_tr[it], y_tr[it], x_tr[iv], y_tr[iv], seed, prm, o_iv)
                if refit_val:  # E1.7 sensitivity: same parameters and rounds, refit on the train and the val origins (prereg section 3 item 5)
                    v_o = [o for o in cal.val if cfg.split_of(o) == "val"]
                    m_a, x_a, _ = load_arm(store, cfg, tier, oid, list(cal.train) + v_o, arm, neg_w, seed, tuple(cal.inner_val))
                    y_a = m_a["y_strict"].to_numpy()
                    keep_a = ~m_a["origin"].is_in(list(cal.inner_val)).to_numpy() | lgbm.negative_mask(y_a, neg_w, seed)
                    b = lgbm.refit(x_a[keep_a], y_a[keep_a], fit.best_round, seed, prm)
                    del x_a
                else:
                    b = lgbm.refit(x_tr[keep], y_tr[keep], fit.best_round, seed, prm)
                scores[arm] = lgbm.predict_logit(b, x_ev)
                if arm == "q5_all_tab":
                    scores.update(source_controls(b, x_ev, cols, meta_ev["origin"].to_numpy(), seed))
                imp = sorted(zip(cols, b.feature_importance("gain"), strict=True), key=lambda kv: -kv[1])[:5]
                extra = {"best_round": fit.best_round, "inner_val_ap": fit.best_ap, "top_gain": [(c, round(float(g), 1)) for c, g in imp]}
            elif model == "lr":
                c_best, ap_best, ap_c = linear.select_C(x_tr[it], y_tr[it], x_tr[iv], y_tr[iv], o_iv, seed)
                scores[arm] = linear.fit(x_tr[keep], y_tr[keep], c_best, seed).predict_logit(x_ev)
                extra = {"C": c_best, "inner_val_ap": ap_best, "ap_by_C": {str(k): v for k, v in ap_c.items()}}
            elif model == "catboost":
                cf = cboost.fit_select(x_tr[it], y_tr[it], x_tr[iv], y_tr[iv], o_iv, seed, prm)
                scores[arm] = cboost.predict_logit(cboost.refit(x_tr[keep], y_tr[keep], cf.best_round, seed, prm), x_ev)
                extra = {"best_round": cf.best_round, "inner_val_ap": cf.best_ap}
            else:
                raise ValueError(model)
            if arm == "q5_all_tab" or diag_x is None:
                diag_x = (x_ev, cols)
            info[arm] = {
                "model": model,
                "n_features": len(cols),
                "train_rows": int(keep.sum()),
                "tuned": prm is not None,
                "fit_s": round(time.perf_counter() - t1, 1),
                **extra,
            }
            if verbose:
                print(
                    f"  {oid} {arm}: {info[arm]['n_features']} cols, "
                    f"{'round ' + str(extra['best_round']) if 'best_round' in extra else 'C ' + str(extra.get('C'))}, "
                    f"{info[arm]['fit_s']} s",
                    flush=True,
                )
        # metrics per origin, macro by positives; E-dep (all) and E-retro (embargo_outcome == 0)
        table = []
        for name, s in scores.items():
            for est, mask in (
                ("E-dep", np.ones(len(y_ev), bool)),
                ("E-retro", meta_ev["embargo_outcome"].to_numpy() == 0),
            ):
                per = []
                for o in ev_origins:
                    m = mask & (meta_ev["origin"].to_numpy() == o)
                    per.append({"origin": o, **_metrics(y_ev[m], s[m])})
                macro = weighted_macro([p["ap"] for p in per], [p["pos"] for p in per])
                table.append({"arm": name, "estimand": est, "ap_macro": macro, "per_origin": per})
            for ch in ("naive", "aware", "highintent"):
                m = meta_ev["cohort"].to_numpy() == ch
                if y_ev[m].sum() > 0:
                    table.append(
                        {
                            "arm": name,
                            "estimand": f"E-dep|{ch}",
                            "ap_macro": pr_auc(y_ev[m], s[m]),
                            "per_origin": [{"n": int(m.sum()), "pos": int(y_ev[m].sum())}],
                        }
                    )
        res["outcomes"][oid] = {
            "table": table,
            "arms": info,
            "eval_rows": len(y_ev),
            "eval_pos": int(y_ev.sum()),
            "wall_s": round(time.perf_counter() - t0, 1),
            "diagnostics": diagnostics(table, meta_ev, y_ev, diag_x),
        }
        df = meta_ev.with_columns([pl.Series(f"s_{k}", v) for k, v in scores.items()]).with_columns(
            pl.col("outcome_id").alias("target"), pl.col("y_strict").alias("y")
        )
        sm = strata_masks(x_ev2, cols2) if strata else {}
        if new_user_day is not None:  # amendment A2: users first seen before / from this day (first_event index, no outcome)
            sm.update(first_seen_masks(store, meta_ev, new_user_day))
        res["outcomes"][oid]["effects"] = effects(df, list(scores), n_boot, seed, threads, sm or None)
        scored_all.append(df)
    res["_scored"] = pl.concat(scored_all, how="diagonal_relaxed")
    holm_families(res)
    return res


# ladder steps (plan 5.3, amendment A4): (name, a, b); r = AP_b / AP_a - 1
STEPS = (
    ("tgt", "q1_act", "q2_act_tgt"),
    ("primary", "q2_act_tgt", "q5_all_tab"),
    ("representation", "q2_act_tgt", "q3_act_tgt_ntv"),
    ("allocation", "q3_act_tgt_ntv", "q4_act_tgt_srcvol"),
    ("semantic", "q4_act_tgt_srcvol", "q5_all_tab"),
    ("volume_total", "q2_act_tgt", "q4_act_tgt_srcvol"),
    ("act_to_all", "q1_act", "q5_all_tab"),
    ("trans", "q5_all_tab", "q6_all_tab_trans"),
    # E1.5 controls (not part of the Holm family): scoring Q5 with the source columns missing / shuffled across users
    ("ctrl_missing_vs_q5", "q5_all_tab", "q5_src_missing"),
    ("ctrl_perm_vs_q5", "q5_all_tab", "q5_src_perm"),
    ("ctrl_missing_vs_q2", "q2_act_tgt", "q5_src_missing"),
    ("ctrl_perm_vs_q2", "q2_act_tgt", "q5_src_perm"),
)


def source_controls(
    booster, x: np.ndarray, cols: list[str], origin: np.ndarray, seed: int
) -> dict[str, np.ndarray]:
    """E1.5: score the trained Q5 model with every source column (``src*``) set to missing, and with the source
    columns permuted across users within each origin (keeps their marginal distribution, breaks the link to the user)."""
    src = [i for i, c in enumerate(cols) if c.startswith("src")]
    xm = x.copy()
    xm[:, src] = np.nan
    out = {"q5_src_missing": lgbm.predict_logit(booster, xm)}
    del xm
    rng = np.random.default_rng([seed, 99])
    xp = x.copy()
    for o in np.unique(origin):
        rows = np.flatnonzero(origin == o)
        xp[np.ix_(rows, src)] = x[np.ix_(rng.permutation(rows), src)]
    out["q5_src_perm"] = lgbm.predict_logit(booster, xp)
    return out


def strata_masks(x: np.ndarray, cols: list[str]) -> dict[str, np.ndarray]:
    """Activity deciles (60-day event count, pooled eval rows) and users without any source-domain event (act - tgt == 0)."""
    ix = {c: i for i, c in enumerate(cols)}
    k = max(int(m.group(1)) for c in cols if (m := re.fullmatch(r"act__n_(\d+)d", c)))  # longest window (60 d in the main config)
    act = x[:, ix[f"act__n_{k}d"]].astype(np.float64)
    src = act - x[:, ix[f"tgt__n_{k}d"]].astype(np.float64)
    edges = np.unique(np.quantile(act, np.linspace(0.1, 0.9, 9)))
    dec = np.digitize(act, edges, right=True)
    out = {f"dec{d + 1:02d}": dec == d for d in range(len(edges) + 1)}
    out["nosrc"], out["hassrc"] = src == 0, src > 0
    return out


def first_seen_masks(store: Store, meta: pl.DataFrame, day: int) -> dict[str, np.ndarray]:
    """Amendment A2: ``old_users`` (first_ts < day) and ``new_users`` (first_ts >= day), from the first_event index."""
    fe = pl.read_parquet(store.index_dir / "first_event.parquet", columns=["user_id", "first_ts"])
    j = meta.select("user_id").join(fe, on="user_id", how="left")
    new = (j["first_ts"].fill_null(0) >= day * DAY_US).to_numpy()
    return {"old_users": ~new, "new_users": new}


def effects(
    df: pl.DataFrame,
    scores: list[str],
    n_boot: int,
    seed: int,
    threads: int = 8,
    strata: dict[str, np.ndarray] | None = None,
) -> dict:
    """Paired user-cluster bootstrap of r = AP_b / AP_a - 1 for the ladder steps, E-retro and the cohorts (shared resamples)."""
    cols = [f"s_{k}" for k in scores]
    coh = df["cohort"].to_numpy()
    masks = {
        "retro": df["embargo_outcome"].to_numpy() == 0,
        "naive": coh == "naive",
        "aware": coh == "aware",
        "highintent": coh == "highintent",
        "nonnaive": coh != "naive",
    }
    masks.update(strata or {})
    bt = Boot(df, cols, masks)
    have = set(scores)
    pairs: list[tuple[str, str]] = [("all", c) for c in cols]
    steps = [(n, a, b) for n, a, b in STEPS if a in have and b in have]
    for a in scores:  # E1.2 transfer cells: Q2 -> Q2 + one source (add-one), Q5 -> Q5 without one source (leave-one-out)
        if a.startswith("t_add_") and "q2_act_tgt" in have:
            steps.append((f"transfer_{a[2:]}", "q2_act_tgt", a))
        if a.startswith("t_loo_") and "q5_all_tab" in have:
            steps.append((f"transfer_{a[2:]}", "q5_all_tab", a))
    for m in masks:
        pairs += [(m, f"s_{a}") for a in ("q2_act_tgt", "q5_all_tab") if a in have]
    pairs = list(dict.fromkeys(pairs))
    point, reps = bt.run(pairs, n_boot, seed, threads)
    ix = {p: i for i, p in enumerate(pairs)}

    def pair(m: str, a: str, b: str) -> dict:
        ia, ib = ix[(m, f"s_{a}")], ix[(m, f"s_{b}")]
        return rel_stats(point[ia], point[ib], reps[:, ia], reps[:, ib])

    out: dict = {
        "n_boot": n_boot,
        "ap_all": {k: float(point[ix[("all", f"s_{k}")]]) for k in scores},
        "steps": {n: {"arm_a": a, "arm_b": b, **pair("all", a, b)} for n, a, b in steps},
    }
    if {"q2_act_tgt", "q5_all_tab"} <= have:
        out["strata_primary"] = {
            m: {
                **pair(m, "q2_act_tgt", "q5_all_tab"),
                "n": int(masks[m].sum()),
                "pos": int(df["y"].to_numpy()[masks[m]].sum()),
            }
            for m in (strata or {})
        }
        out["E-retro_primary"] = pair("retro", "q2_act_tgt", "q5_all_tab")
        out["cohort_primary"] = {
            m: {
                **pair(m, "q2_act_tgt", "q5_all_tab"),
                "n": int(masks[m].sum()),
                "pos": int(df["y"].to_numpy()[masks[m]].sum()),
            }
            for m in ("naive", "aware", "highintent", "nonnaive")
        }

        # interaction: r(naive) - r(nonnaive) on shared resamples
        def r_of(m: str) -> tuple[float, np.ndarray]:
            ia, ib = ix[(m, "s_q2_act_tgt")], ix[(m, "s_q5_all_tab")]
            return point[ib] / point[ia] - 1, reps[:, ib] / reps[:, ia] - 1

        r1, v1 = r_of("naive")
        r2, v2 = r_of("nonnaive")
        d = v1 - v2
        out["interaction_naive_minus_nonnaive"] = {
            "diff": float(r1 - r2),
            "lo": float(np.nanpercentile(d, 2.5)),
            "hi": float(np.nanpercentile(d, 97.5)),
            "p": float(min(1.0, 2 * min(np.nanmean(d <= 0), np.nanmean(d >= 0)))),
        }
    return out


def holm_families(res: dict) -> None:
    """Holm over the ladder steps, one family per task (A: A1; B: B1 and B2 together), applied to the bootstrap p of r."""
    fam: dict[str, list[tuple[str, str]]] = {}
    for oid, o in res["outcomes"].items():
        for name in o.get("effects", {}).get("steps", {}):
            if name.startswith("ctrl"):
                continue
            fam.setdefault(oid[0] + ("-transfer" if name.startswith("transfer_") else ""), []).append((oid, name))
    for keys in fam.values():
        adj = holm([res["outcomes"][o]["effects"]["steps"][n]["p"] for o, n in keys])
        for (o, n), q in zip(keys, adj, strict=True):
            res["outcomes"][o]["effects"]["steps"][n]["p_holm"] = q


def _macro_ap(
    y: np.ndarray, s: np.ndarray, origin: np.ndarray, w: np.ndarray | None = None
) -> float:
    per = []
    for o in np.unique(origin):
        m = origin == o
        wm = None if w is None else w[m]
        per.append((pr_auc(y[m], s[m], wm), float(y[m].sum() if wm is None else (y[m] * wm).sum())))
    return weighted_macro([p for p, _ in per], [q for _, q in per])


def diagnostics(
    table: list[dict],
    meta: pl.DataFrame,
    y: np.ndarray,
    diag_x: tuple[np.ndarray, list[str]] | None,
) -> dict:
    """Diagnostic warnings of plan section 10 that a pilot can already raise (they are warnings, not failures)."""
    ap = {r["arm"]: r["ap_macro"] for r in table if r["estimand"] == "E-dep"}
    out: dict = {}
    heur = {k: v for k, v in ap.items() if k.startswith("q0") and k != "q0_global_pop"}
    if heur and "q1_act" in ap:
        best = max(heur, key=heur.get)
        out["act_only_vs_best_heuristic"] = {
            "q1_act": ap["q1_act"],
            "best_heuristic": best,
            "ap": heur[best],
            "warning": bool(ap["q1_act"] <= heur[best]),
        }
    full = ap.get("q5_all_tab") or ap.get("q2_act_tgt")
    if diag_x is not None and full:
        x, cols = diag_x
        origin = meta["origin"].to_numpy()
        # keep every positive and 10% of the negatives (weight 10): an unbiased AP estimate at 10x less cost
        keep = (y == 1) | (np.random.default_rng(0).random(len(y)) < 0.1)
        y, x, origin = y[keep], x[keep], origin[keep]
        w = np.where(y == 1, 1.0, 10.0)
        best = (None, 0.0)
        for j, c in enumerate(cols):
            v = np.nan_to_num(x[:, j].astype(np.float64), nan=-1e9)
            a = max(_macro_ap(y, v, origin, w), _macro_ap(y, -v, origin, w))
            best = (c, a) if a > best[1] else best
        out["single_feature_vs_full_model"] = {
            "feature": best[0],
            "ap": best[1],
            "full_ap": full,
            "ratio": best[1] / full,
            "warning": bool(best[1] > 0.9 * full),
        }
    out["planned_at_M2b"] = [
        "AP vs embargo 12 h / 48 h (g48 calendar)",
        "gain by activity decile",
        "gain without source history",
    ]
    return out


def ap_of(df: pl.DataFrame, col: str) -> float:
    return grouped_ap(df, col)
