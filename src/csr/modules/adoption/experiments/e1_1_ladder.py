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

import time

import numpy as np
import polars as pl

from csr.core.eval.bootstrap import grouped_ap, paired_bootstrap
from csr.core.eval.metrics import lift_at_k, pr_auc, roc_auc, weighted_macro
from csr.core.models import lgbm
from csr.modules.adoption.config_a1 import A1Config
from csr.modules.adoption.pipeline import load_arm
from csr.modules.adoption.store import Store

BASELINES = ("q0_global_pop", "q0_cohort_pop", "q0_frequency", "q0_recency", "q0_target_engagement")
PRIMARY = ("q2_act_tgt", "q5_all_tab")  # Arm A vs Arm B


def _metrics(y: np.ndarray, s: np.ndarray) -> dict:
    return {"n": len(y), "pos": int(y.sum()), "prevalence": float(y.mean()),
            "ap": pr_auc(y, s), "auc": roc_auc(y, s),
            **{f"lift@{int(k * 100)}": lift_at_k(y, s, k) for k in (0.01, 0.05, 0.10)}}


def baseline_scores(meta: pl.DataFrame, x: np.ndarray, cols: list[str], train: pl.DataFrame, users: pl.DataFrame | None,
                    neg_w: float = 1.0) -> dict[str, np.ndarray]:
    """Q0: scores for the eval rows. ``x`` comes from the act_tgt arm, ``train`` holds (user_id, y) of train rows
    (negatives kept with probability ``neg_w``: rates are corrected by weighting them 1 / neg_w)."""
    ix = {c: i for i, c in enumerate(cols)}
    out = {"q0_global_pop": np.zeros(len(meta)),  # one constant: AP equals prevalence (floor)
           "q0_frequency": x[:, ix["act__n_30d"]].astype(np.float64),
           "q0_recency": -np.nan_to_num(x[:, ix["act__recency_h"]], nan=1e9).astype(np.float64),
           "q0_target_engagement": x[:, ix["tgt__n_30d"]].astype(np.float64) + 0.1 * x[:, ix["tgt__n_7d"]]}
    if users is not None:
        a = train.join(users, on="user_id", how="left").group_by("region", "socdem_cluster").agg(
            pl.col("y_strict").sum().alias("p"), ((pl.len() - pl.col("y_strict").sum()) / neg_w).alias("n0"))
        pos, neg = float(train["y_strict"].sum()), float((train.height - train["y_strict"].sum()) / neg_w)
        base = pos / (pos + neg)
        a = a.with_columns(((pl.col("p") + 20 * base) / (pl.col("p") + pl.col("n0") + 20)).alias("rate"))  # smoothed cell rate
        j = meta.select("user_id").join(users, on="user_id", how="left").join(a.select("region", "socdem_cluster", "rate"),
                                                                                on=["region", "socdem_cluster"], how="left")
        out["q0_cohort_pop"] = j["rate"].fill_null(base).to_numpy()
    return out


def run_ladder(store: Store, cfg: A1Config, tier: str, outcomes: list[str], arms: list[str], eval_split: str = "val",
               seed: int = 17, neg_w: float = 1.0, n_boot: int = 200, params: dict[str, dict] | None = None,
               users: pl.DataFrame | None = None, verbose: bool = True) -> dict:
    cal = cfg.cal
    ev_origins = list(getattr(cal, eval_split))
    ev_origins = [o for o in ev_origins if cfg.split_of(o) == eval_split]
    res: dict = {"tier": tier, "eval_split": eval_split, "seed": seed, "neg_w": neg_w, "calendar": cal.name, "outcomes": {}}
    scored_all = []
    for oid in outcomes:
        t0 = time.perf_counter()
        meta_ev, x_ev2, cols2 = load_arm(store, cfg, tier, oid, ev_origins, "q2_act_tgt")
        meta_tr, _, _ = load_arm(store, cfg, tier, oid, [o for o in cal.train if o not in cal.inner_val], "q2_act_tgt", neg_w, seed)
        y_ev = meta_ev["y_strict"].to_numpy()
        scores: dict[str, np.ndarray] = baseline_scores(meta_ev, x_ev2, cols2, meta_tr, users, neg_w)
        info: dict = {}
        diag_x: tuple[np.ndarray, list[str]] | None = None
        for arm in arms:
            if arm.startswith("q0"):
                continue
            t1 = time.perf_counter()
            try:
                m_tr, x_tr, cols = load_arm(store, cfg, tier, oid, list(cal.train), arm, neg_w, seed, tuple(cal.inner_val))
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
            fit = lgbm.fit_early_stop(x_tr[it], y_tr[it], x_tr[iv], y_tr[iv], seed, prm, m_tr["origin"].to_numpy()[iv])
            b = lgbm.refit(x_tr[keep], y_tr[keep], fit.best_round, seed, prm)
            scores[arm] = lgbm.predict_logit(b, x_ev)
            if arm == "q5_all_tab" or diag_x is None:
                diag_x = (x_ev, cols)
            imp = sorted(zip(cols, b.feature_importance("gain"), strict=True), key=lambda kv: -kv[1])[:5]
            info[arm] = {"n_features": len(cols), "best_round": fit.best_round, "train_rows": int(keep.sum()),
                         "inner_val_ap": fit.best_ap, "tuned": prm is not None,
                         "fit_s": round(time.perf_counter() - t1, 1), "top_gain": [(c, round(float(g), 1)) for c, g in imp]}
            if verbose:
                print(f"  {oid} {arm}: {info[arm]['n_features']} cols, round {fit.best_round}, {info[arm]['fit_s']} s", flush=True)
        # metrics per origin, macro by positives; E-dep (all) and E-retro (embargo_outcome == 0)
        table = []
        for name, s in scores.items():
            for est, mask in (("E-dep", np.ones(len(y_ev), bool)), ("E-retro", meta_ev["embargo_outcome"].to_numpy() == 0)):
                per = []
                for o in ev_origins:
                    m = mask & (meta_ev["origin"].to_numpy() == o)
                    per.append({"origin": o, **_metrics(y_ev[m], s[m])})
                macro = weighted_macro([p["ap"] for p in per], [p["pos"] for p in per])
                table.append({"arm": name, "estimand": est, "ap_macro": macro, "per_origin": per})
            for ch in ("naive", "aware", "highintent"):
                m = meta_ev["cohort"].to_numpy() == ch
                if y_ev[m].sum() > 0:
                    table.append({"arm": name, "estimand": f"E-dep|{ch}", "ap_macro": pr_auc(y_ev[m], s[m]),
                                  "per_origin": [{"n": int(m.sum()), "pos": int(y_ev[m].sum())}]})
        res["outcomes"][oid] = {"table": table, "arms": info, "eval_rows": len(y_ev),
                                "eval_pos": int(y_ev.sum()), "wall_s": round(time.perf_counter() - t0, 1),
                                "diagnostics": diagnostics(table, meta_ev, y_ev, diag_x)}
        df = meta_ev.with_columns([pl.Series(f"s_{k}", v) for k, v in scores.items()]).with_columns(
            pl.col("outcome_id").alias("target"), pl.col("y_strict").alias("y"))
        if all(a in scores for a in PRIMARY):
            r = paired_bootstrap(df, f"s_{PRIMARY[0]}", f"s_{PRIMARY[1]}", n_boot, seed)
            res["outcomes"][oid]["primary_pilot"] = {"a": PRIMARY[0], "b": PRIMARY[1], **r.__dict__,
                                                      "rel_delta": (r.b / r.a - 1) if r.a else None,
                                                      "note": "pipeline pilot, S1, start parameters: not a result"}
        scored_all.append(df)
    res["_scored"] = pl.concat(scored_all, how="diagonal_relaxed")
    return res


def _macro_ap(y: np.ndarray, s: np.ndarray, origin: np.ndarray, w: np.ndarray | None = None) -> float:
    per = []
    for o in np.unique(origin):
        m = origin == o
        wm = None if w is None else w[m]
        per.append((pr_auc(y[m], s[m], wm), float(y[m].sum() if wm is None else (y[m] * wm).sum())))
    return weighted_macro([p for p, _ in per], [q for _, q in per])


def diagnostics(table: list[dict], meta: pl.DataFrame, y: np.ndarray, diag_x: tuple[np.ndarray, list[str]] | None) -> dict:
    """Diagnostic warnings of plan section 10 that a pilot can already raise (they are warnings, not failures)."""
    ap = {r["arm"]: r["ap_macro"] for r in table if r["estimand"] == "E-dep"}
    out: dict = {}
    heur = {k: v for k, v in ap.items() if k.startswith("q0") and k != "q0_global_pop"}
    if heur and "q1_act" in ap:
        best = max(heur, key=heur.get)
        out["act_only_vs_best_heuristic"] = {"q1_act": ap["q1_act"], "best_heuristic": best, "ap": heur[best],
                                             "warning": bool(ap["q1_act"] <= heur[best])}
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
        out["single_feature_vs_full_model"] = {"feature": best[0], "ap": best[1], "full_ap": full,
                                               "ratio": best[1] / full, "warning": bool(best[1] > 0.9 * full)}
    out["planned_at_M2b"] = ["AP vs embargo 12 h / 48 h (g48 calendar)", "gain by activity decile", "gain without source history"]
    return out


def ap_of(df: pl.DataFrame, col: str) -> float:
    return grouped_ap(df, col)
