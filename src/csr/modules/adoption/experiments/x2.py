"""Extension X2 (prereg section 8): where the gain of Q5 over Q2 comes from. Descriptive, explains the model and not behaviour; val first, then once on the test.

Grouped permutation importance of Q5 (source domain / semantic family / window) per cohort, TreeSHAP by group per cohort and the naive vs non-naive contrast of the
source-semantics SHAP (LightGBM has no SHAP interaction values, so the contrast of conditional means stands in for the interaction and is reported as such), a model-free
bridge table of source families (touched vs not touched in the last 60 days, naive users) with its rank correlation with the SHAP ranking, the re-ranking analysis
(users moved into the top 1% / 5% by Q5 against Q2) and the recency of the last source event. Only event-derived features are used. The Q5 feature set holds no
category of the source items (``category`` and ``brand`` have no snapshot time and are a sensitivity), so "semantic family" = surface x action of the source events.

Q5 is retrained identically to the ladder (tier S2, tuned parameters, early stop on the inner-val origins, refit) on the CPU; it is scored on a fixed 25% of the users of tier S3.
"""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from csr.core.eval.boot import Boot, rel_stats
from csr.core.models import lgbm
from csr.modules.adoption.config_a1 import A1Config
from csr.modules.adoption.pipeline import load_arm
from csr.modules.adoption.store import Store

COHORTS = ("all", "naive", "aware", "highintent")
USER_MOD = 4  # fixed 25% of the users: user_id % 4 == 0


def parse(col: str) -> tuple[str, str, str] | None:
    """(domain, family, window) of a source feature; None for target, activity and other features."""
    p = col.split("__")
    if p[0] == "src":
        if len(p) == 5:
            return p[1], f"{p[2]}/{p[3]}", p[4]
        name = p[2]
        for w in ("1d", "7d", "30d", "60d"):
            if name.endswith("_" + w):
                return p[1], name[: -len(w) - 1], w
        return p[1], name, "any"
    if p[0] == "srcvol":
        return p[1], "volume", p[2].split("_")[-1]
    return None


def groups(cols: list[str]) -> dict[str, list[int]]:
    g: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(cols):
        k = parse(c)
        if k is None:
            g["ref/" + c.split("__")[0]].append(i)  # target and activity blocks as reference groups
            continue
        d, f, w = k
        g[f"domain/{d}"].append(i)
        g[f"family/{d}/{f}"].append(i)
        g[f"window/{w}"].append(i)
    return dict(g)


def fam_cols(cols: list[str]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(cols):
        k = parse(c)
        if k and k[1] != "volume":
            out[f"{k[0]}/{k[1]}"].append(i)
    return dict(out)


def _agg(user_inv: np.ndarray, n_users: int, *arrs: np.ndarray) -> list[np.ndarray]:
    return [np.bincount(user_inv, weights=a.astype(np.float64), minlength=n_users) for a in arrs]


def rate_ratio(user_inv: np.ndarray, n_users: int, grp1: np.ndarray, grp0: np.ndarray, y: np.ndarray, n_boot: int, seed: int) -> dict:
    """Positive rate of group 1 over group 0 with a user-cluster bootstrap (counts aggregated per user, so a replicate costs O(users))."""
    n1, y1, n0, y0 = _agg(user_inv, n_users, grp1, grp1 * y, grp0, grp0 * y)
    rng = np.random.default_rng(seed)

    def stat(c):
        a, b = (c @ y1) / max(c @ n1, 1e-12), (c @ y0) / max(c @ n0, 1e-12)
        return a, b, (a / b if b > 0 else np.nan)

    a, b, r = stat(np.ones(n_users))
    reps = np.array([stat(np.bincount(rng.integers(0, n_users, n_users), minlength=n_users).astype(np.float64))[2] for _ in range(n_boot)])
    lo, hi = np.nanpercentile(reps, [2.5, 97.5]) if np.isfinite(reps).any() else (np.nan, np.nan)
    return {"rate1": float(a), "rate0": float(b), "lift": float(r), "lo": float(lo), "hi": float(hi), "n1": int(grp1.sum()), "n0": int(grp0.sum()), "pos1": int((grp1 * y).sum()), "pos0": int((grp0 * y).sum())}


def run_x2(store: Store, cfg: A1Config, oid: str, split: str, params: dict | None, main_preds: Path | None, seed: int = 17, neg_w: float = 0.1,
           n_boot: int = 200, n_shap: int = 150_000, log=print, tier_train: str = "S2", tier_eval: str = "S3") -> dict:
    t0 = time.perf_counter()
    arm, cal = "q5_all_tab", cfg.cal
    iv_o = tuple(cal.inner_val)
    m_tr, x_tr, cols = load_arm(store, cfg, tier_train, oid, list(cal.train), arm, neg_w, seed, iv_o)
    y_tr, o_tr = m_tr["y_strict"].to_numpy(), m_tr["origin"].to_numpy()
    it, iv = np.isin(o_tr, list(cal.inner_train)), np.isin(o_tr, list(iv_o))
    keep = ~iv | lgbm.negative_mask(y_tr, neg_w, seed)
    fit = lgbm.fit_early_stop(x_tr[it], y_tr[it], x_tr[iv], y_tr[iv], seed, params, o_tr[iv])
    booster = lgbm.refit(x_tr[keep], y_tr[keep], fit.best_round, seed, params)
    del x_tr, m_tr
    ev_o = [o for o in getattr(cal, split) if cfg.split_of(o) == split]
    meta, x, _ = load_arm(store, cfg, tier_eval, oid, ev_o, arm)
    sel = (meta["user_id"].to_numpy() % USER_MOD) == 0
    meta, x = meta.filter(pl.Series(sel)), x[sel]
    y = meta["y_strict"].to_numpy().astype(np.int8)
    coh = meta["cohort"].to_numpy()
    uid = meta["user_id"].to_numpy()
    users, inv = np.unique(uid, return_inverse=True)
    log(f"{oid}: Q5 retrained in {time.perf_counter() - t0:.0f} s ({fit.best_round} rounds), {len(y):,} eval rows ({int(y.sum())} positives) of 25% of the users")
    res: dict = {"outcome": oid, "split": split, "rows": int(len(y)), "positives": int(y.sum()), "rounds": fit.best_round, "n_boot": n_boot}

    # ---- grouped permutation importance (paired bootstrap, per cohort)
    G = groups(cols)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    base = lgbm.predict_logit(booster, x)
    df = pl.DataFrame({"user_id": uid, "target": oid, "origin": meta["origin"].to_numpy(), "y": y, "s_base": base})
    sc: dict[str, np.ndarray] = {}
    xperm = x[perm]
    for name, idx in G.items():
        xp = x.copy()
        xp[:, idx] = xperm[:, idx]
        sc[name] = lgbm.predict_logit(booster, xp)
        del xp
    del xperm
    df = df.with_columns([pl.Series(f"s_{k}", v) for k, v in sc.items()])
    names = list(sc)
    masks = {c: coh == c for c in COHORTS[1:]}
    bt = Boot(df, ["s_base"] + [f"s_{k}" for k in names], masks)
    pairs = [(m, c) for m in COHORTS for c in ["s_base"] + [f"s_{k}" for k in names]]
    point, reps = bt.run(pairs, n_boot, seed)
    ix = {p: i for i, p in enumerate(pairs)}
    res["perm_importance"] = {m: {k: rel_stats(point[ix[(m, "s_base")]], point[ix[(m, f"s_{k}")]], reps[:, ix[(m, "s_base")]], reps[:, ix[(m, f"s_{k}")]]) for k in names} for m in COHORTS}
    res["ap_base"] = {m: float(point[ix[(m, "s_base")]]) for m in COHORTS}
    del df, sc, reps

    # ---- TreeSHAP by group, per cohort (a fixed sample of rows)
    rows = np.random.default_rng(seed + 1).choice(len(y), size=min(n_shap, len(y)), replace=False)
    contrib = booster.predict(x[rows], pred_contrib=True)[:, :-1]
    fam = fam_cols(cols)
    gs = {f"domain/{k.split('/')[1]}": v for k, v in G.items() if k.startswith("domain/")}
    gs.update({k: v for k, v in G.items() if k.startswith("ref/")})
    shap: dict = {"groups": {}, "families": {}}
    for m in COHORTS:
        mk = np.ones(len(rows), bool) if m == "all" else coh[rows] == m
        shap["groups"][m] = {k: {"mean_abs": float(np.abs(contrib[mk][:, v].sum(1)).mean()), "mean": float(contrib[mk][:, v].sum(1).mean())} for k, v in gs.items()}
        shap["families"][m] = {k: {"mean_abs": float(np.abs(contrib[mk][:, v].sum(1)).mean()), "mean": float(contrib[mk][:, v].sum(1).mean())} for k, v in fam.items()}
    src_idx = [i for i, c in enumerate(cols) if parse(c)]
    s_src = contrib[:, src_idx].sum(1)
    naive = coh[rows] == "naive"
    ur = np.unique(uid[rows], return_inverse=True)[1]
    bsh = np.random.default_rng(seed + 2)
    nu = ur.max() + 1
    cnt_n, sum_n = np.bincount(ur, weights=naive.astype(float), minlength=nu), np.bincount(ur, weights=s_src * naive, minlength=nu)
    cnt_o, sum_o = np.bincount(ur, weights=(~naive).astype(float), minlength=nu), np.bincount(ur, weights=s_src * (~naive), minlength=nu)
    d = []
    for k in range(n_boot + 1):
        c = np.ones(nu) if k == 0 else np.bincount(bsh.integers(0, nu, nu), minlength=nu).astype(float)
        d.append((c @ sum_n) / max(c @ cnt_n, 1e-9) - (c @ sum_o) / max(c @ cnt_o, 1e-9))
    shap["source_shap_naive_minus_nonnaive"] = {"diff": float(d[0]), "lo": float(np.percentile(d[1:], 2.5)), "hi": float(np.percentile(d[1:], 97.5)),
                                                "note": "mean sum of the SHAP values of all source features, naive minus non-naive cohort; stands in for the SHAP interaction (not available in LightGBM)"}
    res["shap"] = shap

    # ---- model-free bridge table: naive users who touched a source family in the last 60 days vs not
    nv = coh == "naive"
    bridge = []
    for k, idx in fam.items():
        c60 = [i for i in idx if cols[i].endswith("60d")]
        if not c60:
            continue
        touched = (x[:, c60] > 0).any(1) & nv
        untouched = (~(x[:, c60] > 0).any(1)) & nv
        if touched.sum() < 200 or int((touched * y).sum()) < 5:
            continue
        r = rate_ratio(inv, len(users), touched, untouched, y, n_boot, seed)
        bridge.append({"family": k, **r, "shap_mean_abs_naive": shap["families"]["naive"][k]["mean_abs"]})
    if len(bridge) >= 3:
        from scipy.stats import spearmanr

        rho = spearmanr([b["lift"] for b in bridge], [b["shap_mean_abs_naive"] for b in bridge])
        res["bridge_spearman"] = {"rho": float(rho.statistic), "p": float(rho.pvalue), "n": len(bridge)}
    res["bridge"] = sorted(bridge, key=lambda b: -b["lift"])

    # ---- recency: the shortest window with a source event (naive users)
    src_cols = [(i, parse(c)[2]) for i, c in enumerate(cols) if parse(c) and parse(c)[1] != "volume" and parse(c)[2] in ("1d", "7d", "30d", "60d")]
    rec = np.full(len(y), 99)
    for w, o in (("60d", 60), ("30d", 30), ("7d", 7), ("1d", 1)):
        ii = [i for i, ww in src_cols if ww == w]
        rec = np.where((x[:, ii] > 0).any(1), o, rec)
    res["recency"] = []
    # reference = the "<= 60 days" group (last source event 30 to 60 days before the origin): the "no source event in 60 days" group has no adopters (a lift against it is undefined)
    base_grp = nv & (rec == 60)
    res["recency_reference"] = {"last_source_event_within_days": 60, "n": int(base_grp.sum()), "pos": int((base_grp * y).sum()), "rate": float((base_grp * y).sum() / max(base_grp.sum(), 1)),
                                "n_no_source_event_60d": int((nv & (rec == 99)).sum()), "pos_no_source_event_60d": int(((nv & (rec == 99)) * y).sum())}
    for o in (1, 7, 30):
        gmask = nv & (rec == o)
        if gmask.sum() >= 200 and base_grp.sum() >= 200:
            res["recency"].append({"last_source_event_within_days": o, **rate_ratio(inv, len(users), gmask, base_grp, y, n_boot, seed)})
    del x

    # ---- re-ranking Q2 -> Q5 from the scores of the main run (same split, tier S3)
    if main_preds is not None:
        mp = (pl.scan_parquet(main_preds).filter((pl.col("target") == oid) & (pl.col("user_id") % USER_MOD == 0) & pl.col("model").is_in(["lightgbm_act_tgt", "lightgbm"]))
              .select("user_id", "origin_day", "model", "logit", "label_strict", "cohort").collect())
        a = mp.filter(pl.col("model") == "lightgbm_act_tgt").select("user_id", "origin_day", pl.col("logit").alias("s2"), pl.col("label_strict").alias("y"), "cohort")
        b = mp.filter(pl.col("model") == "lightgbm").select("user_id", "origin_day", pl.col("logit").alias("s5"))
        j = a.join(b, on=["user_id", "origin_day"])
        rr = []
        uj, invj = np.unique(j["user_id"].to_numpy(), return_inverse=True)
        yj, cj = j["y"].to_numpy().astype(np.int8), j["cohort"].to_numpy()
        for p in (0.01, 0.05):
            in5, in2 = np.zeros(j.height, bool), np.zeros(j.height, bool)
            for o in j["origin_day"].unique().to_list():
                mo = (j["origin_day"] == o).to_numpy()
                for s, tgt in (("s5", in5), ("s2", in2)):
                    v = j[s].to_numpy()
                    thr = np.quantile(v[mo], 1 - p)
                    tgt[mo] = v[mo] >= thr
            for name, mask in (("all", np.ones(j.height, bool)), ("naive", cj == "naive")):
                moved_in, moved_out = in5 & ~in2 & mask, in2 & ~in5 & mask
                rr.append({"top": p, "cohort": name, "moved_in_n": int(moved_in.sum()), "moved_out_n": int(moved_out.sum()),
                           **rate_ratio(invj, len(uj), moved_in, moved_out, yj, n_boot, seed), "overlap": float((in5 & in2 & mask).sum() / max((in5 & mask).sum(), 1))})
        res["rerank"] = rr
    res["seconds"] = round(time.perf_counter() - t0)
    return res
