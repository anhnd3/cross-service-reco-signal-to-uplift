"""Track M Tier 1 on val: GRU + adoption head (plan 7, 25.4, 26), E1.6b order shuffle, E1.11 target-only vs all domains, E1.12 hybrid.

Same samples, labels, calendar and history slice as Track Q (``sample_path`` / ``sequences.build_origin``). Subset S4 = the fixed 20% of users of tier S2.
Negatives are kept with probability ``w`` in train only (inner-val origins whole for early stopping), exactly as in the LightGBM ladder.
Everything is val; nothing reads test or gap.
"""

from __future__ import annotations

import json
import time
import zlib
from pathlib import Path

import numpy as np
import polars as pl
import torch

from csr.core.eval.boot import Boot, rel_stats
from csr.core.models import gru as G
from csr.core.models import lgbm
from csr.modules.adoption import sequences as SQ
from csr.modules.adoption.config_a1 import A1Config
from csr.modules.adoption.pipeline import META, load_arm, sample_path
from csr.modules.adoption.store import Store

HYBRID_ARM = "q6_all_tab_trans"


def torch_info() -> dict:
    return {
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "cuda_available": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "cudnn": torch.backends.cudnn.version(),
    }


class SeqSource:
    """Sequences of the users of one tier at any origin (on-disk cache of ``sequences.cached_origin``)."""

    def __init__(self, store: Store, cfg: A1Config, tier: str, max_len: int = SQ.MAX_LEN):
        self.store, self.cfg, self.tier, self.max_len = store, cfg, tier, max_len
        self.cells = cfg.vocab.cells

    def users(self, day: int) -> pl.DataFrame:
        parts = [pl.read_parquet(sample_path(self.store, self.tier, self.cfg, o, day), columns=["user_id"]) for o in self.cfg.outcomes]
        return pl.concat(parts).unique()

    def rows(self, meta: pl.DataFrame, oid: str, scope: str = "all", shuffle: bool = False, seed: int = 17):
        """Token arrays aligned with ``meta`` (user_id, origin)."""
        n = meta.height
        tok = np.zeros((n, self.max_len), np.int16)
        dt = np.zeros((n, self.max_len), np.int8)
        ln = np.zeros(n, np.int16)
        origin = meta["origin"].to_numpy()
        uid = meta["user_id"].to_numpy()
        for d in np.unique(origin):
            m = origin == d
            b = SQ.cached_origin(self.store, self.cfg, self.tier, int(d), self.users(int(d)), self.max_len)
            tok[m], dt[m], ln[m] = SQ.gather(b, uid[m])
        if scope == "target":
            tok, dt = SQ.restrict_to_domains(tok, dt, SQ.tgt_cells(self.cfg, self.cfg.outcomes[oid].domain))
            ln = (tok > 0).sum(1).astype(np.int16)
        elif scope != "all":
            raise ValueError(scope)
        if shuffle:
            tok, dt = SQ.shuffle_order(tok, dt, seed)
        return tok, dt, ln


def _samples(store, cfg, tier, oid, origins, neg_w, seed, full_origins) -> pl.DataFrame:
    out = []
    for d in origins:
        s = pl.read_parquet(sample_path(store, tier, cfg, oid, d)).select(*META)
        if neg_w < 1.0 and d not in full_origins:
            rng = np.random.default_rng([seed, d, zlib.crc32(oid.encode()) % 10_000])
            keep = (s["y_strict"].to_numpy() == 1) | (rng.random(s.height) < neg_w)
            s = s.filter(pl.Series(keep))
        out.append(s)
    return pl.concat(out)


EVAL_SPLIT = "val"  # set to "test" only by the test commands (after the tag); the label code refuses the locked window before it


def _origins(cfg: A1Config) -> tuple[list[int], list[int]]:
    return list(cfg.cal.train), [o for o in getattr(cfg.cal, EVAL_SPLIT) if cfg.split_of(o) == EVAL_SPLIT]


def prepare(store: Store, cfg: A1Config, tier: str, oid: str, seed: int = 17, scope: str = "all", shuffle: bool = False, neg_w: float = 0.1,
            src: SeqSource | None = None) -> dict:
    """Train rows (negatives kept with w, inner-val whole), eval rows (val, whole) and their sequences: shared by fit, refit and tuning."""
    src = src or SeqSource(store, cfg, tier)
    tr_o, ev_o = _origins(cfg)
    iv_o = tuple(cfg.cal.inner_val)
    t0 = time.perf_counter()
    m_tr = _samples(store, cfg, tier, oid, tr_o, neg_w, seed, iv_o)
    m_ev = _samples(store, cfg, tier, oid, ev_o, 1.0, seed, ())
    tok, dt, ln = src.rows(m_tr, oid, scope, shuffle, seed)
    etok, edt, eln = src.rows(m_ev, oid, scope, shuffle, seed)
    y = m_tr["y_strict"].to_numpy().astype(np.int8)
    org = m_tr["origin"].to_numpy()
    return {
        "oid": oid, "m_ev": m_ev, "tok": tok, "dt": dt, "ln": ln, "etok": etok, "edt": edt, "eln": eln, "y": y, "org": org,
        "y_ev": m_ev["y_strict"].to_numpy().astype(np.int8), "o_ev": m_ev["origin"].to_numpy(), "iv_o": iv_o,
        "it": np.flatnonzero(np.isin(org, list(cfg.cal.inner_train))), "iv": np.flatnonzero(np.isin(org, list(iv_o))),
        "n_cells": len(cfg.vocab.cells), "data_s": time.perf_counter() - t0,
    }


def run_gru(
    store: Store,
    cfg: A1Config,
    tier: str,
    oid: str,
    seed: int = 17,
    scope: str = "all",
    shuffle: bool = False,
    neg_w: float = 0.1,
    p: G.GRUParams | None = None,
    src: SeqSource | None = None,
    out_dir: Path | None = None,
    tag: str = "gru",
    data: dict | None = None,
) -> dict:
    p = p or G.GRUParams()
    d = data or prepare(store, cfg, tier, oid, seed, scope, shuffle, neg_w, src)
    y, org, iv_o = d["y"], d["org"], d["iv_o"]
    fit = G.fit(d["tok"], d["dt"], d["ln"], y, d["it"], d["iv"], org[d["iv"]], seed, d["n_cells"], SQ.N_DT, p)
    keep = np.flatnonzero(~np.isin(org, list(iv_o)) | lgbm.negative_mask(y, neg_w, seed))
    model, t_refit = G.refit(d["tok"], d["dt"], d["ln"], y, keep, fit.best_epoch, seed, d["n_cells"], SQ.N_DT, p)
    logit = G.predict(model, d["etok"], d["edt"], d["eln"])
    y_ev, o_ev, m_ev = d["y_ev"], d["o_ev"], d["m_ev"]
    res = {
        "outcome": oid, "tier": tier, "seed": seed, "scope": scope, "shuffle": shuffle, "neg_w": neg_w, "tag": tag,
        "n_train_rows": int(len(y)), "n_eval_rows": int(len(y_ev)), "pos_eval": int(y_ev.sum()),
        "best_epoch": fit.best_epoch, "inner_val_ap": fit.best_ap, "curve": fit.curve,
        "ap_val": float(lgbm.macro_ap(y_ev, logit, o_ev)),
        "prevalence": float(y_ev.mean()),
        "data_s": round(d["data_s"], 1), "fit_s": round(fit.train_s, 1), "refit_s": round(t_refit, 1),
        "gpu_hours": round((fit.train_s + t_refit) / 3600, 4), "peak_gpu_gb": round(fit.peak_gpu_gb, 2),
        "params": vars(p), **torch_info(),
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({"user_id": m_ev["user_id"], "origin": m_ev["origin"].cast(pl.Int32), "y": y_ev, "logit": logit.astype(np.float64)}).write_parquet(
            out_dir / f"preds_{tag}_{oid}_s{seed}.parquet"
        )
    return res


# ---------------------------------------------------------------- GRU tuning (plan 27.3): Optuna TPE, inner-val macro AP, one locked protocol
SPACE = {"lr": "log[3e-4, 3e-3]", "hidden": [64, 128, 256], "d_cell": [16, 32, 64], "dropout": "[0, 0.3]", "batch": [512, 1024], "patience": 3, "max_epochs": 12}
SAFETY = 1.25  # trials with hidden 256 / batch 512 cost more than the probe configuration


def _suggest(trial) -> G.GRUParams:
    return G.GRUParams(lr=trial.suggest_float("lr", 3e-4, 3e-3, log=True), hidden=trial.suggest_categorical("hidden", [64, 128, 256]),
                       d_cell=trial.suggest_categorical("d_cell", [16, 32, 64]), dropout=trial.suggest_float("dropout", 0.0, 0.3),
                       batch=trial.suggest_categorical("batch", [512, 1024]), patience=3, max_epochs=12)


def tune_gru(store: Store, cfg: A1Config, tier: str, outcomes: list[str], budget_h: float = 3.5, seed: int = 17, neg_w: float = 0.1,
             n_trials: int | None = None, src: SeqSource | None = None, log=print) -> dict:
    """One study per outcome, the same number of trials for all (derived once from a probe trial of the default configuration)."""
    import optuna

    G.require_cuda()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    src = src or SeqSource(store, cfg, tier)
    base = G.GRUParams(patience=3, max_epochs=12)
    probe: dict[str, dict] = {}
    for oid in outcomes:
        d = prepare(store, cfg, tier, oid, seed, "all", False, neg_w, src)
        f = G.fit(d["tok"], d["dt"], d["ln"], d["y"], d["it"], d["iv"], d["org"][d["iv"]], seed, d["n_cells"], SQ.N_DT, base)
        probe[oid] = {"gpu_hours": f.train_s / 3600, "inner_val_ap": f.best_ap, "best_epoch": f.best_epoch, "device": torch_info()["device"]}
        log(f"probe {oid}: {f.train_s:.0f} s, AP {f.best_ap:.5f}, epoch {f.best_epoch}")
        del d
    mean_h = float(np.mean([v["gpu_hours"] for v in probe.values()]))
    n = n_trials if n_trials else max(2, int(budget_h / (len(outcomes) * mean_h * SAFETY)))
    tot_probe = sum(v["gpu_hours"] for v in probe.values())
    caps = {o: budget_h * v["gpu_hours"] / tot_probe for o, v in probe.items()}  # proportional to the probe cost: a trial of A1 costs 2-3x one of B1
    res: dict = {"space": SPACE, "budget_gpu_h": budget_h, "n_trials": n, "n_trials_derived": n_trials is None, "safety": SAFETY, "probe": probe, "caps_gpu_h": caps,
                 "seed": seed, "tier": tier, "neg_w": neg_w, "sampler": "TPE(seed=17)", "params": {}, "studies": {}, **torch_info()}
    for oid in outcomes:
        d = prepare(store, cfg, tier, oid, seed, "all", False, neg_w, src)
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        pr = probe[oid]
        study.add_trial(optuna.trial.create_trial(
            params={"lr": base.lr, "hidden": base.hidden, "d_cell": base.d_cell, "dropout": base.dropout, "batch": base.batch}, value=pr["inner_val_ap"],
            distributions={"lr": optuna.distributions.FloatDistribution(3e-4, 3e-3, log=True), "hidden": optuna.distributions.CategoricalDistribution([64, 128, 256]),
                           "d_cell": optuna.distributions.CategoricalDistribution([16, 32, 64]), "dropout": optuna.distributions.FloatDistribution(0.0, 0.3),
                           "batch": optuna.distributions.CategoricalDistribution([512, 1024])},
            user_attrs={"gpu_hours": pr["gpu_hours"], "best_epoch": pr["best_epoch"], "device": pr["device"], "probe": True}))
        spent = [pr["gpu_hours"]]
        capped = {"hit": False}

        def objective(trial, d=d, spent=spent):
            p = _suggest(trial)
            f = G.fit(d["tok"], d["dt"], d["ln"], d["y"], d["it"], d["iv"], d["org"][d["iv"]], seed, d["n_cells"], SQ.N_DT, p)
            h = f.train_s / 3600
            spent.append(h)
            trial.set_user_attr("gpu_hours", h)
            trial.set_user_attr("best_epoch", f.best_epoch)
            trial.set_user_attr("device", torch_info()["device"])
            log(f"{oid} trial {trial.number}: AP {f.best_ap:.5f}, epoch {f.best_epoch}, {h:.3f} GPU-h")
            return f.best_ap

        def stop(study, trial, spent=spent, capped=capped, cap=caps[oid]):
            if sum(spent) > cap:
                capped["hit"] = True
                study.stop()

        study.optimize(objective, n_trials=n - 1, callbacks=[stop])
        b = study.best_trial
        res["params"][oid] = {**b.params, "patience": 3, "max_epochs": 12}
        res["studies"][oid] = {
            "best_value": b.value, "best_trial": b.number, "gpu_hours": round(sum(spent), 4), "cap_hit": capped["hit"], "n_done": len(study.trials),
            "trials": [{"n": t.number, "ap": t.value, "params": t.params, "gpu_hours": round(t.user_attrs.get("gpu_hours", 0), 4),
                        "best_epoch": t.user_attrs.get("best_epoch"), "device": t.user_attrs.get("device")} for t in study.trials],
        }
        del d
    res["gpu_hours_total"] = round(sum(s["gpu_hours"] for s in res["studies"].values()), 4)
    return res


def load_params(path: Path | None, oid: str) -> G.GRUParams:
    if path is None:
        return G.GRUParams()
    return G.GRUParams(**json.loads(path.read_text())["params"][oid])


# ---------------------------------------------------------------- LightGBM reference on the same rows (G2d compares against Q6)
def run_lgbm_arms(
    store: Store, cfg: A1Config, tier: str, oid: str, arms: tuple[str, ...] = ("q2_act_tgt", "q5_all_tab", HYBRID_ARM), seed: int = 17,
    neg_w: float = 0.1, out_dir: Path | None = None,
) -> dict:
    """Pilot protocol of the ladder (early stop on inner-val, refit) for the arms, on the rows the GRU is scored on."""
    tr_o, ev_o = _origins(cfg)
    iv_o = tuple(cfg.cal.inner_val)
    cols_out: dict[str, np.ndarray] = {}
    info: dict = {}
    meta_ev = None
    for arm in arms:
        t0 = time.perf_counter()
        m_tr, x_tr, _ = load_arm(store, cfg, tier, oid, tr_o, arm, neg_w, seed, iv_o)
        m_ev, x_ev, _ = load_arm(store, cfg, tier, oid, ev_o, arm)
        y = m_tr["y_strict"].to_numpy()
        org = m_tr["origin"].to_numpy()
        it = np.isin(org, list(cfg.cal.inner_train))
        iv = np.isin(org, list(iv_o))
        keep = ~iv | lgbm.negative_mask(y, neg_w, seed)
        f = lgbm.fit_early_stop(x_tr[it], y[it], x_tr[iv], y[iv], seed, None, org[iv])
        b = lgbm.refit(x_tr[keep], y[keep], f.best_round, seed, None)
        cols_out[f"s_{arm}"] = lgbm.predict_logit(b, x_ev)
        info[arm] = {"best_round": f.best_round, "inner_val_ap": f.best_ap, "fit_s": round(time.perf_counter() - t0, 1), "n_features": int(x_tr.shape[1])}
        meta_ev = m_ev
    df = pl.DataFrame({"user_id": meta_ev["user_id"], "origin": meta_ev["origin"].cast(pl.Int32), "y": meta_ev["y_strict"].cast(pl.Int8), **cols_out})
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        df.write_parquet(out_dir / f"preds_lgbm_{oid}_s{seed}.parquet")
    o = df["origin"].to_numpy()
    y_ev = df["y"].to_numpy()
    return {"outcome": oid, "tier": tier, "seed": seed, "arms": info,
            "ap_val": {a: float(lgbm.macro_ap(y_ev, cols_out[f"s_{a}"], o)) for a in arms}, "pos_eval": int(y_ev.sum())}


# ---------------------------------------------------------------- E1.12 hybrid (A1)
def _blocks(origins: list[int], k: int) -> list[list[int]]:
    o = sorted(origins)
    cuts = np.array_split(np.arange(len(o)), k)
    return [[o[i] for i in c] for c in cuts]


def run_hybrid(
    store: Store,
    cfg: A1Config,
    tier: str,
    oid: str = "A1",
    seed: int = 17,
    k_blocks: int = 3,
    neg_w: float = 0.1,
    n_boot: int = 1000,
    p: G.GRUParams | None = None,
    src: SeqSource | None = None,
    out_dir: Path | None = None,
    tag: str = "hybrid",
) -> dict:
    """LightGBM on Q6 vs Q6 + GRU representation with temporal cross-fitting, vs the in-sample representation, and a late fusion chosen on val."""
    p = p or G.GRUParams()
    src = src or SeqSource(store, cfg, tier)
    tr_o, ev_o = _origins(cfg)
    iv_o = tuple(cfg.cal.inner_val)
    n_cells = len(cfg.vocab.cells)
    t0 = time.perf_counter()
    m_tr, x_tr, cols = load_arm(store, cfg, tier, oid, tr_o, HYBRID_ARM, neg_w, seed, iv_o)
    m_ev, x_ev, _ = load_arm(store, cfg, tier, oid, ev_o, HYBRID_ARM)
    tok, dt, ln = src.rows(m_tr, oid)
    etok, edt, eln = src.rows(m_ev, oid)
    y = m_tr["y_strict"].to_numpy().astype(np.int8)
    org = m_tr["origin"].to_numpy()
    it = np.flatnonzero(np.isin(org, list(cfg.cal.inner_train)))
    iv = np.flatnonzero(np.isin(org, list(iv_o)))
    y_ev, o_ev = m_ev["y_strict"].to_numpy().astype(np.int8), m_ev["origin"].to_numpy()
    sub = lgbm.negative_mask(y, neg_w, seed)
    # 1. GRU selected on inner-val, then refit on the whole train (in-sample representation for train rows, final representation for val rows)
    fit = G.fit(tok, dt, ln, y, it, iv, org[iv], seed, n_cells, SQ.N_DT, p)  # train rows already subsampled at load; inner-val whole
    keep = np.flatnonzero(~np.isin(org, list(iv_o)) | sub)
    full, _ = G.refit(tok, dt, ln, y, keep, fit.best_epoch, seed, n_cells, SQ.N_DT, p)
    lg_in, e_in = G.predict(full, tok, dt, ln, emb=True)
    lg_ev, e_ev = G.predict(full, etok, edt, eln, emb=True)
    # 2. temporal cross-fitting: the encoder of block k never saw the rows of block k
    lg_cf, e_cf = np.zeros_like(lg_in), np.zeros_like(e_in)
    for blk in _blocks(tr_o, k_blocks):
        inb = np.isin(org, blk)
        rows = np.flatnonzero(~inb & (~np.isin(org, list(iv_o)) | sub))
        m, _ = G.refit(tok, dt, ln, y, rows, fit.best_epoch, seed, n_cells, SQ.N_DT, p)
        lg_cf[inb], e_cf[inb] = G.predict(m, tok[inb], dt[inb], ln[inb], emb=True)
    t_gru = time.perf_counter() - t0

    # 3. LightGBM, one protocol (pilot parameters, early stop on inner-val, refit) for the three feature sets
    def lgb_scores(xt: np.ndarray, xe: np.ndarray) -> tuple[np.ndarray, int, np.ndarray]:
        f = lgbm.fit_early_stop(xt[it], y[it], xt[iv], y[iv], seed, None, org[iv])
        b = lgbm.refit(xt[keep], y[keep], f.best_round, seed, None)
        return lgbm.predict_logit(b, xe), f.best_round, f.booster.predict(xt[iv], raw_score=True, num_iteration=f.best_round).astype(np.float64)  # last: inner-train model on inner-val

    base, r0, base_iv = lgb_scores(x_tr, x_ev)
    cf, r1, _ = lgb_scores(np.hstack([x_tr, e_cf, lg_cf[:, None]]), np.hstack([x_ev, e_ev, lg_ev[:, None]]))
    ins, r2, _ = lgb_scores(np.hstack([x_tr, e_in, lg_in[:, None]]), np.hstack([x_ev, e_ev, lg_ev[:, None]]))
    # 4. late fusion (plan 27.2): weighted average of the standardised logits of LightGBM Q6 and the GRU. The weight is chosen on the inner-val origins
    #    with the models fitted on inner-train only, then kept fixed when val is scored (no label of val is used).
    z = lambda a: (a - a.mean()) / (a.std() + 1e-12)
    gru_iv = G.predict(fit.model, tok[iv], dt[iv], ln[iv])
    grid = np.linspace(0, 1, 11)
    aps_iv = [lgbm.macro_ap(y[iv], (1 - w) * z(base_iv) + w * z(gru_iv), org[iv]) for w in grid]
    w_best = float(grid[int(np.argmax(aps_iv))])
    fusion = (1 - w_best) * z(base) + w_best * z(lg_ev)
    aps = [lgbm.macro_ap(y_ev, (1 - w) * z(base) + w * z(lg_ev), o_ev) for w in grid]  # descriptive only: the curve on val, not used to choose
    df = pl.DataFrame(
        {"user_id": m_ev["user_id"], "origin": m_ev["origin"].cast(pl.Int32), "y": y_ev, "target": oid, "s_q6": base, "s_gru": lg_ev,
         "s_hyb_cf": cf, "s_hyb_in": ins, "s_fusion": fusion}
    )
    cols_b = ["s_q6", "s_gru", "s_hyb_cf", "s_hyb_in", "s_fusion"]
    point, reps = Boot(df, cols_b).run([("all", c) for c in cols_b], n_boot, seed)
    ix = {c: i for i, c in enumerate(cols_b)}
    rel = lambda a, b: rel_stats(point[ix[a]], point[ix[b]], reps[:, ix[a]], reps[:, ix[b]])
    res = {
        "outcome": oid, "tier": tier, "seed": seed, "k_blocks": k_blocks, "blocks": _blocks(tr_o, k_blocks), "n_boot": n_boot,
        "ap": {c: float(point[ix[c]]) for c in cols_b},
        "hybrid_cf_vs_q6": rel("s_q6", "s_hyb_cf"), "hybrid_in_vs_q6": rel("s_q6", "s_hyb_in"),
        "hybrid_cf_vs_in": rel("s_hyb_in", "s_hyb_cf"), "gru_vs_q6": rel("s_q6", "s_gru"), "fusion_vs_q6": rel("s_q6", "s_fusion"),
        "fusion_weight_gru": w_best, "fusion_weight_chosen_on": "inner_val", "fusion_grid_ap_inner_val": [float(a) for a in aps_iv], "fusion_grid_ap_val_descriptive": [float(a) for a in aps],
        "gru_best_epoch": fit.best_epoch, "lgbm_rounds": {"q6": r0, "cf": r1, "in": r2},
        "gru_s": round(t_gru, 1), "n_features": [int(x_tr.shape[1]), int(x_tr.shape[1]) + e_cf.shape[1] + 1],
        "gpu_hours": round(t_gru / 3600, 4), **torch_info(),
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        df.write_parquet(out_dir / f"preds_{tag}_{oid}_s{seed}.parquet")
    return res
