"""Track M Tier 1 on val: GRU + adoption head (plan 7, 25.4, 26), E1.6b order shuffle, E1.11 target-only vs all domains, E1.12 hybrid.

Same samples, labels, calendar and history slice as Track Q (``sample_path`` / ``sequences.build_origin``). Subset S4 = the fixed 20% of users of tier S2.
Negatives are kept with probability ``w`` in train only (inner-val origins whole for early stopping), exactly as in the LightGBM ladder.
Everything is val; nothing reads test or gap.
"""

from __future__ import annotations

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


def _origins(cfg: A1Config) -> tuple[list[int], list[int]]:
    return list(cfg.cal.train), [o for o in cfg.cal.val if cfg.split_of(o) == "val"]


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
) -> dict:
    p = p or G.GRUParams()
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
    it = np.flatnonzero(np.isin(org, list(cfg.cal.inner_train)))
    iv = np.flatnonzero(np.isin(org, list(iv_o)))
    n_cells = len(cfg.vocab.cells)
    t_data = time.perf_counter() - t0
    fit = G.fit(tok, dt, ln, y, it, iv, org[iv], seed, n_cells, SQ.N_DT, p)
    keep = np.flatnonzero(~np.isin(org, list(iv_o)) | lgbm.negative_mask(y, neg_w, seed))
    model, t_refit = G.refit(tok, dt, ln, y, keep, fit.best_epoch, seed, n_cells, SQ.N_DT, p)
    logit = G.predict(model, etok, edt, eln)
    y_ev = m_ev["y_strict"].to_numpy().astype(np.int8)
    o_ev = m_ev["origin"].to_numpy()
    res = {
        "outcome": oid, "tier": tier, "seed": seed, "scope": scope, "shuffle": shuffle, "neg_w": neg_w, "tag": tag,
        "n_train_rows": int(len(y)), "n_eval_rows": int(len(y_ev)), "pos_eval": int(y_ev.sum()),
        "best_epoch": fit.best_epoch, "inner_val_ap": fit.best_ap, "curve": fit.curve,
        "ap_val": float(lgbm.macro_ap(y_ev, logit, o_ev)),
        "prevalence": float(y_ev.mean()),
        "data_s": round(t_data, 1), "fit_s": round(fit.train_s, 1), "refit_s": round(t_refit, 1),
        "gpu_hours": round((fit.train_s + t_refit) / 3600, 4), "peak_gpu_gb": round(fit.peak_gpu_gb, 2),
        "params": vars(p), **torch_info(),
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({"user_id": m_ev["user_id"], "origin": m_ev["origin"].cast(pl.Int32), "y": y_ev, "logit": logit.astype(np.float64)}).write_parquet(
            out_dir / f"preds_{tag}_{oid}_s{seed}.parquet"
        )
    del tok, dt, ln, etok, edt, eln
    return res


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
    def lgb_scores(xt: np.ndarray, xe: np.ndarray) -> tuple[np.ndarray, int]:
        f = lgbm.fit_early_stop(xt[it], y[it], xt[iv], y[iv], seed, None, org[iv])
        b = lgbm.refit(xt[keep], y[keep], f.best_round, seed, None)
        return lgbm.predict_logit(b, xe), f.best_round

    base, r0 = lgb_scores(x_tr, x_ev)
    cf, r1 = lgb_scores(np.hstack([x_tr, e_cf, lg_cf[:, None]]), np.hstack([x_ev, e_ev, lg_ev[:, None]]))
    ins, r2 = lgb_scores(np.hstack([x_tr, e_in, lg_in[:, None]]), np.hstack([x_ev, e_ev, lg_ev[:, None]]))
    # 4. late fusion: weighted average of the standardised logits of LightGBM Q6 and the GRU, weight chosen on val (as pre-specified in plan 7)
    z = lambda a: (a - a.mean()) / (a.std() + 1e-12)
    grid = np.linspace(0, 1, 11)
    aps = [lgbm.macro_ap(y_ev, (1 - w) * z(base) + w * z(lg_ev), o_ev) for w in grid]
    w_best = float(grid[int(np.argmax(aps))])
    fusion = (1 - w_best) * z(base) + w_best * z(lg_ev)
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
        "fusion_weight_gru": w_best, "fusion_grid_ap": [float(a) for a in aps],
        "gru_best_epoch": fit.best_epoch, "lgbm_rounds": {"q6": r0, "cf": r1, "in": r2},
        "gru_s": round(t_gru, 1), "n_features": [int(x_tr.shape[1]), int(x_tr.shape[1]) + e_cf.shape[1] + 1],
        "gpu_hours": round(t_gru / 3600, 4), **torch_info(),
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        df.write_parquet(out_dir / f"preds_hybrid_{oid}_s{seed}.parquet")
    return res
