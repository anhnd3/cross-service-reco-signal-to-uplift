"""X4 (docs/prereg/a1_x4_learners.md + amendment 1): non-sequential learner classes on the Q2 / Q5 feature sets, GPU only, val only.

Protocol shared by every arm (prereg section 3 and 4): Optuna TPE seed 17, objective = macro AP of the inner-val origins {1213, 1220} with the model fitted on
inner-train (origins 1150..1192) of the S2 train table (negatives kept with w = 0.1, inner-val whole), trial 0 = the probe configuration, at most 50 trials or
0.5 GPU-hours per study. Final fits: seeds 17 / 23 / 42, refit on all train origins for the rounds / epochs chosen on inner-val, scored on the tier-S3 rows of
the val origins {1235, 1242, 1249}. No LightGBM and no CatBoost anywhere; every stage asserts CUDA. The test origins and the gap origin are never read.

``SMOKE`` (set by the CLI flag ``--smoke``): nothing metric-like is returned, printed or saved (APs are replaced by None); used for preflight on tier S1.
"""

from __future__ import annotations

import json
import subprocess
import threading
import time
import weakref
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl
import torch

from csr.core.eval.gpuboot import gpu_macro_ap, require_cuda
from csr.core.models import lgbm
from csr.modules.adoption import perf_xgb as P
from csr.modules.adoption.config_a1 import A1Config
from csr.modules.adoption.experiments.track_m import _origins, torch_info
from csr.modules.adoption.pipeline import load_arm
from csr.modules.adoption.store import Store

SMOKE = False
OUTCOMES = ("A1", "B1", "B2")
FS = {"q2": "q2_act_tgt", "q5": "q5_all_tab"}
SEEDS = (17, 23, 42)
NEG_W = 0.1
SCORE_CHUNK = 400_000
MAX_TRIALS, CAP_GPU_H = 50, 0.5


def M(v):
    """Metric guard: ``None`` in smoke mode."""
    return None if SMOKE else v


def say(msg: str) -> None:
    print(msg, flush=True)


class Mon:
    """Polls nvidia-smi (VRAM in use, utilisation) while a block runs; ``summary`` gives the peak VRAM and the mean utilisation."""

    def __init__(self, poll: float = 1.0):
        self.poll, self.vram, self.util, self._stop = poll, [], [], threading.Event()
        self.t0 = time.perf_counter()

    @staticmethod
    def read() -> tuple[float, float]:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.strip().split(",")
            return float(out[0]), float(out[1])
        except Exception:
            return float("nan"), float("nan")

    def _run(self):
        while not self._stop.is_set():
            m, u = self.read()
            self.vram.append(m)
            self.util.append(u)
            self._stop.wait(self.poll)

    def __enter__(self):
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self.th.join()

    def summary(self) -> dict:
        v = [x for x in self.vram if x == x]
        u = [x for x in self.util if x == x]
        return {"vram_peak_mib": max(v, default=None), "gpu_util_mean_pct": round(float(np.mean(u)), 1) if u else None, "wall_s": round(time.perf_counter() - self.t0, 1)}


# ------------------------------------------------------------------------------------------------ data
class ArmData:
    """S2 train table (negatives kept with w, inner-val whole) of one (outcome, feature set) and the lazily loaded tier-S3 val rows."""

    def __init__(self, store: Store, cfg: A1Config, oid: str, fs: str, tier_train: str = "S2", tier_eval: str = "S3", neg_w: float = NEG_W, seed: int = 17):
        self.store, self.cfg, self.oid, self.fs, self.arm, self.tier_eval, self.neg_w, self.seed = store, cfg, oid, fs, FS[fs], tier_eval, neg_w, seed
        tr_o, self.ev_o = _origins(cfg)
        assert set(self.ev_o) <= set(cfg.cal.val) and not set(self.ev_o) & (set(cfg.cal.test) | set(cfg.cal.gap)), "X4 reads val origins only"
        self.iv_o = tuple(cfg.cal.inner_val)
        self.meta, self.x, self.cols = load_arm(store, cfg, tier_train, oid, tr_o, self.arm, neg_w, seed, self.iv_o)
        self.y = self.meta["y_strict"].to_numpy().astype(np.int8)
        self.org = self.meta["origin"].to_numpy()
        self.it = np.flatnonzero(np.isin(self.org, list(cfg.cal.inner_train)))
        self.iv = np.flatnonzero(np.isin(self.org, list(self.iv_o)))
        self.keep = np.flatnonzero(~np.isin(self.org, list(self.iv_o)) | lgbm.negative_mask(self.y, neg_w, seed))  # refit rows: inner-val origins subsampled like the others
        self.cohort = self.meta["cohort"].to_numpy()

    def iv_frame(self) -> pl.DataFrame:
        return self.meta[self.iv].select("user_id", pl.col("origin").cast(pl.Int32), pl.col("y_strict").cast(pl.Int8).alias("y"))

    def eval_chunks(self):
        """(meta of one val origin with user_id, origin, y, cohort; x float32), origin by origin."""
        for d in self.ev_o:
            m, x, _ = load_arm(self.store, self.cfg, self.tier_eval, self.oid, [d], self.arm)
            yield m.select("user_id", pl.col("origin").cast(pl.Int32), pl.col("y_strict").cast(pl.Int8).alias("y"), "cohort"), x
            del x


def write_preds(path: Path, meta: pl.DataFrame, logit: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta.select("user_id", "origin", "y").with_columns(pl.Series("logit", np.asarray(logit, np.float64))).write_parquet(path)


# ------------------------------------------------------------------------------------------------ search spaces and the tuner
XGB_SPACE = {"eta": ("float", 0.02, 0.2, True), "max_depth": ("int", 3, 10), "min_child_weight": ("float", 1.0, 500.0, True), "subsample": ("float", 0.4, 1.0, False),
             "colsample_bytree": ("float", 0.3, 1.0, False), "reg_lambda": ("float", 1e-3, 100.0, True), "reg_alpha": ("float", 1e-4, 10.0, True),
             "gamma": ("float", 1e-3, 10.0, True), "max_bin": ("cat", [128, 256])}
XGB_PROBE = {"eta": 0.1, "max_depth": 8, "min_child_weight": 5.0, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0, "gamma": 0.0, "max_bin": 256}
TABM_SPACE = {"lr": ("float", 3e-4, 3e-3, True), "d": ("cat", [128, 256, 512]), "blocks": ("cat", [1, 2, 3]), "dropout": ("float", 0.0, 0.4, False), "batch": ("cat", [1024, 2048])}
TABM_PROBE = {"lr": 1e-3, "d": 256, "blocks": 2, "dropout": 0.1, "batch": 1024}
REALMLP_SPACE = {"lr": ("float", 0.005, 0.15, True), "wd": ("float", 1e-4, 0.1, True), "p_drop": ("float", 0.0, 0.4, False), "hidden_width": ("cat", [128, 256, 512]),
                 "n_hidden_layers": ("cat", [2, 3, 4]), "batch_size": ("cat", [512, 1024, 2048]), "num_emb_type": ("cat", ["none", "pbld"]), "ls_eps": ("float", 0.0, 0.1, False)}
REALMLP_PROBE = None  # pytabkit RealMLP_TD_S defaults with batch_size 1024 (filled by RealMLPLearner.probe_params)
SPACES = {"xgb": (XGB_SPACE, XGB_PROBE), "tabm": (TABM_SPACE, TABM_PROBE), "realmlp": (REALMLP_SPACE, None)}


def suggest_from(space: dict, trial) -> dict:
    out = {}
    for k, s in space.items():
        if s[0] == "float":
            out[k] = trial.suggest_float(k, s[1], s[2], log=s[3])
        elif s[0] == "int":
            out[k] = trial.suggest_int(k, s[1], s[2])
        else:
            out[k] = trial.suggest_categorical(k, s[1])
    return out


def dists_from(space: dict) -> dict:
    import optuna.distributions as D

    out = {}
    for k, s in space.items():
        out[k] = D.FloatDistribution(s[1], s[2], log=s[3]) if s[0] == "float" else D.IntDistribution(s[1], s[2]) if s[0] == "int" else D.CategoricalDistribution(s[1])
    return out


def clip_to(space: dict, p: dict) -> dict:
    """Probe values outside the declared range (alpha 0, gamma 0) are recorded in the Optuna history at the nearest bound; the probe itself runs unclipped."""
    out = {}
    for k, s in space.items():
        v = p[k]
        out[k] = min(max(v, s[1]), s[2]) if s[0] in ("float", "int") else (v if v in s[1] else s[1][0])
    return out


def tune_study(key: str, space: dict, probe: dict, objective, seed: int = 17, max_trials: int = MAX_TRIALS, cap_h: float = CAP_GPU_H, log=say) -> dict:
    """Optuna TPE; ``objective(params) -> (macro AP of inner-val, info dict)``. Trial 0 = ``probe``. Stops at ``max_trials`` or when the GPU-hours reach ``cap_h``."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    trials, spent = [], [0.0]

    def one(params: dict, n: int):
        t0 = time.perf_counter()
        ap, info = objective(params)
        h = (time.perf_counter() - t0) / 3600
        spent[0] += h
        trials.append({"n": n, "params": params, "ap": M(float(ap)), "gpu_hours": round(h, 4), **{k: v for k, v in info.items() if k != "iv_logit"}})
        log(f"{key} trial {n}: {'ap hidden (smoke)' if SMOKE else f'AP {ap:.5f}'}, {h:.3f} GPU-h")
        return float(ap)

    ap0 = one(probe, 0)
    raws = [ap0]
    import optuna.trial as ot

    study.add_trial(ot.create_trial(params=clip_to(space, probe), distributions=dists_from(space), value=ap0))
    cap_hit = False
    while len(trials) < max_trials:
        if spent[0] >= cap_h:
            cap_hit = True
            break
        tr = study.ask()
        params = suggest_from(space, tr)
        raws.append(one(params, len(trials)))
        study.tell(tr, raws[-1])
    b = int(np.argmax(raws))  # trial 0 wins ties
    best = trials[b]
    return {"best_params": best["params"], "best_value": best["ap"], "best_trial": best["n"], "n_done": len(trials), "cap_hit": cap_hit, "gpu_hours": round(spent[0], 4),
            "max_trials": max_trials, "cap_gpu_h": cap_h, "sampler": f"TPE(seed={seed})", "trials": trials}


# ------------------------------------------------------------------------------------------------ XGBoost on the GPU
def xgb_params(p: dict, seed: int, objective: str = "binary:logistic", extra: dict | None = None) -> dict:
    return {"objective": objective, "device": "cuda", "tree_method": "hist", "nthread": P.nthread(), "seed": seed, "verbosity": 0,  # nthread: 6 unless CSR_XGB_NTHREAD (set by the scheduler workers)
            **{k: (int(v) if k in ("max_depth", "max_bin") else float(v)) for k, v in p.items()}, **(extra or {})}


def _dm(x, y, ref=None, max_bin: int = 256, group: np.ndarray | None = None):
    import xgboost as xgb

    d = xgb.QuantileDMatrix(x, y, ref=ref, max_bin=max_bin)
    if group is not None:
        d.set_group(group)
    return d


def group_sizes(org: np.ndarray) -> np.ndarray:
    """Sizes of the consecutive runs of equal origin (rows are concatenated origin by origin): the ``rank:map`` groups."""
    cut = np.flatnonzero(np.diff(org) != 0)
    return np.diff(np.r_[0, cut + 1, len(org)])


def _arr(x):
    """An array, or a zero-argument function returning it (the fast path builds the train / inner-val slices only on a DMatrix cache miss)."""
    return x() if callable(x) else x


def xgb_fit_es(x_tr, y_tr, x_va, y_va, org_va, p: dict, seed: int, extra: dict | None = None, objective: str = "binary:logistic", fobj=None, group: np.ndarray | None = None,
               check: int = 25, patience: int = 6, max_rounds: int = 2000, *, fast: bool | None = None, dm_cache: P.DMCache | None = None, dm_key=None, margin: str | None = None) -> dict:
    """Early stopping by the macro AP of the inner-val origins: checkpoint every ``check`` rounds, ``patience`` checkpoints, at most ``max_rounds`` rounds.

    Default path (``fast`` false, ``CSR_XGB_FAST`` unset): the original code, plus a ``timing`` dict in the result. ``fast=True`` (or ``CSR_XGB_FAST=1``): see ``perf_xgb``; ``x_tr`` / ``x_va``
    may then be zero-argument functions, ``dm_cache`` + ``dm_key`` (which must identify the arrays) reuse the DMatrices of the earlier trials, ``margin`` picks the margin mode.
    """
    if P.fast_enabled(fast):
        return _xgb_fit_es_fast(x_tr, y_tr, x_va, y_va, org_va, p, seed, extra, objective, fobj, group, check, patience, max_rounds, dm_cache, dm_key, margin)
    import xgboost as xgb

    require_cuda()
    tm = P.Timer()
    t0 = time.perf_counter()
    mb = int(p["max_bin"])
    with tm.span("data_s"):
        dtr = _dm(_arr(x_tr), y_tr, None, mb, group)
        dva = xgb.QuantileDMatrix(_arr(x_va), y_va, ref=dtr, max_bin=mb)
    bst = xgb.Booster(xgb_params(p, seed, objective, extra), [dtr])
    best, bad, curve, n = (-1.0, 0), 0, [], 0
    while n < max_rounds:
        with tm.span("train_s"):
            for i in range(n, n + check):
                bst.update(dtr, i, fobj=fobj)
        n += check
        with tm.span("eval_s"):
            ap = gpu_macro_ap(y_va, bst.predict(dva, output_margin=True, iteration_range=(0, n)), org_va)
        curve.append((n, ap))
        if ap > best[0]:
            best, bad = (ap, n), 0
        else:
            bad += 1
            if bad >= patience:
                break
    with tm.span("eval_s"):
        iv = bst.predict(dva, output_margin=True, iteration_range=(0, best[1])).astype(np.float64)
    total = time.perf_counter() - t0
    return {"best_ap": best[0], "best_round": best[1], "curve": curve, "iv_logit": iv, "train_s": total, "booster": bst, "fast": False,
            "timing": tm.as_dict(total_s=total, n_checks=len(curve), dm_hit=False)}


def _xgb_fit_es_fast(x_tr, y_tr, x_va, y_va, org_va, p, seed, extra, objective, fobj, group, check, patience, max_rounds, dm_cache, dm_key, margin) -> dict:
    """Fast path of ``xgb_fit_es``. Same boosting calls as the default path on the same DMatrices (so the booster is the same); differs only in where the DMatrices come from (cache),
    how the inner-val margins of the checkpoints are obtained (``perf_xgb.MarginTracker``) and in the explicit ``nthread`` of the DMatrix construction."""
    import xgboost as xgb

    require_cuda()
    tm = P.Timer()
    t0 = time.perf_counter()
    mb, nth, mode = int(p["max_bin"]), P.nthread(), P.margin_mode(margin)

    def build():
        dtr = xgb.QuantileDMatrix(_arr(x_tr), y_tr, ref=None, max_bin=mb, nthread=nth)
        if group is not None:
            dtr.set_group(group)
        return dtr, xgb.QuantileDMatrix(_arr(x_va), y_va, ref=dtr, max_bin=mb, nthread=nth)

    with tm.span("data_s"):
        if dm_cache is not None and dm_key is not None:
            (dtr, dva), hit = dm_cache.get((dm_key, mb, None if group is None else group.tobytes()), build)
        else:
            (dtr, dva), hit = build(), False
    bst = xgb.Booster(xgb_params(p, seed, objective, extra), [dtr, dva] if mode == "cache" else [dtr])
    mt = P.MarginTracker(bst, dva, mode, check)
    best, bad, curve, n = (-1.0, 0), 0, [], 0
    while n < max_rounds:
        with tm.span("train_s"):
            for i in range(n, n + check):
                bst.update(dtr, i, fobj=fobj)
        n += check
        with tm.span("eval_s"):
            ap = gpu_macro_ap(y_va, mt.margin(n), org_va)
        curve.append((n, ap))
        if ap > best[0]:
            best, bad = (ap, n), 0
        else:
            bad += 1
            if bad >= patience:
                break
    with tm.span("eval_s"):  # the returned scores come from the same call as in the default path
        iv = bst.predict(dva, output_margin=True, iteration_range=(0, best[1])).astype(np.float64)
    total = time.perf_counter() - t0
    return {"best_ap": best[0], "best_round": best[1], "curve": curve, "iv_logit": iv, "train_s": total, "booster": bst, "fast": True,
            "timing": tm.as_dict(total_s=total, n_checks=len(curve), dm_hit=bool(hit), margin_mode=mt.mode)}


def xgb_refit(x, y, rounds: int, p: dict, seed: int, extra: dict | None = None, objective: str = "binary:logistic", fobj=None, group: np.ndarray | None = None):
    import xgboost as xgb

    d = _dm(x, y, None, int(p["max_bin"]), group)
    return xgb.train(xgb_params(p, seed, objective, extra), d, num_boost_round=rounds, obj=fobj)


def xgb_margin(bst, x: np.ndarray) -> np.ndarray:
    import xgboost as xgb

    return bst.predict(xgb.DMatrix(x), output_margin=True).astype(np.float64)


# ------------------------------------------------------------------------------------------------ learners (preprocessing, fit on inner-train, refit, predict)
class XGBLearner:
    name = "xgb"
    space, probe = XGB_SPACE, XGB_PROBE

    def __init__(self, prep: ArmData, fast: bool | None = None):
        self.fast = P.fast_enabled(fast)
        self.dm_cache = P.DMCache() if self.fast else None  # one cache per learner = per study; ``close`` frees it
        self._owner = None

    def close(self) -> None:
        if self.dm_cache is not None:
            self.dm_cache.close()
        self._owner = None

    def transform(self, x: np.ndarray) -> np.ndarray:
        return x

    def fit_inner(self, d: ArmData, p: dict, seed: int) -> dict:
        if self.fast:
            if self._owner is None or self._owner() is not d:  # a different data object (another seed): the cached DMatrices are not valid
                self.dm_cache.clear()
                self._owner = weakref.ref(d)
            r = xgb_fit_es(lambda: d.x[d.it], d.y[d.it], lambda: d.x[d.iv], d.y[d.iv], d.org[d.iv], p, seed, fast=True, dm_cache=self.dm_cache, dm_key="inner")
        else:
            r = xgb_fit_es(d.x[d.it], d.y[d.it], d.x[d.iv], d.y[d.iv], d.org[d.iv], p, seed, fast=False)
        r["best"] = r["best_round"]
        return r

    def refit(self, d: ArmData, p: dict, fit: dict, seed: int):
        t0 = time.perf_counter()
        m = xgb_refit(d.x[d.keep], d.y[d.keep], fit["best_round"], p, seed)
        return m, time.perf_counter() - t0

    def predict(self, model, xt: np.ndarray) -> np.ndarray:
        return xgb_margin(model, xt)


class TabMLearner:
    name = "tabm"
    space, probe = TABM_SPACE, TABM_PROBE

    def __init__(self, prep: ArmData):
        from csr.core.models import tabm as TM

        self.TM = TM
        self.sc = TM.Scaler(prep.x, seed=17)  # fitted on the seed-17 train table for every seed (a preprocessing fitted on train rows only)
        self._cache: tuple | None = None

    def transform(self, x: np.ndarray) -> np.ndarray:
        return self.sc.transform(x)

    def _params(self, p: dict):
        return self.TM.TabParams(lr=float(p["lr"]), d=int(p["d"]), blocks=int(p["blocks"]), dropout=float(p["dropout"]), batch=int(p["batch"]))

    def _train_x(self, d: ArmData) -> np.ndarray:
        if self._cache is None or self._cache[0] is not d:  # one transformed copy at a time
            self._cache = (d, self.transform(d.x))
        return self._cache[1]

    def fit_inner(self, d: ArmData, p: dict, seed: int) -> dict:
        xs = self._train_x(d)
        f = self.TM.fit(xs, d.y, d.it, d.iv, d.org[d.iv], seed, self._params(p))
        return {"best_ap": f.best_ap, "best": f.best_epoch, "curve": f.curve, "iv_logit": self.TM.predict(f.model, xs[d.iv]).astype(np.float64), "train_s": f.train_s,
                "peak_gpu_gb": f.peak_gpu_gb, "model": f.model}

    def refit(self, d: ArmData, p: dict, fit: dict, seed: int):
        m, t = self.TM.refit(self._train_x(d), d.y, d.keep, fit["best"], seed, self._params(p))
        return m, t

    def predict(self, model, xt: np.ndarray) -> np.ndarray:
        return self.TM.predict(model, xt).astype(np.float64)


class MedianFlag:
    """RealMLP input: train-median imputation plus one NaN flag per column (330 inputs for Q5), fitted on train rows only."""

    def __init__(self, x: np.ndarray):
        self.med = np.nan_to_num(np.nanmedian(x[:: max(1, len(x) // 500_000)], axis=0), nan=0.0).astype(np.float32)

    def transform(self, x: np.ndarray) -> np.ndarray:
        nanm = np.isnan(x)
        return np.concatenate([np.where(nanm, self.med[None, :], x), nanm.astype(np.float32)], axis=1)


class RealMLPLearner:
    """pytabkit RealMLP_TD_S on the GPU. Early stopping inside pytabkit on the cross-entropy of the inner-val rows (positives + negatives kept with w, the prior of
    the training rows); the AP objective of the studies is computed on the whole inner-val. The final model is the inner-train fit (no refit on the inner-val origins)."""

    name = "realmlp"
    space = REALMLP_SPACE

    def __init__(self, prep: ArmData):
        self.mf = MedianFlag(prep.x)
        self.probe = {}
        self._cache: tuple | None = None

    def transform(self, x: np.ndarray) -> np.ndarray:
        return self.mf.transform(x)

    def _train_x(self, d: ArmData) -> np.ndarray:
        if self._cache is None or self._cache[0] is not d:
            self._cache = (d, self.transform(d.x))
        return self._cache[1]

    def _clf(self, p: dict, seed: int):
        from pytabkit import RealMLP_TD_S_Classifier

        kw = {k: v for k, v in p.items() if k not in ("batch_size",)}
        return RealMLP_TD_S_Classifier(device="cuda", random_state=seed, batch_size=int(p.get("batch_size", 1024)), n_epochs=256, verbosity=0, n_threads=6, use_early_stopping=True,
                                       early_stopping_additive_patience=10, early_stopping_multiplicative_patience=1.0, val_metric_name="cross_entropy",
                                       **{k: (int(v) if k in ("hidden_width", "n_hidden_layers") else v) for k, v in kw.items()})

    def fit_inner(self, d: ArmData, p: dict, seed: int) -> dict:
        require_cuda()
        t0 = time.perf_counter()
        xs = self._train_x(d)
        sub = d.iv[lgbm.negative_mask(d.y[d.iv], d.neg_w, seed)]
        clf = self._clf(p, seed)
        clf.fit(xs[d.it], d.y[d.it].astype(int), xs[sub], d.y[sub].astype(int))
        lg = self._logit(clf, xs[d.iv])
        return {"best_ap": gpu_macro_ap(d.y[d.iv], lg, d.org[d.iv]), "best": None, "curve": None, "iv_logit": lg, "train_s": time.perf_counter() - t0, "model": clf}

    def refit(self, d: ArmData, p: dict, fit: dict, seed: int):
        return fit["model"], 0.0

    @staticmethod
    def _logit(clf, xt: np.ndarray) -> np.ndarray:
        q = np.clip(clf.predict_proba(xt)[:, 1].astype(np.float64), 1e-7, 1 - 1e-7)
        return np.log(q / (1 - q))

    def predict(self, model, xt: np.ndarray) -> np.ndarray:
        return self._logit(model, xt)


LEARNERS = {"xgb": XGBLearner, "tabm": TabMLearner, "realmlp": RealMLPLearner}


def realmlp_probe_params() -> dict:
    """The probe configuration of RealMLP (trial 0): pytabkit RealMLP_TD_S defaults with batch_size 1024, written out so that it is part of the Optuna history (keys absent from the pytabkit defaults are its own defaults: wd 0, p_drop 0, num_emb_type none)."""
    from pytabkit.models.sklearn.default_params import DefaultParams

    d = DefaultParams.RealMLP_TD_S_CLASS
    hs = d.get("hidden_sizes")
    return {"lr": float(d.get("lr", 0.04)), "wd": float(d.get("wd", 0.0)), "p_drop": float(d.get("p_drop", 0.0)), "hidden_width": int(hs[0]) if isinstance(hs, list) and hs else 256,
            "n_hidden_layers": len(hs) if isinstance(hs, list) and hs else 3, "batch_size": 1024, "num_emb_type": str(d.get("num_emb_type", "none")), "ls_eps": float(d.get("ls_eps", 0.1))}


# ------------------------------------------------------------------------------------------------ tuning and final fits (xgb, tabm, realmlp)
def tune_arm(store: Store, cfg: A1Config, arm: str, studies: list[tuple[str, str]], out_json: Path, max_trials: int = MAX_TRIALS, cap_h: float = CAP_GPU_H,
             tier: str = "S2", log=say) -> dict:
    """One Optuna study per (outcome, feature set); results accumulate in ``out_json`` and finished studies are skipped when the stage is restarted."""
    require_cuda()
    res = json.loads(out_json.read_text()) if out_json.exists() else {"arm": arm, "protocol": "TPE seed 17; objective macro AP of inner-val {1213,1220}; trial 0 = probe", "studies": {}, **torch_info()}
    for oid, fs in studies:
        key = f"{oid}/{fs}"
        if key in res["studies"]:
            log(f"{arm} {key}: study already done, skipped")
            continue
        d = ArmData(store, cfg, oid, fs, tier, "S3", NEG_W, 17)
        L = LEARNERS[arm](d)
        probe = L.probe if arm != "realmlp" else realmlp_probe_params()

        def objective(p, d=d, L=L):
            f = L.fit_inner(d, p, 17)
            info = {"best": f["best"], "fit_s": round(f["train_s"], 1)}
            if f.get("timing") and (P.timing_enabled() or f.get("fast")):
                info["timing"] = f["timing"]
            return f["best_ap"], info

        with Mon() as mon:
            st = tune_study(f"{arm} {key}", L.space, probe, objective, 17, max_trials, cap_h, log)
        st["device"], st["monitor"] = torch_info()["device"], mon.summary()
        res["studies"][key] = st
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(res, indent=1, default=float))
        getattr(L, "close", lambda: None)()  # frees the DMatrix cache of the fast path
        del d, L
        torch.cuda.empty_cache()
    res["gpu_hours_total"] = round(sum(s["gpu_hours"] for s in res["studies"].values()), 4)
    out_json.write_text(json.dumps(res, indent=1, default=float))
    return res


def run_arm(store: Store, cfg: A1Config, arm: str, params_json: Path, out_dir: Path, outcomes=OUTCOMES, fsets=("q2", "q5"), seeds=SEEDS, tier_train: str = "S2",
            tier_eval: str = "S3", log=say) -> list[dict]:
    """Final fits for every (outcome, feature set, seed): fit on inner-train (early stop on inner-val), refit, score the S3 val rows. Seed 17 also exports the
    inner-val scores of the inner-train model (the ensemble weights are chosen on them)."""
    require_cuda()
    params = json.loads(params_json.read_text())["studies"]
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for oid in outcomes:
        for fs in fsets:
            if all((out_dir / "runs" / f"{arm}_{fs}_{oid}_s{sd}.json").exists() for sd in seeds) and (out_dir / "iv" / f"{arm}_{fs}_{oid}.parquet").exists():
                log(f"{arm} {oid} {fs}: already done, skipped")  # a restarted stage resumes at the first unfinished cell
                continue
            p = params[f"{oid}/{fs}"]["best_params"]
            d17 = ArmData(store, cfg, oid, fs, tier_train, tier_eval, NEG_W, 17)
            L = LEARNERS[arm](d17)
            models, info = {}, {}
            with Mon() as mon:
                for seed in seeds:
                    d = d17 if seed == 17 else ArmData(store, cfg, oid, fs, tier_train, tier_eval, NEG_W, seed)
                    f = L.fit_inner(d, p, seed)
                    if seed == 17:
                        write_preds(out_dir / "iv" / f"{arm}_{fs}_{oid}.parquet", d.iv_frame(), f["iv_logit"])
                    m, t_refit = L.refit(d, p, f, seed)
                    models[seed] = m
                    info[seed] = {"best": f["best"], "inner_val_ap": M(float(f["best_ap"])), "fit_s": round(f["train_s"], 1), "refit_s": round(t_refit, 1), "n_train_rows": int(len(d.keep))}
                    if d is not d17:
                        del d
                    f.pop("model", None)
                    f.pop("booster", None)
                t0 = time.perf_counter()
                metas, logits = [], {s: [] for s in seeds}
                for meta, x in d17.eval_chunks():
                    xt = L.transform(x)
                    del x
                    for seed in seeds:
                        logits[seed].append(np.concatenate([L.predict(models[seed], xt[lo : lo + SCORE_CHUNK]) for lo in range(0, len(xt), SCORE_CHUNK)]))
                    metas.append(meta)
                    del xt
                t_score = time.perf_counter() - t0
            meta = pl.concat(metas)
            for seed in seeds:
                lg = np.concatenate(logits[seed])
                assert np.isfinite(lg).all(), f"{arm} {oid} {fs} seed {seed}: non-finite scores"
                write_preds(out_dir / "preds" / f"{arm}_{fs}_{oid}_s{seed}.parquet", meta, lg)
                r = {"arm": arm, "outcome": oid, "fs": fs, "seed": seed, "params": p, **info[seed], "n_eval_rows": meta.height, "score_s": round(t_score, 1), "rows_per_s": round(meta.height * len(seeds) / max(t_score, 1e-9)),
                     "ap_val": M(float(gpu_macro_ap(meta["y"].to_numpy(), lg, meta["origin"].to_numpy()))), "gpu_hours": round((info[seed]["fit_s"] + info[seed]["refit_s"]) / 3600, 4),
                     **mon.summary(), **{k: v for k, v in torch_info().items() if k == "device"}, "concurrent": False}
                (out_dir / "runs").mkdir(parents=True, exist_ok=True)
                (out_dir / "runs" / f"{arm}_{fs}_{oid}_s{seed}.json").write_text(json.dumps(r, indent=1, default=float))
                results.append(r)
            log(f"{arm} {oid} {fs}: done, {len(seeds)} seeds, score {t_score:.0f} s, rows/s {results[-1]['rows_per_s']}")
            del d17, L, models
            torch.cuda.empty_cache()
    return results


# ------------------------------------------------------------------------------------------------ TabICLv2
TABICL_CKPT = "tabicl-classifier-v2-20260212.ckpt"
TABICL_GRID = [(c, n) for c in (25_000, 50_000) for n in (4, 8)]
TABICL_CAP_H = 7.0
TABICL_CHUNK = 5000


def tabicl_context(d: ArmData, rows: np.ndarray, n_ctx: int, seed: int) -> np.ndarray:
    """All positives among ``rows`` plus randomly sampled negatives (seeded), at most ``n_ctx`` rows."""
    rng = np.random.default_rng(seed)
    pos, neg = rows[d.y[rows] == 1], rows[d.y[rows] == 0]
    if len(pos) >= n_ctx:
        return np.sort(rng.choice(pos, n_ctx, replace=False))
    return np.sort(np.r_[pos, rng.choice(neg, min(len(neg), n_ctx - len(pos)), replace=False)])


def tabicl_fit(x: np.ndarray, y: np.ndarray, n_est: int, seed: int):
    from tabicl import TabICLClassifier

    require_cuda()
    clf = TabICLClassifier(device="cuda", n_estimators=n_est, batch_size=1, kv_cache="kv", random_state=seed, allow_auto_download=True, verbose=False)
    clf.fit(x, y.astype(int))
    return clf


def tabicl_logit(clf, x: np.ndarray, chunk: int = TABICL_CHUNK) -> np.ndarray:
    out = []
    for lo in range(0, len(x), chunk):
        q = np.clip(clf.predict_proba(x[lo : lo + chunk])[:, 1].astype(np.float64), 1e-7, 1 - 1e-7)
        out.append(np.log(q / (1 - q)))
    return np.concatenate(out) if out else np.empty(0)


def tabicl_user_sample(d: ArmData) -> np.ndarray:
    """25% of the inner-val users: uhash_v1 bucket in the lowest quarter of the S2 buckets (S2 = buckets 0..19, so buckets < 5)."""
    from csr.core.hashing import uhash_v1

    h = d.meta[d.iv].select(uhash_v1(pl.col("user_id")).alias("h"))["h"].to_numpy()
    return d.iv[h < 5]


def tabicl_grid(store: Store, cfg: A1Config, out_json: Path, studies=None, grid=TABICL_GRID, tier: str = "S2", log=say) -> dict:
    require_cuda()
    res = json.loads(out_json.read_text()) if out_json.exists() else {"arm": "tabicl", "grid": [list(g) for g in grid], "studies": {}, **torch_info()}
    for oid in OUTCOMES if studies is None else [s[0] for s in studies]:
        for fs in ("q2", "q5"):
            key = f"{oid}/{fs}"
            if key in res["studies"] or (studies is not None and (oid, fs) not in studies):
                continue
            d = ArmData(store, cfg, oid, fs, tier, "S3", NEG_W, 17)
            sub = tabicl_user_sample(d)
            cfgs, t_all = [], 0.0
            with Mon() as mon:
                for n_ctx, n_est in grid:
                    t0 = time.perf_counter()
                    ctx = tabicl_context(d, d.it, n_ctx, 17)
                    clf = tabicl_fit(d.x[ctx], d.y[ctx], n_est, 17)
                    lg = tabicl_logit(clf, d.x[sub])
                    ap = gpu_macro_ap(d.y[sub], lg, d.org[sub])
                    h = (time.perf_counter() - t0) / 3600
                    t_all += h
                    cfgs.append({"context": n_ctx, "n_estimators": n_est, "ap": M(float(ap)), "gpu_hours": round(h, 4), "n_query": int(len(sub)), "n_context_rows": int(len(ctx))})
                    log(f"tabicl {key} context {n_ctx} est {n_est}: {'ap hidden (smoke)' if SMOKE else f'AP {ap:.5f}'}, {h:.3f} GPU-h")
                    del clf
                    torch.cuda.empty_cache()
            aps = [c["ap"] if c["ap"] is not None else 0.0 for c in cfgs]
            b = cfgs[int(np.argmax(aps))] if not SMOKE else cfgs[0]
            res["studies"][key] = {"configs": cfgs, "best": {"context": b["context"], "n_estimators": b["n_estimators"]}, "gpu_hours": round(t_all, 4), "monitor": mon.summary(),
                                   "probe_config": {"context": 50_000, "n_estimators": 4}}
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(res, indent=1, default=float))
            del d
    res["gpu_hours_total"] = round(sum(s["gpu_hours"] for s in res["studies"].values()), 4)
    out_json.write_text(json.dumps(res, indent=1, default=float))
    return res


def tabicl_run(store: Store, cfg: A1Config, grid_json: Path, out_dir: Path, outcomes=OUTCOMES, fsets=("q2", "q5"), seeds=SEEDS, tier_train: str = "S2", tier_eval: str = "S3",
               cap_h: float = TABICL_CAP_H, log=say) -> list[dict]:
    """Final scorings (seeds = context samples) under the 7 GPU-hour cap of the arm (grid + inner-val scorings + final scorings). Seed 17 is done for every
    (outcome, feature set) first; seeds 23 and 42 only while the estimated cost still fits under the cap, otherwise they are dropped and recorded."""
    require_cuda()
    grid = json.loads(grid_json.read_text())
    used = [float(grid.get("gpu_hours_total", 0.0))]
    dropped, results = [], []
    rate: list[float] = []  # measured rows per second per n_estimators=4 unit
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for oid in outcomes:
            for fs in fsets:
                b = grid["studies"][f"{oid}/{fs}"]["best"]
                if (out_dir / "runs" / f"tabicl_{fs}_{oid}_s{seed}.json").exists():
                    used[0] += json.loads((out_dir / "runs" / f"tabicl_{fs}_{oid}_s{seed}.json").read_text())["gpu_hours"]
                    continue
                n_rows = sum(pl.scan_parquet(store_sample(store, cfg, tier_eval, oid, o)).select(pl.len()).collect().item() for o in cfg.cal.val)
                est = (n_rows / (np.mean(rate) if rate else 4000.0)) / 3600 * (b["n_estimators"] / 4)
                if seed != seeds[0] and used[0] + est > cap_h:
                    dropped.append({"seed": seed, "outcome": oid, "fs": fs, "estimated_h": round(est, 2), "used_h": round(used[0], 2)})
                    log(f"tabicl {oid} {fs} seed {seed}: dropped (cap {cap_h} GPU-h)")
                    continue
                d = ArmData(store, cfg, oid, fs, tier_train, tier_eval, NEG_W, seed)
                with Mon() as mon:
                    t_all = time.perf_counter()
                    if seed == 17:  # inner-val scores of the inner-train context (members of the ensemble)
                        ctx = tabicl_context(d, d.it, b["context"], seed)
                        clf = tabicl_fit(d.x[ctx], d.y[ctx], b["n_estimators"], seed)
                        write_preds(out_dir / "iv" / f"tabicl_{fs}_{oid}.parquet", d.iv_frame(), tabicl_logit(clf, d.x[d.iv]))
                        del clf
                    ctx = tabicl_context(d, d.keep, b["context"], seed)
                    clf = tabicl_fit(d.x[ctx], d.y[ctx], b["n_estimators"], seed)
                    t0 = time.perf_counter()
                    metas, lgs = [], []
                    for meta, x in d.eval_chunks():
                        lgs.append(tabicl_logit(clf, x))
                        metas.append(meta)
                        del x
                    t_score = time.perf_counter() - t0
                meta, lg = pl.concat(metas), np.concatenate(lgs)
                assert np.isfinite(lg).all()
                write_preds(out_dir / "preds" / f"tabicl_{fs}_{oid}_s{seed}.parquet", meta, lg)
                rate.append(meta.height / max(t_score, 1e-9) * (4 / b["n_estimators"]))
                h = (time.perf_counter() - t_all) / 3600
                used[0] += h
                r = {"arm": "tabicl", "outcome": oid, "fs": fs, "seed": seed, "params": b, "n_context_rows": int(len(ctx)), "n_eval_rows": meta.height, "score_s": round(t_score, 1),
                     "rows_per_s": round(meta.height / max(t_score, 1e-9)), "ap_val": M(float(gpu_macro_ap(meta["y"].to_numpy(), lg, meta["origin"].to_numpy()))), "gpu_hours": round(h, 4),
                     **mon.summary(), "device": torch_info()["device"], "concurrent": False}
                (out_dir / "runs").mkdir(parents=True, exist_ok=True)
                (out_dir / "runs" / f"tabicl_{fs}_{oid}_s{seed}.json").write_text(json.dumps(r, indent=1, default=float))
                results.append(r)
                log(f"tabicl {oid} {fs} seed {seed}: scored {meta.height} rows in {t_score:.0f} s ({r['rows_per_s']} rows/s); arm total {used[0]:.2f} GPU-h")
                del d, clf
                torch.cuda.empty_cache()
    (out_dir / "tabicl_cap.json").write_text(json.dumps({"cap_gpu_h": cap_h, "used_gpu_h": round(used[0], 3), "dropped": dropped}, indent=1))
    return results


def store_sample(store, cfg, tier, oid, day):
    from csr.modules.adoption.pipeline import sample_path

    return sample_path(store, tier, cfg, oid, day)


# ------------------------------------------------------------------------------------------------ XGBoost variants (Q5 only)
VARIANT_GRIDS = {"cohort": [{}], "rankmap": [{"method": m, "pairs": k} for m in ("topk", "mean") for k in (1, 2, 4, 8)], "focal": [{"g": g} for g in (0.5, 1.0, 2.0, 3.0)],
                 "kmeans": [{"k": k} for k in (16, 64)]}
VARIANT_CAP_H = 0.25


def focal_obj(g: float):
    """Focal-weighted logistic surrogate (not the exact focal-loss derivatives): grad = (1-p_t)^g (p-y), hess = max((1-p_t)^g p (1-p), 1e-6)."""

    def f(preds, dtrain):
        y = dtrain.get_label()
        p = 1.0 / (1.0 + np.exp(-np.clip(preds, -30, 30)))
        w = (1.0 - np.where(y == 1, p, 1 - p)) ** g
        return w * (p - y), np.maximum(w * p * (1 - p), 1e-6)

    return f


class KMeansFeat:
    """k-means on the GPU (seeded torch.Generator, 20 iterations) over standardised features (train median centring, clipping at the train 0.1% / 99.9% quantiles,
    NaN to 0); ``transform`` appends the cluster id and the distance to the nearest centroid. Fitted on the given train rows only."""

    def __init__(self, x: np.ndarray, k: int, seed: int = 17, iters: int = 20):
        require_cuda()
        s = x[:: max(1, len(x) // 300_000)]
        self.lo, self.hi = (np.nan_to_num(np.nanquantile(s, q, axis=0)).astype(np.float32) for q in (0.001, 0.999))
        c = np.clip(s, self.lo, self.hi)
        self.med = np.nan_to_num(np.nanmedian(c, axis=0)).astype(np.float32)
        self.sd = np.nan_to_num(np.nanstd(c, axis=0), nan=1.0).astype(np.float32) + 1e-6
        z = self._z(x)
        g = torch.Generator(device="cuda")
        g.manual_seed(seed)
        c0 = z[torch.randperm(len(z), generator=g, device="cuda")[:k]].clone()
        for _ in range(iters):
            lab = torch.cdist(z, c0).argmin(1)
            oh = torch.zeros(len(z), k, device=z.device, dtype=z.dtype).scatter_(1, lab[:, None], 1.0)  # one-hot matmul: deterministic, unlike atomic index_add_
            sums, cnt = oh.T @ z, oh.sum(0)
            del oh
            c0 = torch.where(cnt[:, None] > 0, sums / cnt.clamp_min(1)[:, None], c0)
        self.centroids = c0
        del z

    def _z(self, x: np.ndarray) -> torch.Tensor:
        z = (np.clip(x, self.lo, self.hi) - self.med) / self.sd
        return torch.from_numpy(np.nan_to_num(z, nan=0.0).astype(np.float32)).cuda()

    def transform(self, x: np.ndarray, chunk: int = 200_000) -> np.ndarray:
        out = []
        for lo in range(0, len(x), chunk):
            dist = torch.cdist(self._z(x[lo : lo + chunk]), self.centroids)
            dm, lab = dist.min(1)
            out.append(torch.stack([lab.float(), dm], 1).cpu().numpy())
        return np.hstack([x, np.concatenate(out)])


def _variant_fit(d: ArmData, base: dict, variant: str, opt: dict, seed: int, final: bool) -> dict:
    """Fit one variant: ``final`` False = inner-train model with early stopping on inner-val (selection), True = refit on the train table. Returns models and the
    inner-val scores. For ``cohort`` there are two models (naive, aware), each with its own rounds chosen on the inner-val rows of its cohort."""
    it, iv = d.it, d.iv
    if variant == "cohort":
        iv_logit = np.zeros(len(iv))
        sel = {}
        for name, m in (("naive", d.cohort == "naive"), ("aware", d.cohort != "naive")):
            i_t, i_v = it[m[it]], iv[m[iv]]
            r = xgb_fit_es(d.x[i_t], d.y[i_t], d.x[i_v], d.y[i_v], d.org[i_v], base, seed)
            iv_logit[m[iv]] = r["iv_logit"]
            sel[name] = r
        ap = gpu_macro_ap(d.y[iv], iv_logit, d.org[iv])
        return {"ap": ap, "iv_logit": iv_logit, "rounds": {k: v["best_round"] for k, v in sel.items()}}
    if variant == "rankmap":
        ex = {"lambdarank_pair_method": opt["method"], "lambdarank_num_pair_per_sample": int(opt["pairs"])}
        r = xgb_fit_es(d.x[it], d.y[it], d.x[iv], d.y[iv], d.org[iv], base, seed, ex, "rank:map", None, group_sizes(d.org[it]))
        return {"ap": r["best_ap"], "iv_logit": r["iv_logit"], "rounds": r["best_round"], "extra": ex}
    if variant == "focal":
        r = xgb_fit_es(d.x[it], d.y[it], d.x[iv], d.y[iv], d.org[iv], base, seed, None, "binary:logistic", focal_obj(float(opt["g"])))
        return {"ap": r["best_ap"], "iv_logit": r["iv_logit"], "rounds": r["best_round"]}
    if variant == "kmeans":
        km = KMeansFeat(d.x[it], int(opt["k"]), seed)
        r = xgb_fit_es(km.transform(d.x[it]), d.y[it], km.transform(d.x[iv]), d.y[iv], d.org[iv], base, seed)
        return {"ap": r["best_ap"], "iv_logit": r["iv_logit"], "rounds": r["best_round"]}
    raise ValueError(variant)


def run_variant(store: Store, cfg: A1Config, variant: str, xgb_params_json: Path, out_dir: Path, outcomes=OUTCOMES, seeds=SEEDS, tier_train: str = "S2", tier_eval: str = "S3",
                cap_h: float = VARIANT_CAP_H, log=say) -> list[dict]:
    """Q5 only. Own parameters (grid of ``VARIANT_GRIDS``) chosen on inner-val within ``cap_h`` GPU-hours per outcome; base parameters = the tuned XGBoost Q5 of the outcome."""
    require_cuda()
    base_all = json.loads(xgb_params_json.read_text())["studies"]
    results = []
    for oid in outcomes:
        if all((out_dir / "runs" / f"xgbvar_{variant}_q5_{oid}_s{sd}.json").exists() for sd in seeds):
            log(f"xgbvar {variant} {oid}: already done, skipped")
            continue
        base = base_all[f"{oid}/q5"]["best_params"]
        d17 = ArmData(store, cfg, oid, "q5", tier_train, tier_eval, NEG_W, 17)
        t0, tried, spent = time.perf_counter(), [], 0.0
        with Mon() as mon:
            for opt in VARIANT_GRIDS[variant]:
                if tried and spent >= cap_h:
                    break
                t1 = time.perf_counter()
                r = _variant_fit(d17, base, variant, opt, 17, False)
                spent += (time.perf_counter() - t1) / 3600
                tried.append({"opt": opt, "ap": M(float(r["ap"])), "rounds": r["rounds"]})
                log(f"xgbvar {variant} {oid} {opt}: {'ap hidden (smoke)' if SMOKE else f'AP {r['ap']:.5f}'}")
            best_i = int(np.argmax([t["ap"] for t in tried])) if not SMOKE else 0
            opt = VARIANT_GRIDS[variant][best_i]
            models, fits = {}, {}
            for seed in seeds:
                d = d17 if seed == 17 else ArmData(store, cfg, oid, "q5", tier_train, tier_eval, NEG_W, seed)
                sel = _variant_fit(d, base, variant, opt, seed, False)
                models[seed] = _variant_refit(d, base, variant, opt, sel, seed)
                fits[seed] = {"rounds": sel["rounds"]}
                if d is not d17:
                    del d
            ts = time.perf_counter()
            metas, lgs = [], {s: [] for s in seeds}
            for meta, x in d17.eval_chunks():
                for seed in seeds:
                    lgs[seed].append(_variant_predict(models[seed], variant, x, meta["cohort"].to_numpy()))
                metas.append(meta)
                del x
            t_score = time.perf_counter() - ts
        meta = pl.concat(metas)
        for seed in seeds:
            lg = np.concatenate(lgs[seed])
            assert np.isfinite(lg).all()
            write_preds(out_dir / "preds" / f"xgbvar_{variant}_q5_{oid}_s{seed}.parquet", meta, lg)
            r = {"arm": f"xgbvar_{variant}", "outcome": oid, "fs": "q5", "seed": seed, "chosen": opt, "tried": tried, **fits[seed], "n_eval_rows": meta.height, "score_s": round(t_score, 1),
                 "ap_val": M(float(gpu_macro_ap(meta["y"].to_numpy(), lg, meta["origin"].to_numpy()))), "gpu_hours": round((time.perf_counter() - t0) / 3600 / len(seeds), 4),
                 "selection_gpu_h": round(spent, 4), **mon.summary(), "device": torch_info()["device"], "concurrent": False}
            (out_dir / "runs").mkdir(parents=True, exist_ok=True)
            (out_dir / "runs" / f"xgbvar_{variant}_q5_{oid}_s{seed}.json").write_text(json.dumps(r, indent=1, default=float))
            results.append(r)
        log(f"xgbvar {variant} {oid}: done")
        del d17, models
        torch.cuda.empty_cache()
    return results


def _variant_refit(d: ArmData, base: dict, variant: str, opt: dict, sel: dict, seed: int):
    k = d.keep
    if variant == "cohort":
        out = {}
        for name, m in (("naive", d.cohort == "naive"), ("aware", d.cohort != "naive")):
            rows = k[m[k]]
            out[name] = xgb_refit(d.x[rows], d.y[rows], sel["rounds"][name], base, seed)
        return out
    if variant == "rankmap":
        return xgb_refit(d.x[k], d.y[k], sel["rounds"], base, seed, sel["extra"], "rank:map", None, group_sizes(d.org[k]))
    if variant == "focal":
        return xgb_refit(d.x[k], d.y[k], sel["rounds"], base, seed, None, "binary:logistic", focal_obj(float(opt["g"])))
    km = KMeansFeat(d.x[k], int(opt["k"]), seed)
    return {"km": km, "bst": xgb_refit(km.transform(d.x[k]), d.y[k], sel["rounds"], base, seed)}


def _variant_predict(model, variant: str, x: np.ndarray, cohort: np.ndarray) -> np.ndarray:
    if variant == "cohort":
        out = np.zeros(len(x))
        for name, m in (("naive", cohort == "naive"), ("aware", cohort != "naive")):
            if m.any():
                out[m] = xgb_margin(model[name], x[m])
        return out
    if variant == "kmeans":
        return xgb_margin(model["bst"], model["km"].transform(x))
    return xgb_margin(model, x)


def asdict_safe(o):
    return asdict(o) if hasattr(o, "__dataclass_fields__") else o
