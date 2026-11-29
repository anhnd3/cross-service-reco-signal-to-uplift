"""LightGBM training for Track Q (CPU), plus negative subsampling with the odds correction.

Protocol (plan section 7): early stop on the AP of the inner-val origin(s), then refit on the whole
train with the selected number of rounds. No class weights; negatives may be subsampled in train
only, keeping each negative with probability ``w`` (``neg_w`` is exported so that article 2 can
correct the logit by ``+ ln w``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np

MIN_ROUNDS = 50  # amendment 18.1: rounds are never selected below this, so the learning rate stays comparable across arms

PILOT_PARAMS: dict = {
    "objective": "binary", "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 50,
    "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
    "deterministic": True, "force_row_wise": True, "verbose": -1, "num_threads": 20,
    "device_type": "cpu",  # Track Q stays on CPU for consistency across arms; GPU is Track M
}


@dataclass
class FitResult:
    booster: lgb.Booster
    best_round: int
    params: dict = field(default_factory=dict)
    best_ap: float = float("nan")
    curve: list = field(default_factory=list)


def negative_mask(y: np.ndarray, w: float, seed: int) -> np.ndarray:
    """Keep every positive and each negative with probability ``w``."""
    if w >= 1.0:
        return np.ones(len(y), dtype=bool)
    rng = np.random.default_rng(seed)
    return (y == 1) | (rng.random(len(y)) < w)


def fast_ap(y: np.ndarray, s: np.ndarray) -> float:
    """Average precision (sklearn definition, tied scores form one threshold) in one sort."""
    n = len(y)
    pos = float(y.sum())
    if n == 0 or pos == 0:
        return float("nan")
    o = np.argsort(-s, kind="stable")
    ss, yy = s[o], y[o].astype(np.float64)
    tp = np.cumsum(yy)
    last = np.r_[np.flatnonzero(np.diff(ss) != 0), n - 1]  # last index of each group of tied scores
    tpg = tp[last]
    prec = tpg / (last + 1)
    rec = tpg / pos
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def macro_ap(y: np.ndarray, s: np.ndarray, origin: np.ndarray) -> float:
    """AP per origin, averaged with weights = positives (the primary metric of plan section 6)."""
    vals, wts = [], []
    for o in np.unique(origin):
        m = origin == o
        if y[m].sum() > 0:
            vals.append(fast_ap(y[m], s[m]))
            wts.append(float(y[m].sum()))
    return float(np.average(vals, weights=wts)) if vals else float("nan")


def fit_early_stop(x_tr, y_tr, x_va, y_va, seed: int = 17, params: dict | None = None, origin_va: np.ndarray | None = None,
                   max_rounds: int = 1000, patience: int = 50, min_rounds: int = MIN_ROUNDS, eval_every: int = 10) -> FitResult:
    """Train with a fixed learning rate; every ``eval_every`` rounds score the inner-val rows (macro AP over origins).

    The selected round is the best checkpoint at or after ``min_rounds``; training stops ``patience`` rounds after it.
    Scores are accumulated segment by segment, so the whole inner-val set (100% of users) is scored without re-predicting.
    """
    p = {**PILOT_PARAMS, **(params or {}), "seed": seed, "feature_pre_filter": False}
    origin = np.zeros(len(y_va), dtype=np.int64) if origin_va is None else np.asarray(origin_va)
    dtr = lgb.Dataset(x_tr, y_tr, free_raw_data=False, params={"feature_pre_filter": False})
    st = {"score": np.zeros(len(y_va)), "last": 0, "best_it": 0, "best_ap": -1.0, "curve": []}

    def cb(env: lgb.callback.CallbackEnv) -> None:
        it = env.iteration + 1
        if it % eval_every and it != max_rounds:
            return
        st["score"] += env.model.predict(x_va, raw_score=True, start_iteration=st["last"], num_iteration=it - st["last"],
                                          num_threads=p["num_threads"])
        st["last"] = it
        ap = macro_ap(y_va, st["score"], origin)
        st["curve"].append((it, ap))
        if it >= min_rounds and ap > st["best_ap"]:
            st["best_it"], st["best_ap"] = it, ap
        ref = st["best_it"] or min_rounds
        if it >= min_rounds and it - ref >= patience:
            raise lgb.callback.EarlyStopException(st["best_it"] - 1 if st["best_it"] else it - 1, [("val", "ap", ap, True)])

    b = lgb.train(p, dtr, num_boost_round=max_rounds, callbacks=[cb])
    best = st["best_it"] or max(min_rounds, 1)
    return FitResult(b, best, p, best_ap=st["best_ap"], curve=st["curve"])


def refit(x, y, rounds: int, seed: int = 17, params: dict | None = None) -> lgb.Booster:
    p = {**PILOT_PARAMS, **(params or {}), "seed": seed}
    return lgb.train(p, lgb.Dataset(x, y, free_raw_data=True), num_boost_round=rounds)


def predict_logit(booster: lgb.Booster, x) -> np.ndarray:
    """Raw score (log-odds). Article 2 calibrates on this scale, never on probabilities."""
    return booster.predict(x, raw_score=True).astype(np.float64)
