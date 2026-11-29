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


def negative_mask(y: np.ndarray, w: float, seed: int) -> np.ndarray:
    """Keep every positive and each negative with probability ``w``."""
    if w >= 1.0:
        return np.ones(len(y), dtype=bool)
    rng = np.random.default_rng(seed)
    return (y == 1) | (rng.random(len(y)) < w)


def fit_early_stop(x_tr, y_tr, x_va, y_va, seed: int = 17, params: dict | None = None,
                   max_rounds: int = 1000, patience: int = 50) -> FitResult:
    p = {**PILOT_PARAMS, **(params or {}), "seed": seed, "metric": "average_precision"}
    dtr = lgb.Dataset(x_tr, y_tr, free_raw_data=True)
    dva = lgb.Dataset(x_va, y_va, reference=dtr)
    b = lgb.train(p, dtr, num_boost_round=max_rounds, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(patience, verbose=False)])
    return FitResult(b, max(int(b.best_iteration), 1), p)


def refit(x, y, rounds: int, seed: int = 17, params: dict | None = None) -> lgb.Booster:
    p = {**PILOT_PARAMS, **(params or {}), "seed": seed, "metric": "average_precision"}
    return lgb.train(p, lgb.Dataset(x, y, free_raw_data=True), num_boost_round=rounds)


def predict_logit(booster: lgb.Booster, x) -> np.ndarray:
    """Raw score (log-odds). Article 2 calibrates on this scale, never on probabilities."""
    return booster.predict(x, raw_score=True).astype(np.float64)
