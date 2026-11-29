"""Optuna TPE tuning of LightGBM for Track Q (plan section 7, amendment 18.1).

* The learning rate is fixed inside a study (0.05) so that the number of rounds is comparable across arms;
  rounds are selected by early stopping with ``min_rounds`` (``lgbm.MIN_ROUNDS``).
* The objective is the macro AP over the inner-val origins on **100% of users**; the training rows may be a 20%-user,
  negative-subsampled sample (the caller decides what ``x_tr`` is).
* The first trial is the pilot parameter set, so a tuned arm can never be worse than the pilot on the objective.
* Every study is deterministic given ``seed`` (TPE sampler seed, LightGBM ``deterministic``, fixed seed).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import optuna

from csr.core.models import lgbm

FIXED = {"learning_rate": 0.05}


def suggest(trial: optuna.Trial) -> dict:
    return {
        "num_leaves": trial.suggest_int("num_leaves", 8, 255, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 500, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.3, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 100.0, log=True),
        "lambda_l1": trial.suggest_float("lambda_l1", 1e-3, 10.0, log=True),
    }


@dataclass
class TuneResult:
    params: dict
    best_round: int
    best_ap: float
    pilot_ap: float
    n_trials: int
    wall_s: float
    trials: list[dict] = field(default_factory=list)


def tune(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, y_va: np.ndarray, origin_va: np.ndarray,
         n_trials: int = 50, seed: int = 17, max_rounds: int = 1000) -> TuneResult:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.perf_counter()
    rounds: dict[int, int] = {}

    def objective(trial: optuna.Trial) -> float:
        params = {**FIXED, **suggest(trial)}
        fit = lgbm.fit_early_stop(x_tr, y_tr, x_va, y_va, seed, params, origin_va, max_rounds=max_rounds)
        rounds[trial.number] = fit.best_round
        return fit.best_ap

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed, multivariate=True))
    pilot = {k: lgbm.PILOT_PARAMS[k] for k in ("num_leaves", "min_child_samples", "feature_fraction", "bagging_fraction", "lambda_l2")}
    study.enqueue_trial({**pilot, "lambda_l1": 1e-3})  # lambda_l1 ~ 0: the pilot set
    study.optimize(objective, n_trials=n_trials)
    best = study.best_trial
    trials = [{"n": t.number, "ap": t.value, "round": rounds.get(t.number), **t.params} for t in study.trials]
    return TuneResult({**FIXED, **best.params}, rounds[best.number], float(best.value), float(study.trials[0].value),
                      len(study.trials), round(time.perf_counter() - t0, 1), trials)
