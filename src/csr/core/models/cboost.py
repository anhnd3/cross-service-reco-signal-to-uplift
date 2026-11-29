"""CatBoost for Track Q (plan M2c / G2c), CPU, same protocol as LightGBM.

Learning rate fixed inside a study, up to ``max_rounds`` iterations trained once, checkpoints every ``eval_every`` iterations scored
on 100% of the inner-val rows (macro AP over origins) with ``staged_predict``; the selected round is the best checkpoint at or after
``min_rounds``. The booster is refit on all train rows for the selected number of iterations.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import optuna
from catboost import CatBoostClassifier

from csr.core.models.lgbm import MIN_ROUNDS, macro_ap

BASE = {"learning_rate": 0.08, "depth": 6, "l2_leaf_reg": 3.0, "random_strength": 1.0, "bagging_temperature": 1.0, "border_count": 128,
        "loss_function": "Logloss", "thread_count": 20, "allow_writing_files": False, "verbose": 0}


@dataclass
class CBFit:
    model: CatBoostClassifier
    best_round: int
    best_ap: float
    params: dict = field(default_factory=dict)
    curve: list = field(default_factory=list)


def _make(params: dict | None, seed: int, iterations: int) -> CatBoostClassifier:
    return CatBoostClassifier(**{**BASE, **(params or {})}, iterations=iterations, random_seed=seed)


def fit_select(x_tr, y_tr, x_va, y_va, origin_va, seed: int = 17, params: dict | None = None, max_rounds: int = 500,
               min_rounds: int = MIN_ROUNDS, eval_every: int = 25) -> CBFit:
    m = _make(params, seed, max_rounds)
    m.fit(x_tr, y_tr)
    best, best_ap, curve = 0, -1.0, []
    for i, raw in enumerate(m.staged_predict(x_va, prediction_type="RawFormulaVal", eval_period=eval_every), start=1):
        it = min(i * eval_every, max_rounds)
        ap = macro_ap(y_va, np.asarray(raw, dtype=np.float64), origin_va)
        curve.append((it, ap))
        if it >= min_rounds and ap > best_ap:
            best, best_ap = it, ap
    return CBFit(m, best or max_rounds, best_ap, {**BASE, **(params or {})}, curve)


def refit(x, y, rounds: int, seed: int = 17, params: dict | None = None) -> CatBoostClassifier:
    m = _make(params, seed, rounds)
    m.fit(x, y)
    return m


def predict_logit(m: CatBoostClassifier, x) -> np.ndarray:
    return np.asarray(m.predict(x, prediction_type="RawFormulaVal"), dtype=np.float64)


def suggest(trial: optuna.Trial) -> dict:
    return {"depth": trial.suggest_int("depth", 4, 8), "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.1, 5.0, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 3.0)}


def tune(x_tr, y_tr, x_va, y_va, origin_va, n_trials: int, seed: int = 17, max_rounds: int = 500) -> dict:
    import time

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.perf_counter()
    rounds: dict[int, int] = {}

    def objective(trial: optuna.Trial) -> float:
        f = fit_select(x_tr, y_tr, x_va, y_va, origin_va, seed, suggest(trial), max_rounds)
        rounds[trial.number] = f.best_round
        return f.best_ap

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.enqueue_trial({k: BASE[k] for k in ("depth", "l2_leaf_reg", "random_strength", "bagging_temperature")})
    study.optimize(objective, n_trials=n_trials)
    b = study.best_trial
    return {"params": {"learning_rate": BASE["learning_rate"], **b.params}, "best_round": rounds[b.number], "best_ap": float(b.value),
            "pilot_ap": float(study.trials[0].value), "n_trials": len(study.trials), "wall_s": round(time.perf_counter() - t0, 1),
            "trials": [{"n": t.number, "ap": t.value, "round": rounds.get(t.number), **t.params} for t in study.trials]}
