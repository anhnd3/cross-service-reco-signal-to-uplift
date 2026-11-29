import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from csr.core.models import lgbm
from csr.core.models.tuning import tune


def _data(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 6)).astype(np.float32)
    y = (rng.random(n) < 1 / (1 + np.exp(-(x[:, 0] * 1.5 - 3)))).astype(np.int8)
    return x, y


def test_fast_ap_matches_sklearn_including_ties():
    rng = np.random.default_rng(1)
    y = rng.binomial(1, 0.05, 3000)
    s = np.round(rng.random(3000) + y * 0.4, 1)  # many tied scores
    assert lgbm.fast_ap(y, s) == pytest.approx(average_precision_score(y, s))


def test_macro_ap_weights_origins_by_positives():
    y = np.array([1, 0, 0, 1, 1, 0])
    s = np.array([0.9, 0.1, 0.2, 0.5, 0.4, 0.6])
    o = np.array([1, 1, 1, 2, 2, 2])
    a, b = average_precision_score(y[:3], s[:3]), average_precision_score(y[3:], s[3:])
    assert lgbm.macro_ap(y, s, o) == pytest.approx((1 * a + 2 * b) / 3)


def test_early_stop_respects_min_rounds_and_incremental_scores_equal_full_predict():
    x, y = _data()
    xv, yv = _data(3000, 1)
    fit = lgbm.fit_early_stop(
        x,
        y,
        xv,
        yv,
        17,
        {"num_threads": 2, "min_child_samples": 5},
        None,
        max_rounds=120,
        patience=30,
        min_rounds=50,
        eval_every=10,
    )
    assert fit.best_round >= 50 and fit.best_round % 10 == 0
    assert (
        fit.booster.num_trees() == fit.best_round
    )  # the booster is cut back to the selected round
    full = lgbm.predict_logit(fit.booster, xv)
    assert lgbm.fast_ap(yv, full) == pytest.approx(
        fit.best_ap
    )  # segment-wise scores == one full predict


def test_early_stop_is_deterministic_and_refit_uses_selected_rounds():
    x, y = _data()
    xv, yv = _data(3000, 1)
    kw = {
        "seed": 17,
        "params": {"num_threads": 2, "min_child_samples": 5},
        "max_rounds": 100,
        "patience": 30,
    }
    a, b = lgbm.fit_early_stop(x, y, xv, yv, **kw), lgbm.fit_early_stop(x, y, xv, yv, **kw)
    assert (a.best_round, a.best_ap) == (b.best_round, b.best_ap)
    assert lgbm.refit(x, y, a.best_round, 17, {"num_threads": 2}).num_trees() == a.best_round


def test_tune_is_seeded_and_never_worse_than_pilot_trial(monkeypatch):
    monkeypatch.setitem(lgbm.PILOT_PARAMS, "num_threads", 2)
    x, y = _data()
    xv, yv = _data(3000, 1)
    r1 = tune(x, y, xv, yv, np.zeros(len(yv), int), n_trials=4, seed=3, max_rounds=60)
    r2 = tune(x, y, xv, yv, np.zeros(len(yv), int), n_trials=4, seed=3, max_rounds=60)
    assert (
        r1.params == r2.params and r1.best_ap >= r1.pilot_ap and r1.params["learning_rate"] == 0.05
    )
    assert r1.best_round >= lgbm.MIN_ROUNDS
