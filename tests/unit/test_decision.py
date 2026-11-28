import numpy as np
import pytest

from csr.core.causal.design import stratified_split
from csr.core.decision import k_from_vc, net_value, p_star, r_from_vc, threshold_sweep, utility
from csr.core.decision.incremental import (
    attributed_utility,
    incremental_utility,
    ipw_gain,
    organic_rate,
)
from csr.core.decision.rules import capacity, topk_per_user, topq_per_target, tune_threshold
from csr.core.decision.utility import NUAreaBoot, normalized_utility, nu_curve


def test_bayes_threshold_and_conventions():
    assert p_star(0.1) == pytest.approx(0.1 / 1.1)
    v, c = 11.0, 1.0                                     # per show: value 11, cost 1
    assert k_from_vc(v, c) == pytest.approx(p_star(r_from_vc(v, c)))   # b = 10, r = 0.1


def test_utility_closed_form():
    show = np.array([1, 1, 0, 1], bool)
    y = np.array([1, 0, 1, 0])
    assert utility(show, y, 0.2) == pytest.approx(1 - 0.2 - 0.2)
    assert normalized_utility(show, y, 0.2) == pytest.approx(0.6 / 2)
    assert utility(show, y, 0.2) == pytest.approx((1.2) * net_value(show, y, p_star(0.2)))


def test_threshold_sweep_matches_brute_force():
    rng = np.random.default_rng(0)
    s = np.round(rng.random(500), 2)                    # ties on purpose
    g = (rng.random(500) < s * 0.4).astype(float)
    sw = threshold_sweep(s, g, 0.15)
    for cut, val, n in zip(sw.cut, sw.value, sw.n_show):
        assert net_value(s > cut, g, 0.15) == pytest.approx(val)
        assert (s > cut).sum() == n
    assert sw.value[0] == 0.0 and sw.n_show[-1] == 500


def test_tune_threshold_returns_inf_when_nothing_pays():
    s = np.linspace(0, 1, 100)
    y = np.zeros(100)
    assert tune_threshold(s, y, 0.1) == np.inf


def test_topk_and_topq():
    score = np.array([0.9, 0.1, 0.5, 0.8, 0.7, 0.2])
    user = np.array([0, 0, 0, 1, 1, 1])
    assert topk_per_user(score, user, 1).tolist() == [True, False, False, True, False, False]
    tgt = np.zeros(6, int)
    assert topq_per_target(score, tgt, 0.34).sum() == 3   # ceil(0.34 * 6)


def test_capacity_keeps_best_above_threshold():
    p = np.array([0.5, 0.05, 0.3, 0.2, 0.01])
    show = capacity(p, 0.1, budget=2)
    assert show.tolist() == [True, False, True, False, False]
    assert capacity(p, 0.1, budget=10).tolist() == (p > p_star(0.1)).tolist()


def test_bayes_rule_is_optimal_with_true_probabilities():
    rng = np.random.default_rng(1)
    p = rng.beta(1, 15, 200000)
    y = rng.binomial(1, p)
    for r in (0.05, 0.2):
        bayes = utility(p > p_star(r), y, r)
        for cut in (p_star(r) * 0.5, p_star(r) * 1.5):
            assert bayes > utility(p > cut, y, r)


def test_nu_area_boot_matches_direct_computation():
    rng = np.random.default_rng(2)
    n_users, n_orig = 300, 3
    user = np.tile(np.arange(n_users), n_orig * 2)
    origin = np.repeat(np.arange(n_orig), n_users * 2)
    y = rng.binomial(1, 0.1, len(user)).astype(float)
    p = np.clip(y * 0.3 + rng.random(len(user)) * 0.3, 0, 1)
    grid = np.array([0.05, 0.1, 0.3])
    boot = NUAreaBoot(y, grid, user, origin)
    shows = np.stack([p > p_star(r) for r in grid])
    direct = nu_curve(lambda r: p > p_star(r), y, grid, groups=origin)
    assert boot.curve(boot.contrib(shows)) == pytest.approx(direct)
    assert boot.area(boot.contrib(shows))[0] == pytest.approx(direct.mean())


def test_ipw_gain_unbiased_and_attributed_counts_sure_things():
    rng = np.random.default_rng(3)
    n, e = 400000, 0.85
    mu0 = rng.choice([0.0, 0.3], n)                      # half the users adopt anyway
    tau = np.where(mu0 > 0, 0.0, 0.1)                    # only the others are persuadable
    t = rng.binomial(1, e, n)
    y = rng.binomial(1, mu0 + t * tau)
    assert ipw_gain(t, y, e).mean() == pytest.approx(tau.mean(), abs=0.004)
    show = mu0 > 0                                       # what a P(adopt) rule picks
    k = 0.05
    assert attributed_utility(show, t, y, e, k) == pytest.approx(0.5 * (0.3 - k), abs=0.004)
    assert incremental_utility(show, t, y, e, k) == pytest.approx(0.5 * (0.0 - k), abs=0.004)
    assert organic_rate(show, t, y) == pytest.approx(0.3, abs=0.01)


def test_stratified_split_is_deterministic_and_balanced():
    rng = np.random.default_rng(4)
    strata = rng.integers(0, 4, 50000)
    a, b = stratified_split(strata, seed=17), stratified_split(strata, seed=17)
    assert (a == b).all()
    for s in range(4):
        m = strata == s
        assert np.mean(a[m] == "train") == pytest.approx(0.6, abs=0.002)
        assert np.mean(a[m] == "test") == pytest.approx(0.2, abs=0.002)
