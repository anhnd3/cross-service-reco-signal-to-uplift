import numpy as np
import pytest

from csr.modules.decision.heads.rlcd import DecisionHead, HeadConfig, proper_reward


def test_reward_is_proper_in_expectation():
    grid = np.linspace(0.01, 0.99, 99)
    for q in (0.1, 0.4, 0.8):
        expected = q * proper_reward(grid, np.ones(99), 0.75, 1e-6) + (1 - q) * proper_reward(grid, np.zeros(99), 0.75, 1e-6)
        assert grid[np.argmax(expected)] == pytest.approx(q, abs=0.011)


def test_backprop_matches_finite_differences():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(64, 5))
    y = rng.binomial(1, 0.3, 64).astype(float)
    head = DecisionHead(HeadConfig(objective="ce", hidden=8))
    head._init(5, rng)
    z, hdn = head._forward(X)
    grads = head._backward(X, hdn, head.dloss_dz(z, y, 0.1, rng))

    def loss():
        zz, _ = head._forward(X)
        return float(np.mean(np.logaddexp(0.0, zz) - y * zz))

    for name, w in head.params.items():
        idx = tuple(rng.integers(0, s) for s in w.shape)
        old, h = w[idx], 1e-6
        w[idx] = old + h
        up = loss()
        w[idx] = old - h
        down = loss()
        w[idx] = old
        assert grads[name][idx] == pytest.approx((up - down) / (2 * h), rel=1e-4, abs=1e-8)


def test_pg_gradient_has_zero_mean_noise_term():
    rng = np.random.default_rng(1)
    head = DecisionHead(HeadConfig(objective="pg_loo"))
    z = np.full(20000, -1.0)
    y = rng.binomial(1, 1 / (1 + np.exp(1.0)), 20000).astype(float)
    g_pg = head.dloss_dz(z, y, 0.2, rng) * len(z)
    g_ce = 1 / (1 + np.exp(1.0)) - y
    # at the calibrated logit the expected policy-gradient push is ~0, so the total is CE-like
    assert abs(g_pg.mean() - g_ce.mean()) < 0.05
