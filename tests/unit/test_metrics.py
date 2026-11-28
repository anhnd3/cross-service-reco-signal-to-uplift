import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from csr.core.eval.metrics import lift_at_k, pr_auc, weighted_macro
from csr.core.eval.multitest import holm


def test_pr_auc_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.05, 2000)
    s = rng.random(2000) + y * 0.3
    assert pr_auc(y, s) == pytest.approx(average_precision_score(y, s))


def test_pr_auc_integer_weights_equal_duplication():
    y = np.array([0, 1, 0, 1, 0])
    s = np.array([0.1, 0.9, 0.4, 0.3, 0.2])
    w = np.array([2, 1, 0, 3, 1])
    dup = np.repeat(np.arange(5), w)
    assert pr_auc(y, s, w.astype(float)) == pytest.approx(pr_auc(y[dup], s[dup]))


def test_lift_perfect_and_random():
    y = np.array([1] * 10 + [0] * 90)
    assert lift_at_k(y, -np.arange(100.0), 0.10) == pytest.approx(10.0)
    assert lift_at_k(y, np.zeros(100), 1.0) == pytest.approx(1.0)


def test_weighted_macro_ignores_nan():
    assert weighted_macro([0.5, float("nan"), 0.1], [3, 5, 1]) == pytest.approx((1.5 + 0.1) / 4)


def test_holm_known_values():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
