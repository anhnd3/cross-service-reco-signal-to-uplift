import numpy as np

from csr.core.calibration import sigmoid
from csr.core.decision.conformal import benjamini_hochberg, conformal_pvalues, conformal_select, fdp


def test_pvalue_formula():
    cal_s = np.array([0.1, 0.2, 0.3, 0.9])
    cal_y = np.array([0, 0, 1, 0])
    p = conformal_pvalues(cal_s, cal_y, np.array([0.25, 0.95]))
    assert p.tolist() == [(1 + 1) / 5, 1 / 5]          # negatives with score >= s_j


def test_bh_on_known_pvalues():
    p = np.array([0.001, 0.01, 0.02, 0.5, 0.9])
    assert benjamini_hochberg(p, 0.05).tolist() == [True, True, True, False, False]


def test_fdr_controlled_on_iid_data():
    rng = np.random.default_rng(0)
    alpha, f = 0.3, []
    for _ in range(300):
        x = rng.normal(size=3000)
        y = rng.binomial(1, sigmoid(-2.5 + 1.5 * x))
        s = x + rng.normal(0, 0.5, 3000)
        sel = conformal_select(s[:1500], y[:1500], s[1500:], alpha)
        f.append(fdp(sel, y[1500:]) if sel.any() else 0.0)
    f = np.asarray(f)
    assert f.mean() <= alpha + 3 * f.std() / np.sqrt(len(f))
