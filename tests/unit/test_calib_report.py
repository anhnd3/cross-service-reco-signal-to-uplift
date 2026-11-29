import numpy as np

from csr.core.eval.calib_report import calib_metrics, ece, intercept_at_slope_one, slope_intercept


def test_perfectly_calibrated_scores_have_slope_one_and_zero_intercept():
    rng = np.random.default_rng(0)
    z = rng.normal(-3, 1.2, 400_000)
    y = (rng.random(len(z)) < 1 / (1 + np.exp(-z))).astype(float)
    s, a = slope_intercept(y, z)
    assert abs(s - 1) < 0.05 and abs(a) < 0.05 and abs(intercept_at_slope_one(y, z)) < 0.05


def test_prior_correction_removes_the_shift_from_negative_subsampling():
    rng = np.random.default_rng(1)
    z = rng.normal(-3, 1.0, 600_000)
    y = (rng.random(len(z)) < 1 / (1 + np.exp(-z))).astype(float)
    w = 0.1
    keep = (y == 1) | (rng.random(len(y)) < w)
    # a model fitted on the subsample sees odds multiplied by 1 / w: its logit is z - ln(w)
    m = calib_metrics(y, z - np.log(w), w)  # evaluated on the FULL population
    assert abs(m["corrected"]["citl"]) < 0.05 < abs(m["raw"]["citl"])
    assert m["corrected"]["logloss"] < m["raw"]["logloss"] and keep.sum() < len(y)


def test_ece_is_zero_for_constant_correct_rate():
    y = np.r_[np.ones(100), np.zeros(900)]
    assert ece(y, np.full(1000, 0.1)) < 1e-12
