import numpy as np
import pytest
from sklearn.isotonic import IsotonicRegression

from csr.core.calibration import REGISTRY, Beta, Isotonic, PerGroup, Platt, Temperature, sigmoid
from csr.core.calibration.select import leave_one_origin_out, pick
from csr.core.eval.calibration import (
    brier,
    calibration_report,
    corp_decomposition,
    ece,
    log_loss,
    smooth_ece,
)


@pytest.fixture(scope="module")
def scores():
    rng = np.random.default_rng(0)
    z = rng.normal(-2.5, 1.5, 30000)
    y = rng.binomial(1, sigmoid(0.6 * z - 0.5)).astype(float)
    return z, y


def test_platt_matches_sklearn(scores):
    from sklearn.calibration import _sigmoid_calibration

    z, y = scores
    a, b = _sigmoid_calibration(z, y)
    got = Platt().fit(z, y).params()
    assert got["A"] == pytest.approx(-a, abs=1e-4) and got["B"] == pytest.approx(-b, abs=1e-4)


def test_isotonic_matches_sklearn(scores):
    z, y = scores
    ref = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(z, y).predict(z)
    assert np.allclose(Isotonic().fit(z, y).predict(z), ref)


def test_temperature_recovers_known_scale():
    rng = np.random.default_rng(1)
    true = rng.normal(-2.0, 1.2, 50000)
    y = rng.binomial(1, sigmoid(true)).astype(float)
    t = Temperature().fit(2.0 * true, y).T          # logits made twice as confident
    assert t == pytest.approx(2.0, rel=0.05)


def test_beta_reduces_to_identity_on_calibrated_scores():
    rng = np.random.default_rng(2)
    z = rng.normal(-2.0, 1.0, 40000)
    y = rng.binomial(1, sigmoid(z)).astype(float)
    p = Beta().fit(z, y).predict(z)
    assert np.mean(np.abs(p - sigmoid(z))) < 0.003          # tails are noisy, the bulk must match


def test_ece_small_when_calibrated_large_when_not():
    rng = np.random.default_rng(3)
    p = rng.beta(1, 20, 50000)
    y = rng.binomial(1, p).astype(float)
    assert ece(y, p) < 0.004
    assert ece(y, np.clip(p * 2, 0, 1)) > 0.03
    assert smooth_ece(y, p) < 0.006


def test_corp_terms_add_up(scores):
    z, y = scores
    p = sigmoid(0.6 * z - 0.2)
    for score in ("brier", "log"):
        d = corp_decomposition(y, p, score)
        assert d["score"] == pytest.approx(d["MCB"] - d["DSC"] + d["UNC"], abs=1e-9)
        assert d["MCB"] >= -1e-12 and d["DSC"] >= -1e-12
    assert corp_decomposition(y, p, "brier")["score"] == pytest.approx(brier(y, p))
    assert corp_decomposition(y, p, "log")["score"] == pytest.approx(log_loss(y, p))


def test_per_group_falls_back_to_pooled_for_rare_groups():
    rng = np.random.default_rng(4)
    z = rng.normal(-2, 1, 20000)
    g = np.where(rng.random(20000) < 0.02, "rare", "common")
    y = rng.binomial(1, sigmoid(z + np.where(g == "rare", 1.0, 0.0))).astype(float)
    cal = PerGroup(Platt, min_pos=200).fit(z, y, g)
    assert "common" in cal.by_group and "rare" not in cal.by_group
    assert np.allclose(cal.predict(z[g == "rare"], g[g == "rare"]), cal.pooled.predict(z[g == "rare"]))


def test_leave_one_origin_out_prefers_platt_on_shifted_logits():
    rng = np.random.default_rng(5)
    origin = np.repeat(np.arange(3), 20000)
    z = rng.normal(-2.5, 1.2, 60000)
    y = rng.binomial(1, sigmoid(0.7 * z - 1.0)).astype(float)
    scores = leave_one_origin_out({k: REGISTRY[k] for k in ("identity", "temperature", "platt")}, z, y, origin)
    assert pick(scores) == "platt"
    assert calibration_report(y, sigmoid(z))["ece_q15"] > 0.01
