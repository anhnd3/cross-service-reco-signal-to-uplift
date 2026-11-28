import numpy as np
import pytest

from csr.core.eval.calibration import ece
from csr.core.eval.gates import GateThresholds, calibration_after_temp, delta_min, pg1, pg3, pg5

TH = GateThresholds()


def test_delta_min_takes_larger_of_relative_and_seed_sd():
    assert delta_min(0.10, [0.1, 0.1, 0.1], TH) == pytest.approx(0.002)
    assert delta_min(0.10, [0.09, 0.10, 0.11], TH) == pytest.approx(0.02)


def test_pg1_and_pg3():
    assert pg1(0.20, 0.185, 0.05, True, TH)[0]
    assert not pg1(0.20, 0.17, 0.05, True, TH)[0]
    assert not pg1(0.20, 0.19, None, False, TH)[0]
    assert pg3(0.01, 0.002, 0.01, 0.005)[0]
    assert not pg3(0.004, 0.001, 0.01, 0.005)[0]


def test_pg5_calibration_uses_shared_temperature():
    rng = np.random.default_rng(0)
    z = rng.normal(-3, 1.5, 50_000)
    y = rng.binomial(1, 1 / (1 + np.exp(-z)))
    z_over = 2.0 * z  # temperature 0.5 -> overconfident logits
    res = calibration_after_temp(z_over[:25_000], y[:25_000], z_over[25_000:], y[25_000:])
    assert res["temperature"] == pytest.approx(2.0, rel=0.1)
    assert res["ece"] < ece(y[25_000:], 1 / (1 + np.exp(-z_over[25_000:])))


def test_pg5_relative_calibration():
    anchor = {"ece": 0.010, "brier": 0.040}
    assert pg5({"ece": 0.0105, "brier": 0.041}, anchor, 10, 0.5, True, TH)[0]
    assert not pg5({"ece": 0.0120, "brier": 0.041}, anchor, 10, 0.5, True, TH)[0]
