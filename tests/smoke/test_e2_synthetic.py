"""Article 2 smoke: on synthetic scores with known truth the harness must find what was planted."""
import pytest

from csr.modules.decision.experiments import e2_0_pipeline
from csr.modules.decision.experiments.common import DecisionFrame
from csr.modules.decision.experiments.e2_2_curves import E22Config, run
from csr.modules.decision.synthetic import SynthConfig, generate


@pytest.fixture(scope="module")
def e22():
    return run(DecisionFrame.from_export(generate(SynthConfig(n_users=3000, seed=5))), E22Config(n_boot=100))


def test_e2_0_pipeline_checks_pass():
    assert e2_0_pipeline.run()["all_pass"]


def test_calibrated_rule_beats_fixed_topk(e22):
    assert e22["primary"]["ci_low"] > 0
    assert e22["nu_area"]["D2"] > e22["nu_area"]["D1"]          # raw scores are miscalibrated on purpose


def test_d2_close_to_ceilings(e22):
    a = e22["nu_area"]
    assert a["D2"] <= a["oracle"] + 0.01
    assert a["D2"] >= 0.85 * a["ceiling_iso"]


def test_k_zero_is_common(e22):
    assert e22["k_dist"]["D2"]["share_k0"] > 0.5
    assert e22["calibration_test"]["D2"]["ece_q15"] < e22["calibration_test"]["raw"]["ece_q15"]
