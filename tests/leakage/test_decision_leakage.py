"""Article 2 leakage: test labels never reach a calibrator, and rolling recalibration only
uses origins whose label window has closed."""
from datetime import timedelta

import numpy as np
import polars as pl

from csr.core.calibration import Platt
from csr.core.calibration.rolling import rolling_predict
from csr.modules.decision.experiments.common import DecisionFrame
from csr.modules.decision.experiments.e2_2_curves import E22Config, build_rules
from csr.modules.decision.synthetic import SynthConfig, day, generate


def _flip_test_labels(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(pl.when(pl.col("split") == "test").then(1 - pl.col("label_strict"))
                           .otherwise(pl.col("label_strict")).alias("label_strict"))


def test_rules_do_not_depend_on_test_labels():
    df = generate(SynthConfig(n_users=1500, seed=11))
    cfg = E22Config(n_r=4, n_boot=10)
    a = build_rules(DecisionFrame.from_export(df), cfg)
    b = build_rules(DecisionFrame.from_export(_flip_test_labels(df)), cfg)
    for arm in ("D0*", "D1", "D1t", "D2", "D3", "D5"):
        assert (a["shows"][arm] == b["shows"][arm]).all(), arm
    # D2r at the first test origin only uses val/gap labels; later origins may use earlier test labels
    first = DecisionFrame.from_export(df).origin[DecisionFrame.from_export(df).mask("test")] == np.datetime64(day(182))
    assert np.allclose(a["p_roll"][first], b["p_roll"][first])


def test_rolling_respects_label_delay():
    rng = np.random.default_rng(0)
    origins = np.array([day(d) for d in (154, 161, 168, 175, 182, 189, 196)], dtype="datetime64[us]")
    origin = np.repeat(origins, 500)
    z = rng.normal(-2, 1, len(origin))
    y = rng.binomial(1, 0.1, len(origin)).astype(float)
    decision = [day(d) for d in (182, 189, 196)]
    p, used = rolling_predict(Platt, z, y, origin, decision, timedelta(days=14))
    for t_k, fit_on in used.items():
        assert all(o + timedelta(days=14) <= t_k for o in fit_on)
    y2 = y.copy()
    y2[origin == np.datetime64(day(182))] = 1 - y2[origin == np.datetime64(day(182))]
    p2, _ = rolling_predict(Platt, z, y2, origin, decision, timedelta(days=14))
    m = (origin == np.datetime64(day(182))) | (origin == np.datetime64(day(189)))
    assert np.allclose(p[m], p2[m])            # labels of 182 close at 196, not before
