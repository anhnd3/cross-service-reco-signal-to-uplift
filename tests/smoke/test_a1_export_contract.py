"""The article-1 export must pass article 2's contract check, including gap-origin rows."""
from datetime import timedelta

import numpy as np
import polars as pl
import pytest

from csr.core.time.split import TemporalSplit
from csr.modules.adoption.experiments.e1_1_ladder import E11Config, build_table, run
from csr.modules.adoption.export import value_ref
from csr.modules.adoption.labels import LabelDef
from csr.modules.adoption.synthetic import day, generate
from csr.modules.decision.sources.a1_scores import check_inputs, correct_negative_sampling

LDEF = LabelDef(strict={"retail": ("order",), "marketplace": ("order",), "offers": ("transition",)},
                targets=("marketplace", "offers"))
SPLIT = TemporalSplit([day(d) for d in range(90, 141, 7)], [day(d) for d in (154, 161, 168)],
                      [day(d) for d in (182, 189, 196)], timedelta(days=14), gap=(day(175),))


@pytest.fixture(scope="module")
def exported():
    events = generate(n_users=1200, seed=5)
    cfg = E11Config(n_boot=20, neg_w=0.5)
    res = run(build_table(events, SPLIT, LDEF, cfg), LDEF, cfg)
    return events, res["_export"]


def test_contract_passes(exported):
    _, df = exported
    assert check_inputs(df) == []
    assert set(df["split"].unique()) == {"val", "gap", "test"}
    assert df.filter(pl.col("split") == "gap")["origin"].unique().to_list() == [day(175)]
    assert set(df["model"].unique()) == {"lightgbm", "lightgbm_act_tgt", "lightgbm_act"}
    assert (df["neg_w"] == 0.5).all()
    assert df["logit"].min() < 0  # raw scores, not probabilities


def test_confirmed_never_exceeds_strict(exported):
    _, df = exported
    assert df.filter((pl.col("label_confirmed") == 1) & (pl.col("label_strict") == 0)).height == 0


def test_negative_sampling_correction_lowers_probability(exported):
    _, df = exported
    z = df["logit"].to_numpy()
    zc = correct_negative_sampling(z, df["neg_w"].to_numpy())
    assert np.allclose(zc, z + np.log(0.5))


def test_value_ref_only_uses_pre_val_adopters(exported):
    events, _ = exported
    v = value_ref(events, LDEF, SPLIT, E11Config().win)
    assert v.columns == ["target", "median_spend_30d", "n_adopters"]
    assert (v["n_adopters"] > 0).all() and (v["median_spend_30d"] > 0).all()
    # adding events after the first val origin must not change it
    late = events.filter(pl.col("ts") >= day(154)).with_columns(pl.col("value") * 100)
    poisoned = pl.concat([events.filter(pl.col("ts") < day(154)), late])
    assert v.equals(value_ref(poisoned, LDEF, SPLIT, E11Config().win))


def test_gap_origin_must_sit_between_val_and_test():
    with pytest.raises(ValueError, match="gap origin"):
        TemporalSplit([day(90)], [day(154)], [day(182)], timedelta(days=14), gap=(day(150),))
