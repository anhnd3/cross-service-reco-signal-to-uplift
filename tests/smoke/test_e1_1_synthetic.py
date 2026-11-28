"""On synthetic data, the planted signal must show up for marketplace and not for offers."""
from datetime import timedelta

from csr.core.time.split import TemporalSplit
from csr.modules.adoption.experiments.e1_1_ladder import E11Config, build_table, run
from csr.modules.adoption.labels import LabelDef
from csr.modules.adoption.synthetic import day, generate


def test_ladder_recovers_planted_signal():
    cfg = E11Config(n_boot=100)
    ldef = LabelDef(
        strict={"retail": ("order",), "marketplace": ("order",), "offers": ("transition",)},
        targets=("marketplace", "offers"),
    )
    split = TemporalSplit(
        train=[day(d) for d in range(90, 141, 7)],
        val=[day(d) for d in (154, 161, 168)],
        test=[day(d) for d in (182, 189, 196)],
        horizon=timedelta(days=14),
    )
    tab = build_table(generate(n_users=2500, seed=11), split, ldef, cfg)
    assert set(tab["split"].unique()) == {"train", "val", "test"}
    res = run(tab, ldef, cfg)
    mp = res["ap_by_target"]["marketplace"]
    assert mp["all"] > mp["act_tgt"]
    assert res["primary"]["delta"] > 0
