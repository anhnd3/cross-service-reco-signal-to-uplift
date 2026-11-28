"""PG1 harness on synthetic data: oracle PR-AUC is the ceiling; report LightGBM's ratio."""
from datetime import timedelta

from csr.core.eval.bootstrap import grouped_ap
from csr.core.time.split import TemporalSplit
from csr.modules.adoption.experiments.e1_1_ladder import E11Config, build_table, run
from csr.modules.adoption.labels import LabelDef
from csr.modules.adoption.synthetic import day, generate, oracle_scores


def test_oracle_is_ceiling_and_ratio_is_reported():
    cfg = E11Config(n_boot=50)
    ldef = LabelDef(strict={"retail": ("order",), "marketplace": ("order",),
                            "offers": ("transition",)}, targets=("marketplace",))
    split = TemporalSplit([day(d) for d in range(90, 141, 7)], [day(d) for d in (154, 161, 168)],
                          [day(d) for d in (182, 189, 196)], timedelta(days=14))
    events, latent = generate(n_users=2500, seed=11, return_latent=True)
    res = run(build_table(events, split, ldef, cfg), ldef, cfg)
    sc = oracle_scores(res["_scored"], latent, cfg.win.H_days)
    oracle, lgbm = grouped_ap(sc, "s_oracle"), grouped_ap(sc, "s_all")
    print(f"oracle AP {oracle:.3f}  LightGBM F_all {lgbm:.3f}  ratio {lgbm / oracle:.2f}")
    assert oracle > grouped_ap(sc, "s_act_tgt")
    assert 0 < lgbm / oracle < 1.2
