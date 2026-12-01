"""End to end on synthetic raw files: interim -> catalog -> halfday -> index -> samples -> features -> ladder -> export.

The planted signal (offers clicks carry z) must show up for B1 and not for A1 / B2; the oracle is the AP ceiling (PG1);
the export passes article 2's contract on the split it was allowed to score (val).
"""
import polars as pl
import pytest

from csr.core.eval.bootstrap import grouped_ap
from csr.modules.adoption.experiments.e1_1_ladder import run_ladder
from csr.modules.adoption.export import make_preds, value_ref
from csr.modules.adoption.pipeline import origins_for, run_features, run_samples
from csr.modules.adoption.synthetic import oracle_scores
from csr.modules.decision.sources.a1_scores import check_inputs

ARMS = ["q1_act", "q2_act_tgt", "q5_all_tab", "q7_all_tab_emb"]


@pytest.fixture(scope="module")
def ladder(synthetic):
    store, cfg, latent, raw = synthetic
    org = origins_for(cfg, "dev")
    run_samples(store, cfg, "S3", org, "dev")
    run_features(store, cfg, "S3", org, chunk=100)  # one slice: the synthetic store is tiny; slicing is tested separately
    users = pl.read_parquet(raw / "users.pq").select(pl.col("user_id").cast(pl.Int64), "region", "socdem_cluster")
    res = run_ladder(store, cfg, "S3", ["A1", "B1", "B2"], ARMS, "val", n_boot=40, users=users, verbose=False)
    return store, cfg, latent, res


def test_only_dev_origins_are_built(synthetic):
    _, cfg, _, _ = synthetic
    assert origins_for(cfg, "dev") == [131, 138, 145, 152, 159, 167, 174]  # no gap, no test
    with pytest.raises(KeyError):
        cfg.split_of(160)


def test_locked_test_labels_are_never_computed_on_the_dev_index(synthetic, tmp_path):
    """First test origin: its cutoff is still inside the dev scope but every label window is not -> labels are null.
    Later test origins need events beyond the dev scope -> refused."""
    store, cfg, *_ = synthetic
    out = pl.read_parquet(run_samples(store, cfg, "S3", [188], "dev") and
                          store.tier_dir("S3") / "samples" / cfg.label_hash("A1") / "outcome=A1" / "origin=188" / "part.pq")
    assert out["y_strict"].null_count() == out.height and out["y_confirmed"].null_count() == out.height
    with pytest.raises(PermissionError):
        run_samples(store, cfg, "S3", [195], "dev")


def test_dev_index_never_sees_test_label_window(synthetic):
    store, cfg, *_ = synthetic
    fo = pl.read_parquet(store.index_dir / "first_outcome_dev.parquet")
    assert fo["first_ts"].max() < cfg.dev_end * 86_400_000_000
    assert fo["second_ts"].drop_nulls().max() < cfg.dev_end * 86_400_000_000


def test_ladder_runs_and_q7_is_reported_as_not_built(ladder):
    _, _, _, res = ladder
    for oid in ("A1", "B1", "B2"):
        assert "F_emb" in res["outcomes"][oid]["arms"]["q7_all_tab_emb"]["skipped"]
        assert res["outcomes"][oid]["eval_pos"] > 20


def test_planted_cross_domain_signal_is_largest_for_b1(ladder):
    """B1's hazard depends on z, which only the offers clicks reveal. A1 and B2 depend on activity a only: source
    features still help B2 a little (a sharper estimate of activity, i.e. volume), so the check is on the ordering."""
    _, _, _, res = ladder
    ap = {oid: {r["arm"]: r["ap_macro"] for r in res["outcomes"][oid]["table"] if r["estimand"] == "E-dep"} for oid in ("A1", "B1", "B2")}
    gain = {oid: ap[oid]["q5_all_tab"] / ap[oid]["q2_act_tgt"] - 1 for oid in ap}
    assert gain["B1"] > 0.25 and gain["B1"] > gain["A1"] + 0.15 and gain["B1"] > gain["B2"]
    assert ap["B1"]["q2_act_tgt"] > ap["B1"]["q0_global_pop"]


def test_oracle_is_the_ceiling(ladder):
    _, cfg, latent, res = ladder
    sc = res["_scored"].filter(pl.col("outcome_id") == "B1")
    s = oracle_scores(sc, latent, cfg.win.H_days)
    oracle, q5 = grouped_ap(s, "s_oracle"), grouped_ap(s, "s_q5_all_tab")
    assert oracle > grouped_ap(s, "s_q2_act_tgt") and 0 < q5 / oracle < 1.2


def test_estimands_and_cohorts_are_reported(ladder):
    _, _, _, res = ladder
    ests = {r["estimand"] for r in res["outcomes"]["A1"]["table"]}
    assert {"E-dep", "E-retro"} <= ests and any(e.startswith("E-dep|") for e in ests)


def test_export_passes_contract_on_val(ladder):
    _, cfg, _, res = ladder
    preds = make_preds(res["_scored"], cfg, ARMS, seed=17, neg_w=1.0)
    assert check_inputs(preds, required_splits=("val",)) == []
    assert "no rows for split=test" in " ".join(check_inputs(preds))  # test is not scored before the prereg freeze
    assert set(preds["split"].unique()) == {"val"} and not preds["retrospective"].any()
    assert {"task", "outcome_id", "cohort", "embargo_outcome", "label_def_hash", "retrospective"} <= set(preds.columns)
    assert set(preds["target"].unique()) == {"A1", "B1", "B2"} and (preds["logit"].min() < 0)
    assert set(preds.filter(pl.col("target") == "A1")["task"].unique()) == {"A"}


def test_value_ref_uses_only_pre_val_adopters(ladder):
    store, cfg, *_ = ladder
    assert cfg.cal.name == "synthetic"
    v = value_ref(store, cfg)
    assert v["target"].to_list() == ["A1", "B1", "B2"] and (v["n_adopters"] > 0).all()
    assert v["median_price_proxy"].null_count() == 0  # synthetic catalogs all carry a price
    assert not v["monetary"].any()  # T-ECD prices are anonymised: never an amount of money


def test_diagnostics_are_emitted(ladder):
    _, _, _, res = ladder
    d = res["outcomes"]["B1"]["diagnostics"]
    assert {"act_only_vs_best_heuristic", "single_feature_vs_full_model", "planned_at_M2b"} <= set(d)
    assert 0 < d["single_feature_vs_full_model"]["ratio"] < 2 and isinstance(d["single_feature_vs_full_model"]["warning"], bool)


def test_sliced_features_equal_unsliced(synthetic):
    """Building features per uhash slice must give the same rows and values as one pass (memory does not depend on the tier)."""
    import shutil

    from csr.modules.adoption.pipeline import feature_path

    store, cfg, *_ = synthetic
    d = 159
    whole = {b: pl.read_parquet(feature_path(store, "S3", cfg, b, d, None if b == "act" else "A1") / "*.pq").sort("user_id")
             for b in ("act", "tgt", "srcsem")}
    for b in whole:
        shutil.rmtree(feature_path(store, "S3", cfg, b, d, None if b == "act" else "A1"))
    run_features(store, cfg, "S3", [d], blocks_only=("act", "tgt", "srcsem"), chunk=20)
    for b, df in whole.items():
        p = feature_path(store, "S3", cfg, b, d, None if b == "act" else "A1")
        assert len(list(p.glob("part-*.pq"))) == 5
        got = pl.read_parquet(p / "*.pq").sort("user_id")
        assert got.equals(df), b


def test_e15_budget_runs_end_to_end_on_the_synthetic_store(synthetic):
    """Samples -> windowed events -> two budget arms -> LightGBM -> paired bootstrap, for a budget small enough for the synthetic users."""
    from csr.modules.adoption.experiments import e1_5_budget as B

    store, cfg, *_ = synthetic
    run_samples(store, cfg, "S3", origins_for(cfg, "dev"), "dev")
    res = B.run_budget(store, cfg, "S3", "S3", ["A1", "B2"], ns=(4,), n_boot=20, min_pos=3, verbose=False)
    for o in ("A1", "B2"):
        c = res["outcomes"][o]["4"]
        assert 0 <= c["coverage_rows"] <= 1 and c["n_eval"] > 0
        assert "skipped" in c or (c["M_vs_T"]["r"] == c["M_vs_T"]["r"] and c["ap_T"] > 0)
    assert "E1.5 matched event budget" in B.render(res)
