import numpy as np
import polars as pl

from csr.modules.adoption import report_x1 as R


def _fake(tmp_path):
    rng = np.random.default_rng(0)
    n = 4000
    uid = np.repeat(np.arange(n // 2), 2)
    org = np.tile([1235, 1242], n // 2).astype(np.int32)
    y = (rng.random(n) < 0.05).astype(np.int8)
    z = y * 1.0 + rng.normal(size=n)
    base = {"user_id": uid, "origin_day": org, "target": ["A1"] * n, "label_strict": y, "cohort": rng.choice(["naive", "aware"], n)}
    main = pl.concat([pl.DataFrame({**base, "model": [m] * n, "logit": z * s + rng.normal(size=n) * 0.1}) for m, s in ((R.Q6, 1.0), (R.Q5, 0.9), (R.Q2, 0.8))])
    main.write_parquet(tmp_path / "main.parquet")
    d = tmp_path / "x1"
    d.mkdir()
    for stem, s in (("sasrec_A1_all_s17", 1.2), ("sasrec_A1_target_s17", 0.8), ("tabm_A1_all_s17", 1.0)):
        pl.DataFrame({"user_id": uid, "origin": org, "y": y, "logit": z * s + rng.normal(size=n)}).write_parquet(d / f"preds_{stem}.parquet")
    pl.DataFrame({"user_id": uid, "origin": org, "y": y, "s_hyb_cf": z, "s_hyb_in": z, "s_fusion": z}).write_parquet(d / "preds_hybrid_sasrec_A1_s17.parquet")
    return d, tmp_path / "main.parquet"


def test_build_and_render(tmp_path):
    d, main = _fake(tmp_path)
    res = R.build(d, main, ["A1"], 17, 30, [17])
    o = res["outcomes"]["A1"]
    assert set(o["arms"]) == {"sas_all", "sas_tgt", "tabm", "hyb_cf", "hyb_in", "fusion"}
    assert res["holm_family_size"] == 4 and "has_value" in o["vs_q6"]["sas_all"] and "has_value" not in o["vs_q6"]["sas_tgt"]
    assert 0.5 < o["calibration"]["q6"]["slope"] < 1.5
    assert "has value" in R.render(res)


def test_label_mismatch_is_refused(tmp_path):
    d, main = _fake(tmp_path)
    x = pl.read_parquet(d / "preds_tabm_A1_all_s17.parquet")
    x.with_columns(pl.when(pl.col("user_id") == 0).then(1 - pl.col("y")).otherwise(pl.col("y")).alias("y")).write_parquet(d / "preds_tabm_A1_all_s17.parquet")
    try:
        R.load(d, main, "A1", 17)
    except AssertionError as e:
        assert "labels differ" in str(e)
    else:
        raise AssertionError("mismatch not detected")
