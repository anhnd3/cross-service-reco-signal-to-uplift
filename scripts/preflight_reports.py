#!/usr/bin/env python3
"""Preflight of every REPORT stage on REAL artifacts before a queue starts (plan 31.3.3).

The smoke outputs of the earlier preflights did not have the schema of the real metrics, so the e17 report failed with KeyError on the first real run (the same kind of failure
as q01 on 30/11). Here each report builder runs on real files of the repository's `artifacts/` (val runs, Track M val outputs, the S3 main-run predictions); nothing is written
into `artifacts/` or `docs/`. A failure exits 1 and the queue is not started.

    uv run python scripts/preflight_reports.py            # all reports
"""
import json
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "artifacts" / "runs"
MAIN_S3 = RUNS / "20261129-140148_a1-ladder-s3_96808d5"


def newest_real(glob: str, need: str, arm: str | None = None, split: str = "val") -> Path:
    """Latest run dir matching ``glob`` whose metrics carry ``need`` under outcomes.<o>.effects (the current schema) and (optionally) the arm."""
    import yaml

    best = None
    for d in sorted(RUNS.glob(glob)):
        try:
            x = json.loads((d / "metrics.json").read_text())
            r = (yaml.safe_load((d / "config.yaml").read_text()) or {}).get("run", {})
        except Exception:
            continue
        outs = x.get("outcomes") or {}
        if not outs or not all(need in (v.get("effects") or {}) for v in outs.values()):
            continue
        if arm and arm not in r.get("arms", "").split(","):
            continue
        if r.get("split", split) != split:
            continue
        best = d
    if best is None:
        raise FileNotFoundError(f"no real run for {glob} with effects.{need}")
    return best


def p_e17():
    from csr.modules.adoption.report_e17 import build, render

    res = build(ROOT, "val")
    assert res["rows"] and "r [95% CI]" in render(res)
    return f"{len(res['rows'])} rows"


def p_test_report():
    from csr.modules.adoption.report_test import build, render

    main = newest_real("*a1-ladder-s3*", "cohort_primary", "q6_all_tab_trans")
    cb = newest_real("*a1-catboost-s3*", "steps", "q5_all_tab")
    tr = newest_real("*a1-ladder-s3*", "steps", "t_add_retail")
    res = build(ROOT, main, cb, tr)
    assert "Q2" in render(res) or res["outcomes"]
    return f"main {main.name}, catboost {cb.name}, transfer {tr.name}"


def p_trackm_report():
    from csr.modules.adoption.report_trackm import build, collect_gpu, render, seed_ap

    d = ROOT / "artifacts" / "m2b" / "trackm"
    res = build(d, ["A1", "B1", "B2"], 17, 30, "val")
    res["seed_ap"] = seed_ap(d, ["A1", "B1", "B2"])
    assert render(res, [g for g in collect_gpu(d) if g["seed"] == 17])
    return "trackm val outputs"


def p_x1_report():
    """Real S3 predictions of the main run stand in for the arms (same keys, labels and cohorts as the real X1 files; the scores are the real Q5/Q6 logits)."""
    from csr.modules.adoption import report_x1 as R

    pred = MAIN_S3 / "preds.parquet"
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        for oid in ("A1", "B1", "B2"):
            ref = R.load_ref(pred, oid)
            rng = np.random.default_rng(0)
            noise = lambda: rng.normal(size=ref.height) * 0.05
            base = ref.select("user_id", "origin", "y")
            for stem, col in (("sasrec_{o}_all", "s_q5"), ("sasrec_{o}_target", "s_q2"), ("sasrec_{o}_shuffle", "s_q5"), ("tabm_{o}_all", "s_q6"), ("gru_l_{o}_all", "s_q2")):
                base.with_columns(pl.Series("logit", ref[col].to_numpy() + noise())).write_parquet(d / f"preds_{stem.format(o=oid)}_s17.parquet")
            base.with_columns(*[pl.Series(c, ref["s_q6"].to_numpy() + noise()) for c in ("s_hyb_cf", "s_hyb_in", "s_fusion")]).write_parquet(d / f"preds_hybrid_sasrec_{oid}_s17.parquet")
        # tuning and cost files with the real layout of x1-tune output
        (d / "sasrec_A1_all_s17.json").write_text(json.dumps({"outcome": "A1", "tag": "sasrec", "kind": "sasrec", "variant": "all", "seed": 17, "ap_val": 0.02, "gpu_hours": 0.1, "score_s": 5, "concurrent": False,
                                                              "peak_gpu_gb": 3.0, "device": "x"}))
        res = R.build(d, pred, ["A1", "B1", "B2"], 17, 30, [17])
        assert R.render(res)
    return f"main preds {MAIN_S3.name}"


def p_x2_report():
    from csr.modules.adoption import report_x2

    ci = {"r": -0.1, "r_lo": -0.2, "r_hi": 0.0}
    m = ("all", "naive", "aware", "highintent")
    res = {"A1": {"rows": 1, "positives": 1, "rounds": 1, "perm_importance": {k: {"g": ci} for k in m},
                  "shap": {"groups": {k: {"g": {"mean_abs": 0.1}} for k in m}, "source_shap_naive_minus_nonnaive": {"diff": 0.0, "lo": -0.1, "hi": 0.1, "note": "x"},
                           "families": {"naive": {"f": {"mean_abs": 0.1, "mean": 0.0}}}},
                  "bridge": [], "recency_reference": {"last_source_event_within_days": 60, "n": 10, "pos": 1, "rate": 0.1, "n_no_source_event_60d": 5, "pos_no_source_event_60d": 0},
                  "recency": [{"last_source_event_within_days": 1, "n1": 300, "rate1": 0.004, "rate0": 0.001, "lift": 4.0, "lo": 2.0, "hi": 7.0}]}}
    assert "reference" in report_x2.render(res, "val")
    return "fixture with the keys written by run_x2 (no real x2 JSON exists before the first x2 run)"


STAGES = {"e17-report": p_e17, "test-report": p_test_report, "trackm-report": p_trackm_report, "x1-report": p_x1_report, "x2-report": p_x2_report}


def main() -> int:
    bad = 0
    for name, fn in STAGES.items():
        try:
            print(f"OK   {name}: {fn()}")
        except Exception:
            bad += 1
            print(f"FAIL {name}\n{traceback.format_exc()}")
    print("preflight reports:", "FAILED" if bad else "all passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
