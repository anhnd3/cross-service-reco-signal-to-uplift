"""M2b aggregation must read runs of both metrics.json schemas (q01 failed on the old one: no ``effects``)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from csr.modules.adoption import report_m2b as R


def _table(q2: float, q5: float) -> list[dict]:
    return [
        {"arm": "q2_act_tgt", "estimand": "E-dep", "ap_macro": q2, "per_origin": []},
        {"arm": "q5_all_tab", "estimand": "E-dep", "ap_macro": q5, "per_origin": []},
        {"arm": "q5_all_tab", "estimand": "E-retro", "ap_macro": 0.9, "per_origin": []},
    ]


def _outcome(q2: float, q5: float, new: bool) -> dict:
    o = {
        "table": _table(q2, q5),
        "arms": {"q2_act_tgt": {}, "q5_all_tab": {}},
        "eval_rows": 10,
        "eval_pos": 2,
    }
    if new:
        o["effects"] = {"n_boot": 50, "ap_all": {"q2_act_tgt": q2, "q5_all_tab": q5}}
    return o


def _run(root: Path, name: str, seed: int, tier: str, w: float, new: bool, q2=0.02, q5=0.022):
    d = root / "artifacts" / "runs" / name
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump({"run": {"params": "tuned.json"}}))
    m = {
        "tier": tier,
        "seed": seed,
        "neg_w": w,
        "calendar": "main",
        "outcomes": {oid: _outcome(q2, q5, new) for oid in ("A1", "B1", "B2")},
    }
    (d / "metrics.json").write_text(json.dumps(m))
    return d


def test_ap_by_arm_old_and_new_schema_agree():
    old, new = _outcome(0.02, 0.022, False), _outcome(0.02, 0.022, True)
    assert "effects" not in old
    assert R.ap_by_arm(old) == R.ap_by_arm(new) == {"q2_act_tgt": 0.02, "q5_all_tab": 0.022}


def test_ap_by_arm_ignores_non_edep_rows():
    assert R.ap_by_arm(_outcome(0.02, 0.022, False))["q5_all_tab"] == pytest.approx(0.022)


def test_seed_summary_reads_old_schema_runs(tmp_path):
    for i, (seed, w) in enumerate([(17, 0.1), (23, 0.1), (42, 0.1), (17, 1.0)]):
        _run(tmp_path, f"2026{i:02d}_a1-ladder-s2_x", seed, "S2", w, new=False, q5=0.022 + 0.0005 * i)
    runs = R.official_runs(tmp_path)
    assert len(runs) == 4
    s = R.seed_summary({k: v for k, v in runs.items() if k[1] == "S2"}, "S2", 0.1)
    assert s["A1"]["seeds"] == [17, 23, 42]
    assert s["A1"]["r_mean"] == pytest.approx(0.0 + (0.022 + 0.0005) / 0.02 - 1, abs=0.05)
    assert s["delta_min"] >= 0.02


def test_seed_summary_mixes_old_and_new_schema(tmp_path):
    _run(tmp_path, "202601_a1-ladder-s3_x", 17, "S3", 0.1, new=True)
    _run(tmp_path, "202602_a1-ladder-s3_y", 23, "S3", 0.1, new=False)
    s = R.seed_summary(R.official_runs(tmp_path), "S3", 0.1)
    assert s["A1"]["seeds"] == [17, 23] and len(s["A1"]["r"]) == 2
