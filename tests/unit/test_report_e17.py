"""E1.7 report against the REAL metrics.json schema (outcomes.<o>.{table,arms,eval_rows,eval_pos,diagnostics,effects{n_boot,ap_all,steps,strata_primary,E-retro_primary,...}}).
The first version read ``effects`` of every run that matched the config and failed with KeyError on the early M2b runs (tuned parameters, same arms, no bootstrap block)."""
import hashlib
import json

import pytest
import yaml

from csr.modules.adoption import report_e17 as R


def _step(a=0.0206, b=0.0238):
    return {"arm_a": "q2_act_tgt", "arm_b": "q5_all_tab", "a": a, "b": b, "r": b / a - 1, "r_lo": 0.054, "r_hi": 0.28, "r_lo90": 0.063, "r_hi90": 0.247, "p": 0.005,
            "delta": 0.0032, "delta_lo": 0.0011, "delta_hi": 0.0064, "p_holm": 0.005}


def _outcome(with_effects: bool, n_boot: int = 1000):
    o = {"table": [{"arm": "q0_global_pop", "estimand": "E-dep", "ap_macro": 0.0023, "per_origin": [{"origin": 1235, "n": 10, "pos": 1, "ap": 0.002}]}],
         "arms": {"q2_act_tgt": {"n_features": 67, "best_round": 50, "tuned": True}, "q5_all_tab": {"n_features": 165, "best_round": 120, "tuned": True}},
         "eval_rows": 558906, "eval_pos": 1288, "wall_s": 12.7, "diagnostics": {"single_feature_vs_full_model": {"ratio": 0.5, "warning": False}}}
    if with_effects:
        s = _step()
        o["effects"] = {"n_boot": n_boot, "ap_all": {"q2_act_tgt": 0.0206, "q5_all_tab": 0.0238}, "steps": {"primary": s, "ctrl_missing_vs_q5": s},
                        "strata_primary": {"dec01": {**s, "n": 5, "pos": 1}}, "E-retro_primary": {k: v for k, v in s.items() if k not in ("arm_a", "arm_b", "p_holm")},
                        "cohort_primary": {}, "interaction_naive_minus_nonnaive": {}}
    return o


def _write_run(root, name, calendar, *, with_effects=True, n_boot=1000, sha="x", split="val", refit=False, seed=17):
    d = root / "artifacts" / "runs" / name
    d.mkdir(parents=True)
    run = {"arms": "q2_act_tgt,q5_all_tab", "neg_w": 0.1, "params": "artifacts/m2b/tuned_params.json", "params_sha256": sha, "split": split, "tier": "S2"}
    if refit:
        run["refit_val"] = True
    (d / "config.yaml").write_text(yaml.safe_dump({"run": run}))
    (d / "metrics.json").write_text(json.dumps({"tier": "S2", "eval_split": split, "seed": seed, "neg_w": 0.1, "calendar": calendar,
                                                "outcomes": {o: _outcome(with_effects, n_boot) for o in ("A1", "B1", "B2")}}))
    return d


def _root(tmp_path):
    (tmp_path / "artifacts" / "m2b").mkdir(parents=True)
    pf = tmp_path / "artifacts" / "m2b" / "tuned_params.json"
    pf.write_text("{}")
    return hashlib.sha256(pf.read_bytes()).hexdigest()


def test_old_schema_runs_are_skipped_not_a_keyerror(tmp_path):
    sha = _root(tmp_path)
    _write_run(tmp_path, "20261129-093014_a1-ladder-s2_x", "main", with_effects=False, sha=sha)  # early run: tuned params, no bootstrap block
    _write_run(tmp_path, "20261203-100000_a1-ladder-s2_y", "main", sha=sha)
    _write_run(tmp_path, "20261203-100100_a1-ladder-s2_y", "B30", sha=sha)
    res = R.build(tmp_path, "val")
    assert {r["calendar"] for r in res["rows"]} == {"main", "B30"} and len(res["rows"]) == 6
    assert res["rows"][0]["primary"]["r"] > 0 and res["rows"][0]["retro"]["r"] > 0
    txt = R.render(res)
    assert "B30" in txt and "dry run" in txt


def test_foreign_params_and_other_splits_are_ignored(tmp_path):
    sha = _root(tmp_path)
    _write_run(tmp_path, "20261203-100000_a1-ladder-s2_a", "main", sha="deadbeef")  # other parameter file
    _write_run(tmp_path, "20261203-100100_a1-ladder-s2_b", "H28", sha=sha, n_boot=200)  # too few replicates
    _write_run(tmp_path, "20261203-100200_a1-ladder-s2_c", "g48", sha=sha, split="test")
    _write_run(tmp_path, "20261203-100300_a1-ladder-s2_d", "W90", sha=sha)
    res = R.build(tmp_path, "val")
    assert {r["calendar"] for r in res["rows"]} == {"W90"}


def test_no_runs_is_a_loud_error(tmp_path):
    _root(tmp_path)
    with pytest.raises(ValueError, match="no E1.7 run"):
        R.build(tmp_path, "val")
