import json

import yaml

from csr.core.config import config_hash, load_config
from csr.core.runs import finish_run, peak_rss_gb, record_stage, start_run, timed


def test_extends_merges_and_child_wins(tmp_path):
    (tmp_path / "base.yaml").write_text("a: 1\nb: {x: 1, y: 2}\nl: [1, 2]\n")
    (tmp_path / "child.yaml").write_text("extends: base.yaml\nb: {y: 3}\nl: [9]\n")
    cfg = load_config(tmp_path / "child.yaml")
    assert cfg == {"a": 1, "b": {"x": 1, "y": 3}, "l": [9]}
    assert config_hash(cfg) == config_hash(dict(reversed(list(cfg.items()))))


def test_real_ladder_config_resolves():
    from pathlib import Path

    from csr.modules.adoption.config_a1 import a1_config

    cfg = a1_config(Path(__file__).resolve().parents[2] / "configs/experiments/a1/e1_1_ladder.yaml")
    assert cfg.win.W_days == 60 and cfg.cal.name == "main" and set(cfg.outcomes) == {"A1", "B1", "B2"}
    assert cfg.click_threshold == {"A1": 33, "B1": 8, "B2": 11} and cfg.win.h_eff_days == 28
    assert cfg.label_hash("A1") != cfg.label_hash("B1")


def test_run_manifest_records_cost_and_provenance(tmp_path):
    run = start_run(tmp_path, "t", {"k": 1}, seed=17, registry_hash="abc", repo_root=tmp_path)
    with timed("stage", tmp_path / "log.jsonl"):
        sum(range(1000))
    record_stage(run, "ladder", 1.5, tier="S1")
    finish_run(run)
    m = json.loads((run / "manifest.json").read_text())
    assert m["seed"] == 17 and m["feature_registry_hash"] == "abc" and m["stages"]["ladder"]["wall_s"] == 1.5
    assert m["peak_rss_gb"] > 0 and m["wall_s_total"] == 1.5 and "git_sha" in m and "uv_lock_sha256" in m
    assert json.loads((tmp_path / "log.jsonl").read_text().splitlines()[0])["stage"] == "stage"
    assert yaml.safe_load((run / "config.yaml").read_text()) == {"k": 1}
    assert peak_rss_gb() > 0


def test_same_second_runs_get_distinct_ids_and_never_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr("csr.core.runs.make_run_id", lambda slug: f"20260101-000000_{slug}_abc1234")
    a = start_run(tmp_path, "t", {"k": 1}, seed=17, repo_root=tmp_path)
    (a / "marker").write_text("keep")
    b = start_run(tmp_path, "t", {"k": 2}, seed=23, repo_root=tmp_path)
    c = start_run(tmp_path, "t", {"k": 3}, seed=42, repo_root=tmp_path)
    assert len({a.name, b.name, c.name}) == 3 and b.name == a.name + "-2" and c.name == a.name + "-3"
    assert (a / "marker").read_text() == "keep" and yaml.safe_load((a / "config.yaml").read_text()) == {"k": 1}
