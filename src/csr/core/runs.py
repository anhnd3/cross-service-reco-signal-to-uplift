"""Append-only run directories: artifacts/runs/<run_id>/{config.yaml, manifest.json, metrics.json}."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import yaml


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "nogit"


def make_run_id(slug: str) -> str:
    sha = _git("rev-parse", "--short=7", "HEAD")
    dirty = "-dirty" if _git("status", "--porcelain") not in ("", "nogit") else ""
    return f"{datetime.now(UTC):%Y%m%d-%H%M%S}_{slug}_{sha}{dirty}"


def start_run(root: Path, slug: str, config: dict) -> Path:
    run = root / make_run_id(slug)
    run.mkdir(parents=True, exist_ok=False)  # never overwrite an old run
    text = yaml.safe_dump(config, sort_keys=True)
    (run / "config.yaml").write_text(text)
    manifest = {
        "git_sha": _git("rev-parse", "HEAD"),
        "config_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "python": platform.python_version(),
        "started_utc": datetime.now(UTC).isoformat(),
    }
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return run


def write_metrics(run: Path, metrics: dict) -> None:
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
