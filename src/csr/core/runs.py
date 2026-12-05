"""Append-only run directories: artifacts/runs/<run_id>/{config.yaml, manifest.json, metrics.json}.

The manifest carries what is needed to reproduce a run (git sha, config hash, dataset manifest sha,
feature-registry hash, seed, ``uv.lock`` hash) and what it cost (wall time and peak RSS per stage).
Peak RSS is the whole process (``ru_maxrss``), which only ever grows inside one process: stages that
need a clean number run as separate CLI invocations and are logged by ``timed``.
"""
from __future__ import annotations

import hashlib
import json
import platform
import resource
import subprocess
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import yaml


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "nogit"


def file_sha256(path: Path) -> str | None:
    p = Path(path)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def peak_rss_gb() -> float:
    """Peak resident set size of this process (and its finished children), GB."""
    kb = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    return round(kb / 1024 / 1024, 3)


def make_run_id(slug: str) -> str:
    sha = _git("rev-parse", "--short=7", "HEAD")
    dirty = "-dirty" if _git("status", "--porcelain") not in ("", "nogit") else ""
    return f"{datetime.now(UTC):%Y%m%d-%H%M%S}_{slug}_{sha}{dirty}"


def start_run(root: Path, slug: str, config: dict, *, seed: int | None = None,
              dataset_manifest: Path | None = None, registry_hash: str | None = None,
              repo_root: Path | None = None) -> Path:
    base = make_run_id(slug)
    for n in range(1, 1000):  # ids have 1 s resolution: a second run in the same second gets -2, -3, ...
        run = root / (base if n == 1 else f"{base}-{n}")
        try:
            run.mkdir(parents=True, exist_ok=False)  # never overwrite an old run
            break
        except FileExistsError:
            continue
    else:
        raise FileExistsError(f"no free run id for {base} under {root}")
    text = yaml.safe_dump(config, sort_keys=True)
    (run / "config.yaml").write_text(text)
    manifest = {
        "git_sha": _git("rev-parse", "HEAD"),
        "config_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "python": platform.python_version(),
        "started_utc": datetime.now(UTC).isoformat(),
        "seed": seed,
        "dataset_manifest_sha256": file_sha256(dataset_manifest) if dataset_manifest else None,
        "feature_registry_hash": registry_hash,
        "uv_lock_sha256": file_sha256((repo_root or Path.cwd()) / "uv.lock"),
        "stages": {},
    }
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return run


def record_stage(run: Path, stage: str, wall_s: float, **extra) -> None:
    """Add one stage (wall seconds, peak RSS so far, extras) to the run manifest."""
    p = run / "manifest.json"
    m = json.loads(p.read_text())
    m["stages"][stage] = {"wall_s": round(wall_s, 2), "peak_rss_gb": peak_rss_gb(), **extra}
    p.write_text(json.dumps(m, indent=2, default=float))


def finish_run(run: Path) -> None:
    p = run / "manifest.json"
    m = json.loads(p.read_text())
    m["finished_utc"] = datetime.now(UTC).isoformat()
    m["peak_rss_gb"] = max([peak_rss_gb(), *[s.get("peak_rss_gb", 0) for s in m["stages"].values()]])
    m["wall_s_total"] = round(sum(s["wall_s"] for s in m["stages"].values()), 2)
    p.write_text(json.dumps(m, indent=2, default=float))


@contextmanager
def timed(stage: str, log: Path | None = None, **extra):
    """Time a stage; append ``{stage, wall_s, peak_rss_gb, ...}`` as one JSON line to ``log``."""
    t0 = time.perf_counter()
    info: dict = dict(extra)
    try:
        yield info
    finally:
        rec = {"stage": stage, "wall_s": round(time.perf_counter() - t0, 2),
               "peak_rss_gb": peak_rss_gb(), "utc": datetime.now(UTC).isoformat(), **info}
        if log is not None:
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("a") as f:
                f.write(json.dumps(rec, default=str) + "\n")


def write_metrics(run: Path, metrics: dict) -> None:
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
