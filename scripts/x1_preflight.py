#!/usr/bin/env python3
"""Preflight of the X1 queue (stage s0). Exit 1 and a message on the first failed check; writes artifacts/x1/preflight.json (or --out) otherwise.

Checks: CUDA available and the GPU idle, tag a1-prereg, the dated X1 deviation entry of 05/12/2026 committed (and the prereg file clean), thread caps of 6, the X4 XGBoost
parameters, the LightGBM Q6 reference runs of val and test, free disk. With ``--test``: the S3 samples and features of the test origins exist (file names only, no label is read).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MARK = "X1 is run by decision of the user after X4"
REF_VAL = "artifacts/runs/20261129-140148_a1-ladder-s3_96808d5/preds.parquet"
REF_TEST = "artifacts/runs/20261203-144104_a1-ladder-s3_90717d3/preds.parquet"


def sh(*a: str) -> str:
    return subprocess.run(a, cwd=ROOT, capture_output=True, text=True).stdout.strip()


def fail(msg: str) -> None:
    print(f"PREFLIGHT FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--out", default="artifacts/x1/preflight.json")
    a = ap.parse_args()
    info: dict = {"commit": sh("git", "rev-parse", "--short", "HEAD"), "branch": sh("git", "branch", "--show-current")}
    import torch

    if not torch.cuda.is_available():
        fail("CUDA is not available")
    info["gpu"] = torch.cuda.get_device_name(0)
    busy = sh("nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader")
    if busy:
        fail(f"the GPU is in use by another process: {busy}")
    if "a1-prereg" not in sh("git", "tag", "--list", "a1-prereg").split():
        fail("tag a1-prereg missing")
    prereg = ROOT / "docs/prereg/a1_signal.md"
    if MARK not in prereg.read_text():
        fail("the dated X1 deviation entry is not in docs/prereg/a1_signal.md")
    if sh("git", "status", "--porcelain", "--", "docs/prereg/a1_signal.md"):
        fail("docs/prereg/a1_signal.md has uncommitted changes (the deviation entry must be committed before any X1 result)")
    c = sh("git", "log", "--format=%h", "-S" + MARK, "--", "docs/prereg/a1_signal.md")
    if not c:
        fail("no commit contains the X1 deviation entry")
    info["deviation_commit"] = c.split()[-1]
    caps = {k: os.environ.get(k) for k in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    if any(v != "6" for v in caps.values()):
        fail(f"thread caps are not 6: {caps}")
    info["thread_caps"] = caps
    xp = json.loads((ROOT / "artifacts/x4/params/xgb.json").read_text())["studies"]
    if "A1/q5" not in xp:
        fail("artifacts/x4/params/xgb.json has no A1/q5 study")
    for f in (REF_VAL, REF_TEST):
        if not (ROOT / f).exists():
            fail(f"reference run missing: {f}")
    free = shutil.disk_usage(ROOT).free / 1e9
    info["disk_free_gb"] = round(free)
    if free < 60:
        fail(f"only {free:.0f} GB of disk free (the test token files need about 20 GB)")
    if a.test:
        sys.path.insert(0, str(ROOT / "src"))
        from csr.cli import _store
        from csr.modules.adoption.config_a1 import a1_config
        from csr.modules.adoption.pipeline import feature_path, sample_path

        from csr.cli import A1_CFG

        cfg, st = a1_config(A1_CFG), _store()
        tests = [o for o in cfg.cal.test if cfg.split_of(o) == "test"]
        miss = [str(sample_path(st, "S3", cfg, o, d)) for o in cfg.outcomes for d in tests if not sample_path(st, "S3", cfg, o, d).exists()]
        if miss:
            fail(f"test samples missing at S3: {miss[:3]}")
        info["test_origins"] = tests
        info["test_samples_present"] = True
        dirs = [feature_path(st, "S3", cfg, "act", d, None) for d in tests]
        if not all(p.exists() for p in dirs):
            fail("shared test features missing at S3")
    Path(ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
