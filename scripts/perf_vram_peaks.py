#!/usr/bin/env python3
"""Peak GPU memory (and host RSS) of ONE job of each type, run alone: a tune trial, a full fit (one cell, 3 seeds + scoring) and a lattice node (+ its scoring), on the widest X6 arm
(``top``, 358 columns). Used to choose the worker count N of ``--workers`` (rule in docs/perf/xgb_gpu_verification.md).

    PYTHONPATH=src python scripts/perf_vram_peaks.py --out artifacts/perf/vram_peaks.json

Each job runs in its own child process (a fresh CUDA context); the parent (no CUDA) polls ``nvidia-smi --query-gpu=memory.used`` every ``--poll`` seconds (default 0.2, i.e. finer than the
1 s asked for, so that the 1-2 s trials are not missed) and reads ``VmHWM`` of the child at its end. Writes only under ``--out``'s directory and ``--scratch``; X6 artifacts are read only.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
EXEC = Path("/home/aiden/Workspace/csr-a1-exec")
WORST = {"eta": 0.05, "max_depth": 10, "min_child_weight": 1.0, "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 1.0, "reg_alpha": 0.001, "gamma": 0.001, "max_bin": 256}  # largest of the search space


def smi() -> float:
    try:
        return float(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.split()[0])
    except Exception:
        return float("nan")


def total_mib() -> float:
    return float(subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()[0])


def child(job: str, scratch: Path, outcome: str) -> None:
    import os
    import resource  # noqa: F401

    from csr.modules.adoption.experiments import x4, x6
    from perf_equivalence_x6 import make_env

    env, _ = make_env(EXEC)
    saved = json.loads((EXEC / "artifacts" / "x6" / "params" / "xgb_x6.json").read_text())["studies"]
    best = saved[f"{outcome}/top"]["best_params"]
    t0 = time.perf_counter()
    info: dict = {}
    if job in ("tune_trial_best", "tune_trial_worst"):
        d = x6.XArmData(env, outcome, "top", "S2", "S3", x4.NEG_W, 17, "val", load_train=True)
        L = x4.XGBLearner(d, fast=True)
        t1 = time.perf_counter()
        f = L.fit_inner(d, best if job.endswith("best") else WORST, 17)
        info = {"load_s": round(t1 - t0, 1), "trial_s": round(time.perf_counter() - t1, 1), "best_round": f["best"], "n_columns": len(d.cols)}
    elif job == "full_fit":
        r = x6._run_cell(env, best, scratch, outcome, "top", (17, 23, 42), "S2", "S3", print, True, False)
        info = {"n_runs": len(r)}
    elif job == "lattice_node":
        r = x6._lattice_outcome(env, best, scratch, outcome, [31], 17, "S2", "S3", print, True)
        info = {"n_runs": len(r)}
    else:
        raise SystemExit(f"unknown job {job}")
    hwm = [int(ln.split()[1]) for ln in open("/proc/self/status") if ln.startswith("VmHWM")][0] / 1048576
    print("CHILD_RESULT " + json.dumps({"job": job, "wall_s": round(time.perf_counter() - t0, 1), "rss_peak_gb": round(hwm, 2), **info}), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE.parent / "artifacts" / "perf" / "vram_peaks.json")
    ap.add_argument("--scratch", type=Path, default=HERE.parent / "artifacts" / "perf" / "vram_scratch")
    ap.add_argument("--outcome", default="A1")
    ap.add_argument("--jobs", default="tune_trial_best,tune_trial_worst,full_fit,lattice_node")
    ap.add_argument("--poll", type=float, default=0.2)
    ap.add_argument("--child", default="")
    a = ap.parse_args()
    if a.child:
        child(a.child, a.scratch, a.outcome)
        return 0
    idle = smi()
    res = {"gpu_total_mib": total_mib(), "gpu_idle_mib": idle, "poll_s": a.poll, "jobs": {}}
    for job in a.jobs.split(","):
        peak, stop, series = idle, threading.Event(), []

        def poll():
            nonlocal peak
            while not stop.is_set():
                v = smi()
                series.append(v)
                peak = max(peak, v)
                time.sleep(a.poll)

        th = threading.Thread(target=poll, daemon=True)
        th.start()
        p = subprocess.run(["nice", "-n", "19", sys.executable, "-u", __file__, "--child", job, "--scratch", str(a.scratch), "--outcome", a.outcome], capture_output=True, text=True)
        stop.set()
        th.join()
        line = [ln for ln in p.stdout.splitlines() if ln.startswith("CHILD_RESULT ")]
        r = json.loads(line[0][len("CHILD_RESULT "):]) if line else {"error": (p.stderr or p.stdout)[-2000:]}
        res["jobs"][job] = {**r, "peak_used_mib": peak, "peak_job_mib": peak - idle, "n_samples": len(series), "exit": p.returncode}
        print(job, res["jobs"][job], flush=True)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1))
        time.sleep(3)
    return 0


if __name__ == "__main__":
    sys.exit(main())
