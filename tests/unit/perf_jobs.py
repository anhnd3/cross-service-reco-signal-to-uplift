"""Job functions for the scheduler tests (importable by name in a spawned worker: ``tests.unit.perf_jobs:<function>``)."""
from __future__ import annotations

import os
import time

import numpy as np


def square(x: int, delay: float = 0.0) -> dict:
    time.sleep(delay)
    return {"x": x, "sq": x * x, "pid": os.getpid()}


def fail(msg: str = "boom", delay: float = 0.0) -> None:
    time.sleep(delay)
    raise ValueError(msg)


def env_probe() -> dict:
    return {"omp": os.environ.get("OMP_NUM_THREADS"), "xgb": os.environ.get("CSR_XGB_NTHREAD"), "polars": os.environ.get("POLARS_MAX_THREADS"), "nice": os.getpriority(os.PRIO_PROCESS, 0),
            "pid": os.getpid(), "ppid": os.getppid(), "sid": os.getsid(0)}


def hog(mb: int = 400, hold: float = 10.0) -> str:
    a = np.ones(mb * 2**20 // 8)  # touched pages: resident
    time.sleep(hold)
    return str(a.sum())


def study_cpu(seed: int, n_trials: int = 8) -> dict:
    """An Optuna TPE study with a deterministic CPU objective (the tuner of x4, no GPU)."""
    from csr.modules.adoption.experiments import x4

    space = {"a": ("float", 0.0, 1.0, False), "k": ("int", 1, 9), "m": ("cat", [128, 256])}

    def obj(p):
        return -((p["a"] - 0.3) ** 2) - 0.01 * abs(p["k"] - 5) + 0.001 * (p["m"] == 256), {"k": p["k"]}

    r = x4.tune_study("t", space, {"a": 0.9, "k": 1, "m": 128}, obj, seed, max_trials=n_trials, cap_h=1.0, log=lambda m: None)
    return {"best_params": r["best_params"], "trials": [(t["params"], t["ap"]) for t in r["trials"]]}


def make_xgb_data(seed: int = 1, n: int = 6000, k: int = 10):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, k)).astype(np.float32)
    x[rng.random(x.shape) < 0.05] = np.nan
    logit = 2 * np.nan_to_num(x[:, 0]) + np.nan_to_num(x[:, 1]) * np.nan_to_num(x[:, 2]) - 3
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int8)
    org = np.where(np.arange(n) < n // 2, 1213, 1220)
    it, iv = np.arange(0, n * 2 // 3), np.arange(n * 2 // 3, n)
    return x, y, org, it, iv


def study_xgb(seed: int, fast: bool, n_trials: int = 5) -> dict:
    """A small TPE study of XGBoost-GPU early-stopping fits (GPU). Returns the parameters, APs and rounds of every trial."""
    from csr.modules.adoption.experiments import x4

    x, y, org, it, iv = make_xgb_data(seed)
    space = {k: v for k, v in x4.XGB_SPACE.items() if k in ("eta", "max_depth", "subsample", "max_bin")}
    probe = {**x4.XGB_PROBE}

    class D:
        pass

    d = D()
    d.x, d.y, d.org, d.it, d.iv = x, y, org, it, iv
    L = x4.XGBLearner(d, fast=fast)

    def obj(p):
        full = {**x4.XGB_PROBE, **p}
        f = L.fit_inner(d, full, 17)
        return f["best_ap"], {"best": f["best"]}

    r = x4.tune_study("t", space, probe, obj, 17, max_trials=n_trials, cap_h=1.0, log=lambda m: None)
    L.close()
    return {"best_params": r["best_params"], "trials": [(t["params"], t["ap"], t["best"]) for t in r["trials"]]}


def oom_once(marker: str) -> dict:
    """Fails with a CUDA out-of-memory message the first time (marker file absent), succeeds when it is run again."""
    from pathlib import Path

    m = Path(marker)
    if not m.exists():
        m.write_text("1")
        raise RuntimeError("CUDA error: out of memory (simulated)")
    return {"attempt": 2, "pid": os.getpid()}


def oom_always() -> None:
    raise RuntimeError("cudaMalloc failed: out of memory (simulated)")
