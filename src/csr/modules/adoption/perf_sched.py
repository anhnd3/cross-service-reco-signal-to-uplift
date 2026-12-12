"""A small process scheduler for independent XGBoost-GPU work (studies of different outcomes / arms, final fits of different cells, lattice outcomes).

Rules (they keep the results identical to the sequential run):

* One job = one function call in a **fresh worker process** (``spawn``, so each worker has its own CUDA context). Trials of one study are never split: a study is one job, its Optuna TPE
  sequence runs inside one process exactly as before (same seed, same trial order).
* The jobs are started in the order given, at most ``n_workers`` (default 2, at most 4) at a time; results are returned **in job order** whatever the completion order, and ``on_result``
  (called in the parent as each job finishes) lets the caller write its restart files; callers merge into a fixed canonical order.
* CPU: the total thread budget (default 6) is split, ``threads = total // n_workers`` per worker (``OMP_NUM_THREADS``, ``CSR_XGB_NTHREAD`` and the other BLAS / polars variables are set in the
  worker environment before the interpreter starts). Workers are ``nice 19``.
* RAM: each worker watches its own RSS and SIGKILLs itself above ``rss_limit_gb``; the parent also sums the workers' RSS against ``total_rss_limit_gb`` and kills them all. Workers stay in
  the parent's session and process group (no ``setsid``), so ``scripts/run_guarded.py`` (summed RSS of the session, ``killpg`` on breach) still sees and kills every worker.
  ``PR_SET_PDEATHSIG`` makes a worker die with its parent.
* A job function is named ``"package.module:function"``, takes keyword arguments and returns something picklable (plain data). ``n_workers == 1`` runs the jobs in-process, in order, with
  the same ``on_result`` calls (the sequential reference of the equivalence tests).

Failure policy: a failing job (exception, worker killed) does not stop the others; they finish and are merged. A job that failed with an out-of-memory-like error (CUDA / host OOM, worker killed
without a result) while several workers ran is **retried once, alone, in a fresh worker process** (all CPU threads, nothing else on the GPU) after the pool has drained; it fails the run only if the
retry fails too (``retry_oom=False`` switches the retry off). Then ``JobFailed`` is raised with the remaining errors. The RSS breach of the parent kills everything at once.
"""

from __future__ import annotations

import importlib
import os
import pickle
import signal
import sys
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

MAX_WORKERS = 4
DEFAULT_WORKERS = 2
TOTAL_THREADS = 6
ENV_TOTAL_THREADS, ENV_WORKER_RSS, ENV_TOTAL_RSS = "CSR_THREADS_TOTAL", "CSR_WORKER_RSS_GB", "CSR_GUARD_LIMIT_GB"
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "POLARS_MAX_THREADS", "RAYON_NUM_THREADS", "CSR_XGB_NTHREAD")


@dataclass
class Job:
    key: str
    fn: str  # "package.module:function"
    kwargs: dict = field(default_factory=dict)


class JobFailed(RuntimeError):
    def __init__(self, errors: dict[str, str]):
        self.errors = errors
        super().__init__("; ".join(f"{k}: {v.strip().splitlines()[-1] if v.strip() else v}" for k, v in errors.items()))


def clamp_workers(n: int | None) -> int:
    return max(1, min(int(n or DEFAULT_WORKERS), MAX_WORKERS))


def threads_per_worker(n_workers: int, total: int | None = None) -> int:
    total = int(total or os.environ.get(ENV_TOTAL_THREADS, TOTAL_THREADS))
    return max(1, total // max(1, n_workers))


def worker_rss_limit_gb(n_workers: int, explicit: float | None = None) -> float:
    """Per-worker RSS limit: the argument, else ``CSR_WORKER_RSS_GB``, else the guard limit of the whole run (``CSR_GUARD_LIMIT_GB``, the number given to run_guarded) divided by the workers,
    else 10 GB."""
    if explicit:
        return float(explicit)
    if os.environ.get(ENV_WORKER_RSS):
        return float(os.environ[ENV_WORKER_RSS])
    if os.environ.get(ENV_TOTAL_RSS):
        return float(os.environ[ENV_TOTAL_RSS]) / max(1, n_workers)
    return 10.0


def worker_env(n_workers: int, total_threads: int | None = None, extra: dict | None = None) -> dict[str, str]:
    t = str(threads_per_worker(n_workers, total_threads))
    return {**{k: t for k in THREAD_VARS}, **{k: str(v) for k, v in (extra or {}).items()}}


# ------------------------------------------------------------------------------------------------ helpers
def vm_rss_gb(pid: int | str = "self") -> float:
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return 0.0


def _resolve(path: str) -> Callable:
    mod, _, name = path.partition(":")
    obj = importlib.import_module(mod)
    for part in name.split("."):
        obj = getattr(obj, part)
    return obj


def _set_pdeathsig() -> None:
    try:
        import ctypes

        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    except Exception:
        pass


def _rss_watchdog(limit_gb: float, key: str, poll: float = 0.25) -> None:
    def run():
        while True:
            r = vm_rss_gb()
            if r > limit_gb:
                print(f"perf_sched: worker {key} killed at {r:.1f} GB RSS > {limit_gb:.1f} GB", file=sys.stderr, flush=True)
                os.kill(os.getpid(), signal.SIGKILL)
            time.sleep(poll)

    threading.Thread(target=run, daemon=True, name="rss-watchdog").start()


def _worker_main(conn, key: str, fn_path: str, kwargs: dict, nice: int, rss_limit_gb: float | None) -> None:
    try:
        if nice:
            os.setpriority(os.PRIO_PROCESS, 0, nice)
        _set_pdeathsig()
        if rss_limit_gb:
            _rss_watchdog(rss_limit_gb, key)
        res = _resolve(fn_path)(**kwargs)
        conn.send(("ok", res))
    except BaseException:
        try:
            conn.send(("err", traceback.format_exc()))
        except Exception:
            pass
    finally:
        try:
            conn.close()
        except Exception:
            pass


@dataclass
class _Run:
    proc: object
    conn: object
    t0: float


OOM_MARKERS = ("out of memory", "outofmemory", "cudamalloc", "bad_alloc", "cuda error", "memoryerror", "cannot allocate memory", "exited with code")


def looks_like_oom(err: str) -> bool:
    e = err.lower()
    return any(m in e for m in OOM_MARKERS)


def assert_picklable(jobs: list[Job]) -> None:
    for j in jobs:
        try:
            pickle.dumps(j.kwargs)
        except Exception as e:
            raise TypeError(f"job {j.key}: the arguments cannot be pickled for a worker process: {e}") from e


def run_jobs(jobs: list[Job], n_workers: int | None = DEFAULT_WORKERS, *, total_threads: int | None = None, rss_limit_gb: float | None = None, total_rss_limit_gb: float | None = None,
             nice: int = 19, retry_oom: bool = True, isolate: bool = False, on_result: Callable[[str, object], None] | None = None, gate: Callable[[Job], None] | None = None, extra_env: dict | None = None, log: Callable[[str], None] = print,
             poll: float = 0.2) -> dict[str, object]:
    """Run ``jobs`` and return ``{key: result}`` in job order.

    ``gate(job)`` is called in the parent just before a job starts; an exception stops the launching of further jobs (the running ones finish) and is raised in the ``JobFailed`` at the end.
    ``on_result(key, result)`` is called in the parent as each job finishes (completion order).
    """
    keys = [j.key for j in jobs]
    assert len(set(keys)) == len(keys), "job keys must be unique"
    n = clamp_workers(n_workers)
    results: dict[str, object] = {}
    errors: dict[str, str] = {}

    def done(key: str, val) -> None:
        results[key] = val
        if on_result is not None:
            try:
                on_result(key, val)
            except Exception:
                errors[f"{key} (merge)"] = traceback.format_exc()

    if n == 1 and not isolate:  # in-process reference: same order, same callbacks
        for j in jobs:
            if gate is not None:
                try:
                    gate(j)
                except Exception:
                    errors[f"{j.key} (gate)"] = traceback.format_exc()
                    break
            try:
                done(j.key, _resolve(j.fn)(**j.kwargs))
            except Exception:
                errors[j.key] = traceback.format_exc()
        if errors:
            raise JobFailed(errors)
        return {k: results[k] for k in keys}

    import multiprocessing as mp

    assert_picklable(jobs)
    ctx = mp.get_context("spawn")
    env = worker_env(n, total_threads, extra_env)
    lim = worker_rss_limit_gb(n, rss_limit_gb)
    tot = total_rss_limit_gb if total_rss_limit_gb else (float(os.environ[ENV_TOTAL_RSS]) if os.environ.get(ENV_TOTAL_RSS) else None)
    pending, running = deque(jobs), {}
    stop_launch = False
    try:
        while running or (pending and not stop_launch):  # a gate refusal stops the launching: the pending jobs are dropped once the running ones finished
            while pending and len(running) < n and not stop_launch:
                job = pending[0]
                if gate is not None:
                    try:
                        gate(job)
                    except Exception:
                        errors[f"{job.key} (gate)"] = traceback.format_exc()
                        stop_launch = True
                        break
                pending.popleft()
                parent_conn, child_conn = ctx.Pipe(duplex=False)
                proc = ctx.Process(target=_worker_main, args=(child_conn, job.key, job.fn, job.kwargs, nice, lim), name=f"csr-worker-{job.key}")
                old = {k: os.environ.get(k) for k in env}
                os.environ.update(env)
                try:
                    proc.start()
                finally:
                    for k, v in old.items():
                        if v is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = v
                child_conn.close()
                running[job.key] = _Run(proc, parent_conn, time.perf_counter())
                log(f"perf_sched: started {job.key} (pid {proc.pid}; {len(running)} running, {len(pending)} waiting; {env['OMP_NUM_THREADS']} threads, RSS limit {lim:.1f} GB)")
            for key, r in list(running.items()):
                msg = None
                try:
                    if r.conn.poll():
                        msg = r.conn.recv()
                    elif not r.proc.is_alive() and not r.conn.poll():
                        msg = ("err", f"worker exited with code {r.proc.exitcode} without a result (code -9: killed by an RSS guard or the OOM killer)")
                except (EOFError, OSError):
                    r.proc.join(timeout=10)
                    msg = ("err", f"worker exited with code {r.proc.exitcode} before sending its result (code -9: killed by an RSS guard or the OOM killer)")
                if msg is None:
                    continue
                r.proc.join(timeout=30)
                del running[key]
                if msg[0] == "ok":
                    log(f"perf_sched: finished {key} in {time.perf_counter() - r.t0:.0f} s")
                    done(key, msg[1])
                else:
                    log(f"perf_sched: FAILED {key} after {time.perf_counter() - r.t0:.0f} s")
                    errors[key] = msg[1]
            if tot is not None and running:
                total = vm_rss_gb() + sum(vm_rss_gb(r.proc.pid) for r in running.values())
                if total > tot:
                    for r in running.values():
                        r.proc.kill()
                    errors["(parent)"] = f"summed RSS {total:.1f} GB > {tot:.1f} GB: every worker killed"
                    running.clear()
                    pending.clear()
                    break
            time.sleep(poll)
    finally:
        for r in running.values():  # interrupted: no orphan workers
            if r.proc.is_alive():
                r.proc.kill()
    if retry_oom and n > 1 and "(parent)" not in errors:
        by_key = {j.key: j for j in jobs}
        for key in [k for k in list(errors) if k in by_key and looks_like_oom(errors[k])]:
            log(f"perf_sched: retrying {key} alone in a fresh worker (first error: {errors[key].strip().splitlines()[-1][:160]})")
            try:
                got = run_jobs([by_key[key]], 1, isolate=True, total_threads=total_threads, rss_limit_gb=rss_limit_gb, nice=nice, retry_oom=False, extra_env=extra_env, log=log, poll=poll)
            except JobFailed as e:
                errors[key] = errors[key] + f"\n--- retry alone also failed:\n{next(iter(e.errors.values()))}"
                continue
            del errors[key]
            done(key, got[key])
    if errors:
        raise JobFailed(errors)
    return {k: results[k] for k in keys}
