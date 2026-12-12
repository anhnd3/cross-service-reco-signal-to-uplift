"""Scheduler (perf_sched) and perf_xgb helpers. Not run in the phase that wrote them: spawns worker processes (the GPU test also needs CUDA).

    uv run pytest tests/unit/test_perf_sched.py -q
"""
import os
import time

import pytest
import torch

from csr.modules.adoption import perf_sched as S
from csr.modules.adoption import perf_xgb as PX

J = "tests.unit.perf_jobs"
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def jobs(n=5, delay=0.0):
    return [S.Job(f"j{i}", f"{J}:square", {"x": i, "delay": delay * (n - i)}) for i in range(n)]  # the first jobs are the slowest: completion order != job order


def strip(res: dict) -> dict:
    return {k: {a: b for a, b in v.items() if a != "pid"} for k, v in res.items()}


def test_parallel_results_equal_sequential_and_come_back_in_job_order():
    seq = S.run_jobs(jobs(), 1)
    par = S.run_jobs(jobs(delay=0.15), 3)
    assert list(par) == list(seq) == [f"j{i}" for i in range(5)] and strip(par) == strip(seq)
    assert len({v["pid"] for v in par.values()}) >= 2 and all(v["pid"] != os.getpid() for v in par.values())  # real worker processes


def test_on_result_is_called_once_per_job():
    seen = []
    S.run_jobs(jobs(delay=0.2), 3, on_result=lambda k, v: seen.append(k))
    assert sorted(seen) == [f"j{i}" for i in range(5)]


def test_tpe_study_in_a_worker_equals_in_process_same_seed():
    js = [S.Job(f"s{s}", f"{J}:study_cpu", {"seed": s, "n_trials": 8}) for s in (17, 23)]
    seq = S.run_jobs(js, 1)
    par = S.run_jobs(js, 2)
    assert seq == par  # same seed -> same TPE sequence, same values, whatever process runs it
    assert seq["s17"]["trials"] != seq["s23"]["trials"]


def test_thread_split_nice_and_session():
    r = S.run_jobs([S.Job("a", f"{J}:env_probe"), S.Job("b", f"{J}:env_probe")], 2, total_threads=6)
    for v in r.values():
        assert v["omp"] == v["xgb"] == v["polars"] == "3" and v["nice"] == 19 and v["ppid"] == os.getpid() and v["sid"] == os.getsid(0)  # same session: run_guarded counts and kills it
    r3 = S.run_jobs([S.Job(f"c{i}", f"{J}:env_probe") for i in range(3)], 3, total_threads=6)
    assert {v["omp"] for v in r3.values()} == {"2"}
    assert S.clamp_workers(9) == 4 and S.clamp_workers(None) == 2 and S.threads_per_worker(2, 6) == 3 and S.threads_per_worker(3, 6) == 2 and S.threads_per_worker(5, 6) == 1


def test_parent_environment_is_restored_after_start():
    before = os.environ.get("OMP_NUM_THREADS")
    S.run_jobs([S.Job("a", f"{J}:env_probe")], 2, total_threads=4)
    assert os.environ.get("OMP_NUM_THREADS") == before


def test_failure_does_not_stop_the_other_jobs_and_is_reported():
    got = []
    js = [S.Job("ok1", f"{J}:square", {"x": 2, "delay": 0.5}), S.Job("bad", f"{J}:fail", {"msg": "boom"}), S.Job("ok2", f"{J}:square", {"x": 3})]
    with pytest.raises(S.JobFailed) as e:
        S.run_jobs(js, 2, on_result=lambda k, v: got.append(k))
    assert set(e.value.errors) == {"bad"} and "boom" in e.value.errors["bad"] and sorted(got) == ["ok1", "ok2"]  # the finished jobs were merged before the error


def test_oom_in_a_worker_fails_only_that_job_which_is_retried_alone(tmp_path):
    """A simulated CUDA OOM while several workers run: the other jobs are merged, the failed one is retried alone in a fresh worker and succeeds; the run does not fail."""
    js = [S.Job("ok1", f"{J}:square", {"x": 2, "delay": 0.5}), S.Job("oom", f"{J}:oom_once", {"marker": str(tmp_path / "m")}), S.Job("ok2", f"{J}:square", {"x": 3})]
    done = []
    got = S.run_jobs(js, 3, on_result=lambda k, v: done.append(k))
    assert list(got) == ["ok1", "oom", "ok2"] and got["oom"]["attempt"] == 2 and sorted(done) == ["ok1", "ok2", "oom"] and done[-1] == "oom"  # the retry ran after the pool had drained
    assert got["ok1"]["sq"] == 4 and got["ok2"]["sq"] == 9


def test_oom_that_repeats_alone_fails_the_run_but_not_the_other_jobs(tmp_path):
    js = [S.Job("ok", f"{J}:square", {"x": 5}), S.Job("oom", f"{J}:oom_always", {})]
    done = []
    with pytest.raises(S.JobFailed) as e:
        S.run_jobs(js, 2, on_result=lambda k, v: done.append(k))
    assert set(e.value.errors) == {"oom"} and "retry alone also failed" in e.value.errors["oom"] and done == ["ok"]


def test_non_oom_errors_are_not_retried(tmp_path):
    with pytest.raises(S.JobFailed) as e:
        S.run_jobs([S.Job("bad", f"{J}:fail", {"msg": "boom"}), S.Job("ok", f"{J}:square", {"x": 1})], 2)
    assert "retry alone" not in e.value.errors["bad"]


def test_gate_stops_launching_but_lets_running_jobs_finish():
    started = []

    def gate(job):
        if job.key == "j2":
            raise RuntimeError("cap reached")
        started.append(job.key)

    done = []
    with pytest.raises(S.JobFailed) as e:
        S.run_jobs(jobs(), 2, gate=gate, on_result=lambda k, v: done.append(k))
    assert started == ["j0", "j1"] and sorted(done) == ["j0", "j1"] and any("cap reached" in v for v in e.value.errors.values())


def test_worker_rss_guard_kills_a_worker_over_its_limit():
    t0 = time.time()
    with pytest.raises(S.JobFailed) as e:
        S.run_jobs([S.Job("hog", f"{J}:hog", {"mb": 600, "hold": 20})], 2, rss_limit_gb=0.3)
    assert time.time() - t0 < 15 and "hog" in e.value.errors and "-9" in e.value.errors["hog"]


def test_parent_total_rss_guard_kills_every_worker():
    t0 = time.time()
    with pytest.raises(S.JobFailed) as e:
        S.run_jobs([S.Job("h1", f"{J}:hog", {"mb": 600, "hold": 20}), S.Job("h2", f"{J}:hog", {"mb": 600, "hold": 20})], 2, rss_limit_gb=50, total_rss_limit_gb=0.8)
    assert time.time() - t0 < 15 and "(parent)" in e.value.errors


def test_rss_limit_defaults(monkeypatch):
    monkeypatch.delenv("CSR_WORKER_RSS_GB", raising=False)
    monkeypatch.delenv("CSR_GUARD_LIMIT_GB", raising=False)
    assert S.worker_rss_limit_gb(2) == 10.0 and S.worker_rss_limit_gb(2, 7.5) == 7.5
    monkeypatch.setenv("CSR_GUARD_LIMIT_GB", "24")
    assert S.worker_rss_limit_gb(3) == 8.0
    monkeypatch.setenv("CSR_WORKER_RSS_GB", "5")
    assert S.worker_rss_limit_gb(3) == 5.0


def test_unpicklable_arguments_are_refused_before_any_worker_starts():
    with pytest.raises(TypeError, match="pickled"):
        S.run_jobs([S.Job("x", f"{J}:square", {"x": lambda: 1})], 2)


@cuda
def test_xgb_studies_in_workers_equal_the_sequential_run_default_and_fast():
    for fast in (False, True):
        js = [S.Job(f"s{s}", f"{J}:study_xgb", {"seed": s, "fast": fast, "n_trials": 5}) for s in (1, 2)]
        seq = S.run_jobs(js, 1)
        par = S.run_jobs(js, 2)
        assert seq == par, f"fast={fast}: parallel != sequential"  # exact: same kernels, same data, same TPE sequence
    # the TPE sequence of the fast path equals the default path's (same parameters suggested, same best rounds; AP to float rounding)
    a = S.run_jobs([S.Job("s", f"{J}:study_xgb", {"seed": 1, "fast": False, "n_trials": 5})], 1)["s"]
    b = S.run_jobs([S.Job("s", f"{J}:study_xgb", {"seed": 1, "fast": True, "n_trials": 5})], 1)["s"]
    assert [t[0] for t in a["trials"]] == [t[0] for t in b["trials"]] and [t[2] for t in a["trials"]] == [t[2] for t in b["trials"]]
    assert [t[1] for t in a["trials"]] == pytest.approx([t[1] for t in b["trials"]], rel=1e-9)


# ------------------------------------------------------------------------------------------------ perf_xgb helpers (no GPU)
def test_dm_cache_is_a_bounded_lru_that_builds_only_on_a_miss():
    c, built = PX.DMCache(max_entries=2), []

    def mk(k):
        def build():
            built.append(k)
            return (k,)
        return build

    assert c.get("a", mk("a")) == (("a",), False) and c.get("a", mk("a")) == (("a",), True) and built == ["a"]
    c.get("b", mk("b"))
    c.get("a", mk("a"))  # a is now the most recent
    c.get("c", mk("c"))  # evicts b (least recently used), before c is built
    assert len(c) == 2 and c.get("a", mk("a"))[1] is True and c.get("b", mk("b"))[1] is False and built == ["a", "b", "c", "b"]
    assert c.stats()["hits"] == 3 and c.stats()["evictions"] >= 2
    c.close()
    assert len(c) == 0


def test_dm_cache_evicts_before_building_so_the_peak_is_bounded():
    alive, peak = [0], [0]

    class Obj:
        def __init__(self):
            alive[0] += 1
            peak[0] = max(peak[0], alive[0])

        def __del__(self):
            alive[0] -= 1

    c = PX.DMCache(max_entries=2)
    for k in "abcdef":
        c.get(k, lambda: Obj())
    assert peak[0] <= 2 and alive[0] == 2
    c.close()
    assert alive[0] == 0  # freed at the end of the study


def test_switches(monkeypatch):
    for k in ("CSR_XGB_FAST", "CSR_XGB_MARGIN", "CSR_XGB_WORKERS", "CSR_XGB_NTHREAD", "CSR_XGB_TIMING"):
        monkeypatch.delenv(k, raising=False)
    assert not PX.fast_enabled() and not PX.timing_enabled() and PX.nthread() == 6 and PX.n_workers() == 1 and PX.margin_mode() == "cache"
    monkeypatch.setenv("CSR_XGB_FAST", "1")
    monkeypatch.setenv("CSR_XGB_WORKERS", "9")
    monkeypatch.setenv("CSR_XGB_NTHREAD", "3")
    assert PX.fast_enabled() and PX.timing_enabled() and PX.n_workers() == 4 and PX.nthread() == 3 and PX.fast_enabled(False) is False and PX.n_workers(2) == 2
    with pytest.raises(ValueError):
        PX.margin_mode("nope")


def test_summarize():
    s = PX.summarize([{"data_s": 1.0, "train_s": 2.0, "eval_s": 0.5, "total_s": 4.0, "n_checks": 3, "dm_hit": False}, {"data_s": 0.0, "train_s": 1.0, "eval_s": 0.5, "total_s": 1.6, "n_checks": 2, "dm_hit": True}, None])
    assert s["data_s"] == 1.0 and s["other_s"] == pytest.approx(0.6) and s["n_fits"] == 2 and s["n_dm_hits"] == 1 and s["n_checks"] == 5
