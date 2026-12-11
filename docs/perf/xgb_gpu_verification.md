# XGBoost-GPU speed-up branch: verification against the finished X6 run

Branch `perf-xgb-gpu` (rebased onto `m2b-ladder` ec6b1f7), GPU RTX 5070 Ti (16303 MiB, 1160 MiB in use at idle by the desktop), 6 CPU threads, `nice 19`, RAM tree <= 28 GB.
This is a verification, not new evidence: the saved X6 outputs under `csr-a1-exec/artifacts/x6` were only read; every re-run wrote to `csr-perf/artifacts/perf_eq_*` (not committed). No test split was read: only val
data, val predictions and inner-val trials. Raw reports: `docs/perf/data/*.json` (copies of `perf_equivalence_x6.json`, `vram_peaks.json`). Logs (1 s `nvidia-smi` and process-tree RSS): `artifacts/perf/{gpu,rss,run,time}_*`.

## Commands (one at a time, nothing else on the GPU; run from `csr-perf`, `X="OMP_NUM_THREADS=6 PYTHONPATH=src /home/aiden/Workspace/csr-a1-exec/.venv/bin/python"`)

```
git rebase m2b-ladder
$X -m pytest tests/unit/test_perf_sched.py tests/unit/test_perf_xgb.py -q -s                 # 34 passed (after the fixes below)
$X -m pytest tests/smoke/test_x6_parallel.py tests/smoke/test_x6_synthetic.py tests/smoke/test_x4_synthetic.py tests/unit/test_x4_units.py tests/unit/test_x6_units.py -q   # 51 passed
# 3a sequential, all variants, 2 studies (A1/q2, B1/q2l), 2 cells x 3 seeds (default selection)
artifacts/perf/runlog.sh seq_default $X scripts/perf_equivalence_x6.py --out artifacts/perf_eq_seq --force
# 3b lattice A1 (masks 0,5,31), sequential default vs fast
artifacts/perf/runlog.sh lattice_seq $X scripts/perf_equivalence_x6.py --out artifacts/perf_eq_lat --force --studies "" --fits "" --lattice A1 --variants default,fast_cache
# 4a VRAM peaks, one job of each type alone
artifacts/perf/runlog.sh vram $X scripts/perf_vram_peaks.py
# 4b parallel N=4 vs sequential fast vs default, larger workload: 4 studies, 4 cells x 3 seeds, lattice A1+B1
CSR_WORKER_RSS_GB=12 CSR_GUARD_LIMIT_GB=28 artifacts/perf/runlog.sh par4 $X scripts/perf_equivalence_x6.py --out artifacts/perf_eq_par --force \
  --studies A1/q2,B1/q2l,B1/q2,A1/q2l --fits A1/q2,A1/q2l,B1/q2,B1/q2l --lattice A1,B1 --variants default,fast_cache,fast_cache_par --workers 4
```
`--force` is needed because the idle GPU holds 1160 MiB (> the script's 700 MiB busy threshold); no other process used the GPU or the CPU (checked: no X6 process, GPU 0 % before every run).

## Default path

`git diff m2b-ladder..perf-xgb-gpu` reviewed: with no flag `xgb_fit_es` runs the old code (same `_dm` / `QuantileDMatrix` / `update` / `predict(iteration_range=(0,n))` calls in the same order; the result dict only gains `fast` and `timing` keys, which are
not written to any file unless `CSR_XGB_TIMING` / `--fast` is set); `nthread` is 6 unless `CSR_XGB_NTHREAD` is set (only the scheduler workers set it); `run_x6` / `run_lattice` / `tune_x6` run the old loops (bodies moved into
`_run_cell` / `_lattice_outcome` / `_tune_one` unchanged); `cli_x6` writes the `perf` block into `stage_*.json` only when a switch is on. Empirical check: the `default` variant (flags off) of every run reproduces the saved X6 **byte for byte**:
all 50-trial studies (params, best rounds, trial APs identical, `max |dAP| = 0`), and every re-fitted booster file and val prediction (bytes identical, `max |dlogit| = 0`). The smoke tests (51) pass.

## Equivalence against the saved X6 (val only)

Criteria: tuned params identical; best iteration identical; val macro AP |diff| <= 1e-5 for every arm and outcome; prediction correlation >= 0.99999. Every variant below met all of them.

| run / variant | what | studies: params, best rounds | tuning trial AP max abs diff | fits+lattice: best round | val macro AP max abs diff | min pred. corr. | booster bytes, preds |
|---|---|---|---|---|---|---|---|
| 3a default (flags off) | 2 studies, 6 fits | identical | 0 | identical (6/6) | 0 | 0.9999999999999999 | identical, identical |
| 3a fast_full | same | identical | 0 | identical | 0 | 0.9999999999999999 | identical |
| 3a **fast_cache** (the default of `--fast`) | same | identical | 0 | identical | 0 | 0.9999999999999999 | identical |
| 3a fast_chunk | same | identical | 2.7e-7 (see deviation 1) | identical | 0 | 0.9999999999999999 | identical |
| 3a fast_cache_par (2 workers, ran before the VRAM measurement) | same | identical | 0 | identical | 0 | 0.9999999999999999 | identical |
| 3b lattice A1, default vs fast_cache | masks 0,5,31 (best rounds 250, 300, 325) | n/a | n/a | identical (3/3) | 0 | 0.9999999999999998 | identical |
| 4b default | 4 studies, 12 fits, 6 lattice nodes (A1, B1) | identical | 0 | identical | 0 | 0.9999999999999998 | identical |
| 4b fast_cache (sequential) | same | identical | 0 | identical | 0 | 0.9999999999999998 | identical |
| 4b **fast_cache_par, N = 4** | same | identical | 0 | identical | 0 | 0.9999999999999998 | identical |

The parallel run equals the sequential fast run exactly (both equal the saved X6 byte for byte, so they equal each other).
Best-iteration note: no tolerance of +/-1 check interval was needed anywhere.

## Speed-up (wall seconds, same machine, run alone; the default re-run is the baseline)

| job type | default | fast_cache sequential | speed-up | parallel N=4 | speed-up vs default (vs fast) | saved X6 stage, per unit |
|---|---|---|---|---|---|---|
| tuning, 4 studies x 50 trials (4b) | 249.9 | 138.0 | **1.81x** | 151.4 | 1.65x (0.91x) | `stage_tune_e1` 896 s / 9 studies = 100 s/study; default re-run 62 s/study (the stage includes table loading) |
| tuning, 2 studies (3a) | 123.5 | 67.6 | 1.83x | 75.0 (N=2) | 1.65x | |
| final fits, 4 cells x 3 seeds (4b) | 48.6 | 49.7 | 0.98x | 35.9 | 1.35x (1.38x) | `stage_run_e1` 219.8 s / 9 cells = 24 s/cell; re-run 12 s/cell |
| lattice, 3 nodes x 1 outcome (3b) | 79.6 | 69.2 | 1.15x | n/a | | `stage_lattice` 1788.8 s / 96 nodes = 18.6 s/node; re-run 22-26 s/node (incl. loading the 358-column table) |
| lattice, 3 nodes x 2 outcomes (4b) | 132.2 | 123.9 | 1.07x | 132.6 (2 jobs) | 1.00x | |

Where the tuning gain comes from (sum over the 200 trials of 4b): 192 of 200 DMatrix builds were cache hits (data 4.5 s; the default re-builds both matrices every trial), checkpoint margins are no longer recomputed from tree 0 (eval 15.7 s), training itself is
unchanged (113.7 s). Fits and lattice nodes gain little: the training and the refit dominate and are unchanged. Parallel workers share one GPU that a single XGBoost process already uses (mean GPU utilisation: 32 % sequential fast, 50 % with N=4);
the summed train time of the 200 trials rises from 114 s to 511 s with 4 workers, so tuning does not get faster in parallel; the cell fits do (1.35x, with 1 CPU thread per worker). Parallelism is therefore **not** recommended for tuning on this GPU; `--fast` is.

## VRAM peaks, N and the rule

Measured alone (one process, widest arm `top`, 358 columns, 1 s-or-finer `nvidia-smi` polling; here every 0.2 s so that the 1-2 s trial is not missed; job-size = peak used - 1160 MiB idle):

| job (A1/top) | peak VRAM used | job's own peak | host RSS peak | wall |
|---|---|---|---|---|
| tune trial, tuned params | 2084 MiB | 924 MiB | 5.68 GB | 9.9 s |
| tune trial, worst case of the search space (depth 10, bin 256, subsample 1, colsample 1) | 2854 MiB | **1694 MiB** | 5.68 GB | 9.1 s |
| full fit (3 seeds, refit, scoring of one cell) | 2748 MiB | 1588 MiB | 9.56 GB | 74.9 s |
| lattice node (mask 31, fit + scoring) | 2556 MiB | 1396 MiB | 9.46 GB | 43.3 s |

Rule: N x max_peak + 2 GB <= total VRAM - VRAM used at idle, N capped at 4. total 16303 MiB, idle 1160 MiB, max_peak 1694 MiB (even with the whole 2854 MiB used peak): 4 x 1694 + 2048 = 8824 MiB <= 15143 MiB, so the rule gives
N = 7 -> capped to **N = 4**. Host RAM is a second limit (<= 28 GB per tree): top-arm fit / lattice jobs use 9.5 GB each, so only 2 of them fit (3 x 9.56 = 28.7 GB); the verification workload (arms q2, q2l; 2 lattice jobs) stayed
at **18.9 GB peak summed RSS** with N = 4 (guards: `CSR_GUARD_LIMIT_GB=28` on the whole tree, `CSR_WORKER_RSS_GB=12` per worker). For the real X6-size lattice or the fits of the top arm use N <= 2. Observed in the N=4 run: VRAM max 3736 MiB
(about 640 MiB per small-arm worker), GPU utilisation mean 50 % / max 100 %, RSS tree max 18.9 GB (sequential fast run: 10.3 GB, 32 %, 2572 MiB).

## OOM handling check

Reading `perf_sched` showed that it did **not** do what was asked: a failing job did not stop the others, but it was never retried (the whole run ended with `JobFailed`), and a gate refusal hung the scheduler (see fixes). Fixed in commit "fix(perf): ...": a job that fails
with an out-of-memory-like error (CUDA / host OOM, `bad_alloc`, worker exited without a result) while several workers run fails only that job; the other jobs finish and are merged; after the pool drains the job is retried once, alone, in a fresh process (all threads);
only if that fails too is the run failed. Non-OOM errors are not retried. Tests (`tests/unit/test_perf_sched.py`, simulated CUDA OOM): `test_oom_in_a_worker_fails_only_that_job_which_is_retried_alone`, `test_oom_that_repeats_alone_fails_the_run_but_not_the_other_jobs`,
`test_non_oom_errors_are_not_retried`. A real VRAM OOM was not provoked (16 GB are far from full); the retry path was exercised with the simulated error only. Only tune and fit workers run in parallel; bootstrap / report / test scoring are never scheduled by `perf_sched`.

## Fixes to the perf code (genuine bugs / missing behaviour)

1. `perf_sched.run_jobs` hung forever after a gate refusal (`while pending or running` never ended: the refused job stayed in `pending`). `test_gate_stops_launching_but_lets_running_jobs_finish` hung the first pytest run for > 10 min. Loop now `while running or (pending and not stop_launch)`.
2. No retry of an OOM-failed worker job (see above); added `retry_oom` / `isolate`.
3. Worker cap 3 -> 4 (`perf_sched.MAX_WORKERS`, `perf_xgb.MAX_WORKERS`), tests updated (`clamp_workers(9) == 4`).
4. `scripts/perf_equivalence_x6.py`: prediction correlation added to the checks; `--lattice` takes several outcomes and runs with `--workers`; `--fits` now runs one `run_x6` call (previously one call per cell, so the cells could never run in parallel).
5. New `scripts/perf_vram_peaks.py` (VRAM / RSS of one job of each type).

## Deviations

1. `fast_chunk` (non-default `CSR_XGB_MARGIN=chunk`) failed the script's own internal `1e-9` bound on the per-trial inner-val AP (max 2.7e-7 for A1/q2, 1.0e-7 for B1/q2l), so the script exited 1 in run 3a. Params, best rounds, best trial, boosters,
   predictions and val AP were identical; 2.7e-7 is far inside the 1e-5 required here, and the mode is documented as "tolerance-level equal". The bound was not changed. The default `--fast` mode is `cache` (exact). Use of `chunk` is not recommended.
2. The script's built-in `fast_cache_par` variant (2 workers) ran in 3a before the VRAM peaks were measured (a tune/fit-only workload of 2 jobs at 2 x < 1.7 GB; harmless, informational). The final parallel run (4b) used the measured N.
3. The saved X6 stage times are not directly comparable (they include table loading and 9-96 units); per-unit numbers are given above. The first trial of every study includes CUDA warm-up in all variants.
4. `--force` (idle GPU usage 1160 MiB, see above).
5. VRAM polling at 0.2 s, finer than the requested 1 s; the `gpu_*.csv` logs of the runs are at 1 s. The phase windows of the N=4 run (sequential fast vs parallel) in the GPU / RSS statistics are derived from the wall times of the variants (+-8 s).
6. The OOM retry was verified with a simulated OOM, not a real one.
