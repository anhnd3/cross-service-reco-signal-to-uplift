# Overnight queue 30/11/2026 (plan 23.2)

`MODE=real bash scripts/overnight_all.sh`, 20:05 to 22:48 (2 h 43 min). Code commit `59751a4`; every stage ran through `run_guarded` (28 GB) and `/usr/bin/time -v`, one at a time. **No stage failed, no stage was skipped, no retry was needed.** `artifacts/m2b/*.failed`: none.

| Stage | What | Wall | Peak RSS (GB) |
| --- | --- | --- | --- |
| q00_pytest | 144 tests | 0:51 | 1.3 |
| q07_lr | LR, S3, Q2 and Q5 | 14:45 | 20.7 |
| r11_manifest | sha256 of the replication files | 0:03 | 0.0 |
| r14a_interim | Zvuk and MegaMarket to day partitions | 0:29 | 3.2 |
| r14b-c, r13 | index, samples, probe (G-R passed) | about 0:15 | below 1 |
| r14d_features | R1 and R5 features | 0:16 | 5.6 |
| r15_val | R-val, 50 trials x 2 arms, 3 seeds, 1,000 replicates | 1:46 | 0.7 |
| q08a_transfer_tune | 6 transfer arms x 3 outcomes (12 studies), 50 trials | 1:01:19 | 6.1 |
| q08b_transfer_run | S3 seed 17, 8 arms, 1,000 replicates | 31:02 | 16.9 |
| q09a_cb_tune | CatBoost, 6 studies, n_trials 50, budget 170 min | 39:11 | 7.9 |
| q09b_cb_run | CatBoost S3 | 6:37 | 19.2 |
| q01_m2b_report | M2b report | 0:54 | 4.9 |
| q10_m2c_report | M2c report | 6:10 | 8.2 |

## Why it worked this time

* q01 was fixed first (old-schema `metrics.json`, `tests/unit/test_report_m2b.py`).
* A preflight (`MODE=smoke`, S1, 2 trials, 20 replicates, CatBoost 3 min, replication on uhash < 5, written under `artifacts/smoke` through `CSR_SMOKE`) ran every stage once. It found one bug (the verbose line of `run_ladder` read the LightGBM fit also for LR and CatBoost); fixed before the real queue.
* Reports run last.

## Results

* `docs/results/m2b_report.md`: G2b passed.
* `docs/results/m2c_report.md`: G2c passed, LR below LightGBM, transfer matrix, no negative transfer.
* `docs/results/e1_8_replication_val.md`: G-R passed, R-val inconclusive (r = +1.2% [-4.0%, +6.9%]).

## Housekeeping

* `queue_prev_night.log` in `artifacts/m2b` is the log of the 29 to 30 night (killed by hand at the q01 failure).
* The `dirty` suffix of two run names comes from generated, untracked result files, not from modified code.
