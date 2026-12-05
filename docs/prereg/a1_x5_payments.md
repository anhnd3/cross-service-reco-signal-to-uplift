# Pre-registration addendum X5 — payments as a source domain (val, then test once)

**Status: registered 2026-12-05, before any X5 result exists.** Frozen means: this file is committed, the annotated tag `a1-x5-prereg` is put on that commit and pushed, and only then can any X5 stage that produces a score or a metric be run (the code refuses `val` and `test` without the tag; `test` additionally refuses unless `docs/results/x5_val_report.md` is committed and unchanged). After the tag only dated entries under "Deviations" may be added. `docs/prereg/a1_signal.md` (tag `a1-prereg`) and the X4 files are **not edited**.

- Parent: `docs/prereg/a1_signal.md` section 8 (extensions: "each extension is run on val first and then once on test"), the X4 addendum and its amendment for the shared tuning and bootstrap protocol. Plan sections 36 to 40.
- X5 cannot change the primary comparison or any claim of the core v1.0. It is a separate question with its own family of three tests.
- Before the tag the only things run were: the **schema probe** of the 7 local payments days (1082 to 1088, Small users; no outcome, label, origin or model; `docs/dataset_cards/tecd_payments_schema.md`) and unit and smoke tests on **synthetic data** (`tests/smoke/test_x5_payments.py`, 14 tests, the runner on the CPU with the GPU hooks patched). **No payments file of days >= 1089 has been downloaded, no block P exists on real data, no AP, AUC or other metric was computed, and no val, gap or test origin was read.**
- Code at registration: commit `5a8a740` (`feat(x5): payments ingestion, feature block and XGBoost-GPU runner`); entry point `python -m csr.modules.adoption.cli_x5` (not registered in `csr.cli`, so the running X1 queue is not affected). The core feature registry is unchanged (storage hash `649ba0f353a1`, asserted by a test).

## 1. Question and contrast

**Does adding the payments block P to Q5 raise AP?** Outcomes as in the core: A1 (retail first order, **primary for X5**), B1 (marketplace clickout), B2 (offers clickout), Holm family of 3.

- **Contrast:** `r = AP(Q5 + P) / AP(Q5) - 1`, macro PR-AUC over (target, origin) weighted by positives, as in the core.
- **Learner: XGBoost, `device="cuda"`, `tree_method="hist"` for both arms** (xgboost 3.4.1, the X4 implementation). This is the user's GPU-only decision (plan 38); **LightGBM and CatBoost are not used or trained** in X5. The core's LightGBM Q5 is therefore not the Q5 of this contrast: both arms are X5's own XGBoost fits. X4 showed that the Q2 to Q5 gain holds for XGBoost (val +10.3% on A1), so the contrast is meaningful for this learner; it is not claimed to equal the LightGBM number.
- **Secondary (same bootstrap, descriptive beyond the Holm family of three):** r in the **naive cohort**; r in the subgroup of rows **with payments** in the 60-day window and, for completeness, **without**; descriptive `Q2 -> Q5 + P` and `Q2 -> Q5` with XGBoost (the X4 tuned Q2 configuration, not tuned again, refitted in X5 so that the test can be scored).
- X5 makes no claim about the meaning of the payment signs, about brands, or about receipts.

## 2. Design (the core design, unchanged)

- Landmarking, H = 14 days, W = B = 60 days, g = 12 h, origins every 7 days, calendar `main`: **train 1150 to 1220** (inner-train 1150 to 1192, inner-val {1213, 1220}), **val {1235, 1242, 1249}**, gap {1256} **not read**, **test {1264, 1271, 1278, 1285, 1292} read once, after the val report is committed**.
- **Rows and tiers as in X4:** train on tier S2 (20% of users, negatives kept with w = 0.1, inner-val whole), score tier S3 (all eligible users). Samples, labels, cohorts, embargo flags and the Q5 feature tables are the existing ones (label hashes A1 `1fd898bce1fe`, B1 `19b56612f05d`, B2 `48c971a25030`; feature registry storage hash `649ba0f353a1`). Block P is joined on `(user_id, origin)`; every sample user must have a P row (asserted).
- **Purge and leakage rule, applied to payments timestamps:** features of origin t use payments with `ts` in `[c - W, c)`, `c = t - g` (`csr.core.features.base.window_events`, the guard of every block), so nothing from the embargo interval `[c, t)` or the outcome window enters; a test checks that events after c never change the block. The top-brand list uses only payments with ts < c of the **first train origin** (1150 - 12 h).
- Users without payments in the window **are kept**; they get zeros for counts and sums, NaN for undefined quantities and `pay__has_pay = 0`.

## 3. Payments data and the exact day range

- Source: Hugging Face `t-tech/T-ECD` (pinned revision `79bcf78cd4699267f561ad3fd51fe7b52af53083`, CC BY-NC-SA 4.0, personal non-commercial use), `dataset/full/payments/events/<day>.pq`. Small has no payments; **100% of Small users are in Full with the same ids**, and Small is a uniform 7.95% sample of Full users.
- **Day range: 1089 to 1291 inclusive, 203 daily files.** The first needed instant is `c - W` of origin 1150 = day 1089.5 (file 1089 holds it); the last is just before `c` of origin 1292 = day 1291.5 (file 1291). The local days 1082 to 1088 (M1a probe) are not used by any feature. The horizon after an origin is not needed (labels come from the existing tables).
- **Ingestion**, one day at a time: download the day file, keep rows of Small user ids (from Small `users.pq`), keep `user_id` (int64), `ts` (microseconds), `brand_id` (uint32, nullable), `price` (float32) and `uhash`; **`transaction_hash` is dropped**; sort by `(uhash, user_id, ts, brand_id, price)`; write `data/interim/payments_small/<day>.parquet`; delete the raw file; append `{rows, users, raw_rows, raw sha256, output sha256, bytes, revision}` to `data/interim/payments_small/manifest.jsonl`. Resumable and idempotent (a day with a manifest line and an intact file is skipped); serial; free disk >= 100 GB is checked before each download; polars with 4 threads and `nice -n 19`; downloads use `huggingface_hub` (anonymous unless `HF_TOKEN` is set), back-off up to 15 minutes and `Retry-After` on rate limits; no personal information is sent.
- **Size and time (estimates, to be replaced by the measured values in the report):** 203 files of about 1.73 GB = **about 351 GB downloaded in total** (never more than one raw file on disk), about 5.5 M Small rows per day, about 15 to 25 GB on disk after filtering; **4 to 7 hours** at the 17 to 28 MB/s measured on the M1a files, plus about 20 s of filtering per day.
- **Hard error on a partial range:** feature building refuses to start unless all 203 days are present (`check_coverage`).

## 4. The payments block P (fixed here from the schema probe)

The schema has no type, MCC or category field (`tecd_payments_schema.md`), so there are no type shares. Block P, version `pay_v1`, for windows k in {7, 30, 60} days (all inside W = 60), **59 columns**, float32:

| Group | Columns |
| --- | --- |
| per window k (12 each, 36) | `pay__n_{k}d` (rows), `pay__n_neg_{k}d`, `pay__n_pos_{k}d`, `pay__sum_neg_{k}d` (sum of the absolute amounts of negative rows), `pay__sum_pos_{k}d`, `pay__net_{k}d` (= sum_pos - sum_neg), `pay__mean_{k}d`, `pay__std_{k}d` (population std of `price`, needs n >= 2), `pay__neg_share_{k}d`, `pay__active_days_{k}d` (distinct file days touched), `pay__n_brands_{k}d` (distinct non-null brands), `pay__brand_share_{k}d` (share of rows with a non-null brand) |
| recency, flag, brand concentration (3) | `pay__recency_h` (hours from the last payment in W to c), `pay__has_pay` (at least one payment in the 60-day window), `pay__top_share_30d` (share of the 30-day rows whose brand is in the top-20 list) |
| top brands (20) | `pay__top00_30d` ... `pay__top19_30d`: row counts in the 30-day window for each of the 20 most frequent non-null brands among Small-user payments with ts < c(1150), ties by the smaller brand id; the list is computed once, stored with its sha256 in `data/processed/a1/payments_topk.json`, and never changed |

- **Missing rule (registered):** a user with no payment in a window gets **0 for the count and sum columns** (`n`, `n_neg`, `n_pos`, `sum_neg`, `sum_pos`, `net`, `active_days`, `n_brands`, the 20 top-brand counts and `has_pay`) and **NaN for ratios, mean, std, brand_share, neg_share, recency and top_share**; XGBoost reads NaN natively. The sign and amount are used symmetrically (no claim that negative means spending).
- Prices are used as released (anonymised, clipped to [-10, 10]); the 0.61% of rows at -10 are not corrected. Amounts across windows are not rescaled.
- **No receipts in the main block.** Receipts (338 GB, partial coverage, item links that sit close to the A1 outcome) are an optional sensitivity, to be registered separately with its own leakage check before any receipts file is downloaded.
- The block lives outside the core registry (`data/processed/a1/<tier>/features/649ba0f353a1/shared/pay_v1/`, with its own `spec.json`); the code refuses to read a block whose spec differs from the registered one.

## 5. Tuning parity, final fits, reference

- **Both arms (Q5 and Q5 + P) are tuned with the same protocol:** Optuna TPE seed 17, objective macro AP over the inner-val origins {1213, 1220}, models fitted on inner-train (1150 to 1192) of the S2 table, search space of X4 (eta, max_depth, min_child_weight, subsample, colsample_bytree, reg_lambda, reg_alpha, gamma, max_bin), **50 trials or 0.5 GPU-hours per study, whichever first**, early stopping by macro AP (checkpoint every 25 rounds, patience 6 checkpoints, at most 2,000 rounds). **Trial 0 of both arms is the X4 tuned XGBoost Q5 configuration of the same outcome** (`artifacts/x4/params/xgb.json`, key `<outcome>/q5`), so the two arms start from the same point and differ only in the data. Six studies (3 outcomes x 2 arms). The Q5 arm is re-tuned (not reused from X4) because the comparison needs the same protocol and the same trial count; X4's Q5 val scores are reported as a consistency check only.
- **Final fits:** seeds **17, 23, 42**, refit on all train origins for the rounds chosen on inner-val; seed 17 is the headline, seeds 23 and 42 are robustness only. **The boosters are saved** (`artifacts/x5/models/*.ubj`), so that the test scores exactly the models that scored val (the X4 runner saved none): no retraining, no refit with val, no tuning with the test.
- The `Q2` arm is the X4 tuned Q2 XGBoost configuration (no new tuning), final-fitted on the same protocol; it exists only for the descriptive `Q2 -> Q5 + P`.
- Every arm scores exactly the same (user, origin) rows with the same labels and payment flags (hard assertion before any comparison).

## 6. Inference and the reading rule

- **GPU bootstrap** (`core/eval/gpuboot.py`; the validation gate passed on 2026-12-04, `artifacts/x4/gate_boot.json`, checked by the queue before the report): **1,000 paired user-cluster replicates, seed 17**, users resampled within each outcome's rows, percentile 95% and 90% CI of r, two-sided bootstrap p floored at 1/1001. **If the gate file is missing or not passed, no CI is reported.**
- **MME = +5%.** Classification exactly as in the core (`a1_signal.md` section 1): effect >= MME established (lower bound >= +5%), improvement with point >= MME, improvement below MME, practical equivalence (the 90% CI inside (-5%, +5%)), negative, inconclusive. A CI that contains 0 does not mean equivalence.
- **Holm over the 3 outcomes** (A1, B1, B2) on the bootstrap p of r.
- **"Payments add value"** needs **r >= +5% and a lower bound of the 95% CI > 0**, for the outcome in question; the headline is the classification of A1 with its CI. **No claim of any kind is stated from a CI that contains 0.** A negative or inconclusive result is published the same way.
- **Which result carries the claim:** the test result (once, section 9). The val result is the design check; if val and test disagree in sign, both are reported and "payments add value" is stated only if the test satisfies the rule.
- **Coverage subgroup:** `r` with payments and without payments (and in the naive cohort) are reported with the same bootstrap as descriptive statements, outside Holm; the subgroup without payments is expected to show r near 0 by construction.
- Also reported: AP by seed, the share of the total gain of the Q5 + P model on the payment columns (descriptive), counts of rows and positives with payments, and cost per stage.

## 7. Expectation, written before any result

No magnitude is registered. The plan's reasoning (plan 40) is that payments are the most transaction-like source in T-ECD and cover 90.7% of the active Small users, so a positive r is plausible; it is equally possible that r is below the MME or that the payments block overlaps what Q5 already carries (volume of activity in other domains). The rule above reads either outcome. The block mixes counts and amounts of brand-level payments, of which 12.3% (retail), 4.3% (marketplace) and 43.7% (offers) are brands that also appear in the Small item catalogues; this is part of the signal under test, not a leak (all of it precedes c).

## 8. Compute, caps and what would change the plan

- **Device:** GPU only for every model, tuning, scoring and bootstrap stage; CPU only for download, filtering and the polars feature build (6 threads, download 4, `nice -n 19`). No stage is run while another timed job is measured (plan 33).
- **GPU cap: 6 GPU-hours in total** (expected 1.5 to 3: six studies of about 0.03 to 0.1 GPU-h each at X4's cost per study, 27 final fits, 9 cells (3 seeds each) scored on val and again on test, each of 1 to 4 M rows, two bootstraps under 0.3 GPU-h each). Per study cap 0.5 GPU-h (section 5). **RAM <= 28 GB per stage** (the queue's summed-RSS limits: ingest 10 GB, features 20 GB, tuning 16 GB, final fits and test 20 GB, reports 12 GB; one retry at 28 GB after an exit 137; no swap). Disk: payments table about 15 to 25 GB; 100 GB free required before each download.
- **What would change the plan (decided now, not after seeing results):**
  1. Ingestion cannot finish (rate limit, disk, network): no feature is built on a partial range, the queue writes `ALERT_x5.md`, and the extension waits; nothing is run on fewer days.
  2. The bootstrap gate is not passed: GPU stages still save predictions, but no CI and no report is produced and the test is not scored until the user decides; the CPU bootstrap fallback is not automatic.
  3. A stage fails: only its dependents are skipped; the val report is never skipped over a failed stage.
  4. Tuning exceeds the GPU cap, or the Q5 + P arm does not fit in 16 GB of VRAM or 20 GB of RAM: the stage stops, the cap is recorded in Deviations, and the plan is not changed silently.
  5. There is **no futility stop**: the test is scored once whatever the val result is (a rule that gates the test on val would make the test a selected result). The classification is read from the test.
- **Run order:** download and filter -> top brands -> block P (train, val) -> tune -> final fits -> val report -> **commit of the val report** -> block P (test) -> test scoring once -> test report. A restart resumes at the first unfinished stage; a test cell with all its scores is never rescored.

## 9. Test discipline

- **No test origin is read before `docs/results/x5_val_report.md` is committed.** The queue commits the report itself (stage `x5_s8_commit_val`, local commit plus one best-effort plain push, never forced), and every test command re-checks that the tag exists, that the report is tracked, and that it is unchanged since its last commit. The block P of the test origins is built only after that.
- The test scores the saved val boosters, once, on the S3 rows of origins 1264 to 1292; **the gap origin 1256 is not used by X5**. No tuning or model choice uses a test result.
- Results: `docs/results/x5_val_report.md` and `docs/results/x5_test_report.md`.

## 10. What X5 does not do

No LightGBM or CatBoost; no receipts; no sequence model on payments tokens (an optional later extension would need its own registration); no change of the core's population, labels, calendar or the locked artifacts (`sha256sum -c docs/prereg/locked_artifacts.sha256` is checked at the start and the end of the queue); no use of Full users outside Small (H-Full is a separate, deferred registration); no claim from a CI that contains 0.

## Deviations
(append dated entries only)

- **05/12/2026, measurement note (no design change).** After the tag, `ingest_day` was run once on the local day 1083 (M1a probe file, outside the registered range 1089 to 1291, output to a scratch directory, nothing kept in `data/`): 69,961,665 raw rows -> 5,564,970 Small rows (equal to the schema probe), 1.16 M users, 64 MB on disk, 2.5 s, peak RSS 1.10 GB. The disk estimate of section 3 (15 to 25 GB for the whole table) is therefore about **13 GB** (203 x 64 MB); the download size and time estimates are unchanged. No metric, label or origin was touched.

- **05/12/2026, amendment 1** (`docs/prereg/a1_x5_amendment_1.md`, tag `a1-x5-amend1`): retail-brand leakage diagnostic, the decision rule for the primary block and the P_noretail sensitivity arm, registered before any X5 result.
