# Pre-registration — Article 1 (Signal), DRAFT of 02/12/2026 (revised after plan 28)

**Status: frozen at tag `a1-prereg` (2026-12-03).** Frozen means: this file committed, then the tag `a1-prereg` on that commit, and only then `--split test` can run (the code refuses test and gap origins before the tag). After the test run only a dated entry under "Deviations" may be appended. Everything marked `FILL AT TAG` is a value that exists only at the moment of the tag.

- Commit sha at registration: the commit that the tag `a1-prereg` points to (`git rev-list -n 1 a1-prereg`)
- Date: the date of that tag
- All numbers below that come from val are discovery results; none of them is a test result. The locked test (origins 1264 to 1292) and the gap origin (1256) have not been read.

## 1. Primary comparison (H1a)

- **Question:** does cross-domain behaviour (source-service events: semantics) predict first adoption in a target service beyond activity and target-domain history?
- **Primary comparison:** Q2 (F_act + F_tgt) -> Q5 (F_act + F_tgt + F_src, volume and semantics) on the same model and the same tuning budget; `r = AP_Q5 / AP_Q2 - 1`.
- **Primary model:** LightGBM (CPU), 50 Optuna trials per outcome and arm (train on tier S2, inner-val on tier S3), negatives kept with w = 0.1 in train, early stop on the macro AP of the inner-val origins, refit on all train origins. Not changed after any Track M result.
- **Outcomes (Holm family of 3):** A1 retail first order, B1 marketplace clickout, B2 offers clickout. Seed 17 is the headline; seeds 23 and 42 are robustness only.
- **Metric:** PR-AUC per (target, origin), macro-averaged with weights = number of positives, test origins 1264, 1271, 1278, 1285, 1292.
- **Inference:** paired user-cluster bootstrap, 1,000 replicates; 95% CI of r; Holm over the 3 outcomes.
- **Classification (plan section 6, MME = +5% relative), reported as a statistical direction (95% CI against 0) and a practical reading:**

| Reading | Condition |
| --- | --- |
| Effect >= MME established | lower bound of the 95% CI >= +5% |
| Improvement, point >= MME | lower bound of the 95% CI > 0, point >= +5%, lower bound < +5% |
| Improvement below MME | lower bound of the 95% CI > 0, point < +5% |
| Practical equivalence | the 90% CI lies inside (-5%, +5%); only then "simple is enough" may be said |
| Negative result | upper bound of the 95% CI < 0 |
| Inconclusive | everything else; a CI that contains 0 does not mean equivalence |

- **Headline rule:** the headline is the classification of A1, stated with its CI. A negative or inconclusive primary is published the same way.

## 2. Key secondary K1 (own Holm family, declared as a discovery on val)

On val the A1 gain is concentrated in users with no prior history in the target domain (cohort `naive`: +31.0% [+22.8%, +37.7%], 7,785 of 10,087 positives; non-naive +1.6% [-3.4%, +6.2%]; interaction +29.4 points). B1 and B2 show the same pattern (+9.3% and +16.1% in the naive cohort).

- **K1:** r (Q2 -> Q5) in cohort `naive`, and the interaction naive minus non-naive, for each outcome: Holm family of 6 tests (3 cohort effects, 3 interactions), same bootstrap. The cohort effects use the classification table of section 1. **An interaction is a difference between two r values in percentage points, so the MME of +5% does not apply to it**: it is read only by its 95% CI against 0 (positive, negative, or not determined), with Holm inside the K1 family.
- Declared a val discovery: it was found by looking at val cohorts, so it does not carry the headline; the primary stays pooled.

## 2b. Which model scores the test (plan 28.1, decided 02/12/2026)

- The test is scored with **exactly the models that scored val**: trained on origins 1150 to 1220 with the tuned parameters, the seed, the number of rounds and the early-stopping protocol of the val run. **No refit with the val origins** and no tuning with `--split test`. The refit with val is a declared sensitivity (section 3, item 5).
- **The runs do not store model files** (`artifacts/runs/*` hold the scores only). "The same model" therefore means **retraining identically: same parameters, seed, thread count and device = CPU**. LightGBM and CatBoost are never run on the GPU for the test: their GPU histograms give a different model that was never validated. Track Q, CatBoost, the transfer matrix, the replication and E1.7 run on the CPU. The A3 amendment (bit-identical reruns on the same seed) is the evidence that the retraining reproduces the val model.
- The test is run with `--params` pointing to the files below; any tuning step is refused with `--split test`.

## 3. Secondary analyses (reported, never used for the headline)

1. **CatBoost Q2 -> Q5** (robustness of the model family): same protocol, one 170-minute wall budget for the whole tuning stage with the number of trials derived once and equal for all studies. Val: +6.7% / +2.5% / +1.6%; within +-delta_min of LightGBM (gate G2c passed).
2. **Transfer matrix:** 12 cells (add one source domain / leave one source domain out, per target), Holm within target. Val: no cell with a negative effect.
3. **Replication Zvuk -> MegaMarket (E1.8).** Population fixed by hard rule: Zvuk users active in the window with no MegaMarket event of any type before the cutoff, no "present in MegaMarket" information anywhere. R1 (volume of the source) -> R5 (+ listening semantics); origins 96 and 103 (day 0 = 2023-01-15, W = B = 30, H = 14, g = 12 h); LightGBM, 50 trials per arm, seed 17 headline, 1,000 replicates; same classification rules. The T-ECD naive-cohort comparator (Q4 -> Q5, descriptive) is reported next to it. Val (origins 74 and 81): r = +1.2% [-4.0%, +6.9%], inconclusive; the models are near random (AUC 0.52).
4. **E1.5 matched event budget** (subpopulation with coverage reported; N = 20, 50, 100). Val: 8 of 9 cells inconclusive, B2 N = 20 +5.3% [+3.0%, +7.7%], B1 negative in all cells. Descriptive.
5. **Sensitivities (E1.7):** calendars `main_v1`, B30, B90, W90, H28, g48; E-retro estimand; **refit with the val origins** (train 1150 to 1249, same parameters and number of rounds). Reported as robustness of the sign and size, not as new tests.
6. **Track M, section 5.**
7. **Test stratified by first appearance (amendment A2).** The locked-test result is also reported separately for users with `first_ts < 1196` and `first_ts >= 1196` (from the `first_event` index; no outcome is used). The second group is 2.1 / 3.4 / 4.6 / 5.6 / 6.6% of the eligible population at the test origins 1264 / 1271 / 1278 / 1285 / 1292 and 0% at every train, val and gap origin (`artifacts/m2b/composition_S3.csv`), so the test contains a group that train and val never contained. Descriptive; no test of its own.
8. **Extensions X1 to X3: section 8.**

## 4. Data, label, windows, calendar, features

- Dataset: T-ECD Small (reference and licence in `DATA_LICENSES.md`), manifest `configs/datasets/manifests/tecd_small_full.json`; replication: Zvuk and MegaMarket, manifest `configs/datasets/manifests/sber_trio.json`. Both licences are CC BY-NC-SA 4.0; personal non-commercial use.
- Label: strict, as defined in `docs/protocol/a1_protocol.md` (label hashes in the run manifests); E-dep population (users with an outcome inside the 12 h embargo stay with y = 0) is primary, E-retro is a sensitivity.
- W = 60 d, B = 60 d, H = 14 d, g = 12 h; origins every 7 days. Calendar `main`: train 1150 to 1220, inner-train 1150 to 1192, inner-val {1213, 1220}, val {1235, 1242, 1249}, gap {1256} (not read), test {1264, 1271, 1278, 1285, 1292}. Calendar validated by `core/time/split.validate_calendar`.
- Feature registry hash `29c4d79770c3`; config hash and vocabulary hash recorded in every run manifest (`artifacts/runs/*/manifest.json`; vocabulary `f88dbbc8647f`). Excluded: F_emb (not built), prices.
- Evaluation tier S3 (100% of users: about 4.2 M val rows and 10,087 positives for A1), train tier S2 (20%), negatives kept with w = 0.1.

## 5. Track M: protocol locked in advance, run after the tag (addendum)

Track M does not select the model of Track Q and cannot change the primary. G2d is known at the tag (below). **The tuned GRU and the late fusion on A1 are scored once on the test, for description only** (under 1 GPU-hour); no Tier 2 claim and no claim of any kind is drawn from this test result.

- **Arms:** GRU + adoption head over the F_seq tokens (cell of the fixed vocabulary + age bucket, newest 500 events of the same 60-day history slice, left-padded); E1.6b the same with the order of the cell tokens shuffled; E1.11 target-domain events only versus all domains; E1.12 hybrid: LightGBM Q6 + GRU representation with temporal cross-fitting (3 blocks), the in-sample representation as control, and a late fusion of the standardised logits of LightGBM Q6 and the GRU, whose weight (grid 0 to 1, step 0.1) is **chosen on the inner-val origins {1213, 1220}** with the models fitted on inner-train, and then kept fixed when val and test are scored.
- **GRU tuning (locked on 01/12/2026 21:00, plan 27.3, written after the untuned result was seen; see Deviations):** Optuna TPE (seed 17) per outcome, objective = macro AP of the inner-val origins; space lr in [3e-4, 3e-3] (log), hidden in {64, 128, 256}, d_cell in {16, 32, 64}, dropout in [0, 0.3], batch in {512, 1024}, patience 3, max 12 epochs; total tuning budget 3.5 GPU-hours, the same number of trials for the 3 outcomes, derived once from a probe trial of the default configuration (x1.25 safety); the stage asserts that CUDA is available. It runs once. Then 3 seeds are refitted, the hybrid on A1 is recomputed and **G2d is evaluated once**, on the tuned run, with the unchanged rule. Both the untuned and the tuned results are reported.
- **Budget:** subset S4 = the 20% of users of tier S2; 3 seeds (17, 23, 42); at most 4 GPU-hours for the fits and 3.5 GPU-hours for tuning; torch 2.11.0 + cu128 on an RTX 5070 Ti.
- **Gate G2d (on val):** the GRU or the hybrid has `r >= delta_min = 6.4%` against LightGBM Q6, or the cross-domain gain of the sequence family (E1.11) has a different sign from LightGBM's. Otherwise Tier 2 is dropped and the article states "sequence representations were not shown to add value within this budget" (a budget decision, not a general claim).
- **Result on val:** untuned run in `docs/results/trackm_report.md`, tuned run and the official G2d in `docs/results/trackm_tuned_report.md`. Both ran on 01 to 02/12: **G2d not passed** on the tuned run (best arm late fusion on A1 +5.2% [-1.6%, +12.8%] against delta_min = 6.4%; the sign of E1.11 equals LightGBM's in all outcomes); untuned run also not passed (+4.3%). By the budget rule alone Tier 2 would be dropped; Tier 2 is run anyway as extension X1, by the user's decision before the tag (section 8 and Deviations).

## 6. Expected precision (written before the test, not a design change)

- T-ECD test has 5 origins against 3 on val. If positives scale accordingly, the half-width of the A1 CI of r is about 3.5 x sqrt(3/5) = 2.7 points (target in plan section 6: 2.5).
- The replication test keeps only origins 96 and 103 (110 + 14 > T_end = 120). The expected half-width is about 5.5 points, so an "inconclusive" classification is the likely outcome.

## 7. What is not done before the tag, and what is not read

- Not read: gap origin 1256, test origins, replication test origins 96 and 103.
- Not part of the claim: the activity-decile analysis, the domain-proximity discussion (too few domain pairs), the CatBoost and LR comparisons beyond robustness.
- The test runs once, after tag `a1-prereg`.

## 8. Extensions X1 to X3 (declared before the tag; none can change the primary)

The core (sections 1 to 7) is tagged and tested once without waiting for the extensions. The article is released only with the extensions (v1.1). Each extension is run on val first and then once on test.

**X1, new models (Tier 2), protocol locked.** G2d is a budget rule and the GRU that decided it is a weak proxy: trained on S4 (20% of S2, 2,020 positives on A1 val), one layer, best configuration at the upper edge of the search space (hidden 256), tokens made of the vocabulary cell and an age bucket only. X1 is therefore run although G2d did not pass; this is not rescuing a claim, because the primary does not change.
- Arms (at most 3, the Tier 2 list of the plan): (1) SASRec-style transformer + adoption head; (2) TabM on the Q6 features; (3) hybrid LightGBM Q6 + SASRec representation (temporal cross-fitting, in-sample control) with late fusion whose weight is chosen on inner-val {1213, 1220}. Diagnostic, not an arm: GRU-L (2 layers, hidden 512) to see whether the GRU is limited by capacity.
- Data: train on tier S2 (5 times S4), score on S3, the same rows as LightGBM Q6.
- Tuning: Optuna, the number of trials derived once from a probe, caps proportional to the cost; **each E1.11 (target only) and E1.6b (shuffled) arm is tuned on its own**, which removes the upper-bound caveat. At most 8 GPU-hours per model including tuning; 3 seeds; token arrays memory-mapped; the GPU stream is limited to 10 GB of RAM. The tuning runs share the machine with CPU jobs and are flagged `concurrent = true`; the official cost is measured at the last refit, run alone.
- Reading rule: r against LightGBM Q6, Holm over (arm x outcome); "has value" means `r >= delta_min = 6.4%` **and** a lower bound of the 95% CI above 0. Also reported: r in the naive cohort, E1.11 per family, calibration (ECE, slope), cost (GPU-hours, scoring time).

- **X1 implementation record (written 02/12/2026 22:15, before any X1 result on val; code at the commit of the tag):**
  - SASRec + head: causal transformer over the same F_seq tokens as the GRU (cell + age bucket, newest 500 events, left-padded), bf16 autocast, ff = 2 x d_model. Search space: lr in [3e-4, 3e-3] (log), d_model in {32, 64, 128}, layers in {1, 2, 3}, heads in {2, 4}, dropout in [0, 0.3], batch in {256, 512}; patience 3, at most 12 epochs. Probe configuration (trial 0 of every study): layers 2, d_model 64, heads 2, lr 1e-3, dropout 0.1, batch 512.
  - TabM-mini on Q6 (k = 32 members, per-member input scaling, quantile preprocessing with NaN flags): lr in [3e-4, 3e-3] (log), width in {128, 256, 512}, blocks in {1, 2, 3}, dropout in [0, 0.4], batch in {1024, 2048}; patience 3, at most 20 epochs; probe configuration lr 1e-3, width 256, 2 blocks, dropout 0.1, batch 1024.
  - Studies: SASRec 3 outcomes x 3 variants (all domains, target only, shuffled order) = 9 studies, TabM 3 studies; Optuna TPE (seed 17) on the S2 train rows, early stop and objective on the inner-val origins {1213, 1220}. Number of trials per study = min(50, floor(budget / (studies x mean probe cost x 1.25))), equal for all studies of a model; per-study caps proportional to the probe cost; the number of trials done and a cap hit are reported. Tuning budgets: SASRec 4.5 GPU-h, TabM 3 GPU-h (the final fits of SASRec, estimated at 2.8 GPU-h from the S1 smoke, bring it under the 8 GPU-h per model); the final fits use 3 seeds (17, 23, 42), refit on all S2 train rows for the epoch chosen on inner-val.
  - Hybrid (A1, as in E1.12): LightGBM Q6 with the pilot parameters of the ladder (no tuned Q6 parameters exist; the Q6 reference uses the same), SASRec representation by temporal cross-fitting in 3 blocks, in-sample control, late fusion on standardised logits with the weight chosen on inner-val (grid 0 to 1, step 0.1), seed 17. GRU-L: 2 layers, hidden 512, d_cell 64, lr 1e-3, dropout 0.1, batch 512, untuned, seed 17, all domains, 3 outcomes.
  - Reference for r on val: Q6 of the main S3 run `20261129-140148_a1-ladder-s3_96808d5`; on the test, Q6 of the test run of the core. The Holm family is arm x outcome over SASRec, TabM, hybrid (cross-fitted), late fusion and GRU-L against Q6; the E1.11 and E1.6b arms are reported as differences with their CI and are not in the family.

**X2, where the gain comes from (descriptive, val first, then test).** Grouped importance of LightGBM Q5 (source domain x semantic family x 7/30/60-day window), paired bootstrap, per cohort; TreeSHAP by group per cohort and the SHAP interaction between source semantics and "empty target history"; a model-free bridge table (adoption rate of naive users who touched or did not touch the top source categories, with lift and CI) and its rank correlation with the SHAP ranking; re-ranking analysis (users moved into the top 1% / 5% by Q5 against Q2); recency of source events. These explain the model, not behaviour. Only categories with an event timestamp are used; `category` and `brand` of F_static have no snapshot time and are a sensitivity only.

**X3, other datasets (a separate addendum per dataset, written before its test is read, each with a probe gate).** First candidate: SBOL as the target (CC BY 4.0, `DATA_LICENSES.md`). Before any design the probe must answer what a row is, what `is_sold` means, whether a product can be bought twice and how "first adoption" is defined, and whether the 1,345 features change with `timestamp` (otherwise they are a static snapshot and only a sensitivity). Second candidate: clusters of MegaMarket categories to get several domain pairs (clusters from the co-purchase graph of train only). Nothing about X3 is designed in this document.

## 9. Artifacts locked at the tag

The test uses these files through `--params` (the replication through `--params` of `csr replication test`); their sha256 is part of the registration and is checked by `sha256sum -c docs/prereg/locked_artifacts.sha256` before the test starts. The `artifacts/` directory is not under git, so these hashes, not the files, are what the tag locks; the files are backed up outside the repository.

| File | sha256 |
| --- | --- |
| `artifacts/m2b/tuned_params.json` (LightGBM q2, q5 and the arms of the ladder) | `9c028cee4bb637c5d4af5ec32a447e056b2410595d50e461607e6c768528241d` |
| `artifacts/m2b/tuned_params_m2c.json` (transfer arms) | `3dd129dd7ec7a0e5449e19843f9d93f91ca9adf779e9e7a02b2784e84e72c560` |
| `artifacts/m2b/tuned_params_cb.json` (CatBoost) | `f4005e84b5b5aecf563b8b8ef9b2d699957295649cfe560b68c088653a0b70b7` |
| `artifacts/m2b/trackm_tuned/gru_tuned_params.json` (GRU) | `3f20d914d6bc06503375fc24ae39c331b7fa99dbd8573900e92611c59c93c88b` |
| `artifacts/m2b/sber_params.json` (replication: tuned parameters of R1 and R5, re-derived from the train origins with the seed and trials of R-val; its `tuning` equals the one stored in `sber_val.json`, and `csr replication test --split val` reproduces r = +1.165% bit for bit) | `4f0c09fdb67d7c80e8cc6321e15b24ac3e652c78ccf4afe69e4fc8b04bb5e2fa` |
| `artifacts/m2b/sber_val.json` (the val result of the replication) | `1f5ff765033c1f291a0217e02d5e87e7cb6253f001da638e89380006aaa4ed2e` |

Feature registry hash `29c4d79770c3`, vocabulary hash `f88dbbc8647f`, label hashes A1 `1fd898bce1fe`, B1 `19b56612f05d`, B2 `48c971a25030`. Torch 2.11.0 + cu128 for the GRU.

## Deviations
(append dated entries only)

- **02/12/2026, Tier 2 (X1) is run although G2d did not pass.** Decision of the user before the tag. Reason: the GRU that decided G2d is a weak proxy for the Tier 2 family (S4 only, one layer, best configuration at the edge of the search space, minimal tokens); X1 trains on S2, tunes each arm separately and is read with its own rule (section 8). It does not rescue a claim: the primary is not changed and no claim is drawn from the GRU test score.

- **01/12/2026, Track M, untuned GRU run.** The first Track M queue (19:56 to 20:52) ran **one default GRU configuration** (hidden 128, d_cell 32, lr 1e-3, dropout 0.1, patience 2, at most 12 epochs) against a LightGBM tuned with 50 trials, which breaks tuning parity (amendment A1); in the same run the late-fusion weight was chosen on val and scored on val, which is optimistic. Result on val, seed 17 (`docs/results/trackm_report.md`): G2d not passed; best arm late fusion on A1 +4.3% [-1.6%, +11.2%]; GRU alone A1 -9.2%, B1 +0.2%, B2 -1.2%; cross-domain gain of the GRU (E1.11) A1 +72.5%, B1 +13.4%, B2 +12.9%, the same sign as LightGBM. Reason for the deviation: the budget of the plan allows tuning and tuning had not been run. The conclusion "sequence representations were not shown to add value" is **not** drawn from this run. It is replaced by the locked tuning protocol of section 5, run once, with the fusion weight chosen on inner-val.

- **05/12/2026, execution deviations of the locked test and the follow-up work (facts checked against git and the logs in `artifacts/m2b/` on 05/12/2026; none changes a parameter, a threshold, the primary outcome, the MME, a seed or a locked artifact).**
  1. **First attempt of t04 (core test) was killed; no metric was produced.** On 03/12 the two lanes (CPU and GPU) ran side by side. `t04_main_test` (`run_guarded --limit-gb 26`) started at 21:20 and was killed at 21:29:07 at 26.2 GB summed RSS (limit 26.0 GB, exit 137) while the GPU lane was running Track M (`m02_gru_test`, then `m03_hybrid_test`). The lane then started `t05_transfer_test` (21:29) and the GPU lane `m03_hybrid_test` (21:31); both were stopped at about 21:36 (their logs were renamed `*.killed_20261203` at 21:36:56) and the two lanes were replaced by one serial queue (commit `90717d3`, 21:41). The three run directories of these attempts (`20261203-142012_a1-ladder-s3_1fcde92`, `20261203-142911_a1-ladder-s3_1fcde92`, `20261203-143135_a1-trackm-hybrid_1fcde92`) hold only `config.yaml` and `manifest.json` (no `metrics.json`, no `preds.parquet`) and were moved to `artifacts/runs/_aborted_20261203/`; the logs were kept as `*.killed_20261203`. The test of the core was then run **once, serially, with `--limit-gb 32`** (`20261203-144104_a1-ladder-s3_90717d3`; 6,087 s of ladder time, 1 h 36 min of wall time): summed RSS peak 28.57 GB as polled by `run_guarded` (28.68 GB in the run manifest, 30.07 GB maximum resident set size by `/usr/bin/time`). The single-test-run rule is respected: the killed attempt wrote no metric and printed none (its log holds only column counts, boosting rounds and seconds). Handoff text of 04/12 gives "about 27.9 GB" for this peak; the logs say 28.6 GB, which is the value used here.
  2. **The test runs carry a code sha that is not the tag commit.** The core test run carries `90717d3` and the later test runs with a run directory (transfer, CatBoost, Track M hybrid) carry `9f72a55`, not the tag commit `1fcde92` (`a1-prereg`); the Track M LightGBM reference and GRU runs started before the kill carry `1fcde92`. `git diff --stat 1fcde92 9f72a55` shows queue scripts only: `scripts/lane_lib.sh` (7 lines changed), `scripts/queue_serial.sh` (new, 192 lines), `scripts/queue_serial_cont.sh` (new, 220 lines), `scripts/queue_watch.sh` (new, 18 lines); 4 files, 434 insertions, 3 deletions. `1fcde92..90717d3` is `scripts/lane_lib.sh` and `scripts/queue_serial.sh` only. No file under `src/`, `configs/` or `docs/prereg/` differs between the tag and these runs. The locked-artifact hashes were checked before each stage (`t00_locked_artifacts.log` and the other `*_locked_artifacts.log`: all OK). Run directories whose name ends in `-dirty` (for example the Track M hybrid test run) were started with uncommitted changes in the working tree; the nature of those changes was not recorded.
  3. **`artifacts/m2b/sber_params.json` was lost with the worktree on 03/12 and re-derived** from the train origins with the seed and trials of R-val (as described in section 9). The re-derived file has sha256 `4f0c09fdb67d7c80e8cc6321e15b24ac3e652c78ccf4afe69e4fc8b04bb5e2fa`, equal to the value locked at the tag; the replication test used it.
  4. **X1 (section 8) has no result.** The tuned parameters of X1 were lost with the same worktree. The X1 re-tune (`x1_tune_sasrec`) was started on 04/12 at 04:52 and stopped by hand at about 06:11 during the graceful stop of the queue, at study 3/9 (A1/shuffle, trial 2; about 1.3 GPU-h lost; log kept as `x1_tune_sasrec.log.aborted_20261204`). The remaining X1 (SASRec, hybrid, GRU-L, Q6 TabM) was afterwards skipped by the X4 futility rule (branch STOP, `artifacts/x4/futility.json`, amendment 1 (b) of `a1_x4_amendment_1.md`). No X1 number exists and none is claimed.
  5. **Report gaps filled after the test, nothing left uncomputed.** `docs/results/test_report.md` first lacked the replication result and the T-ECD naive-cohort comparator Q4 -> Q5 (item 3 of section 3). Both were added on 05/12/2026 from existing outputs only: the replication from `artifacts/m2b/t10_rep_test.log` (r = +3.9% [-2.7%, +10.6%], p = 0.28, n = 156,793, 3,342 positives; inconclusive by the rule of section 1) and the comparator from the stored predictions of run `20261203-144104_a1-ladder-s3_90717d3` (`csr adoption naive-comparator`, CPU bootstrap, seed 17, 1,000 replicates; no model trained, the test split not re-run). The Q4 predictions on the test existed, so the comparator is available. The log holds no confidence intervals for the replication seeds 23 and 42, only their point estimates.
