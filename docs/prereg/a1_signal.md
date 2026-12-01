# Pre-registration — Article 1 (Signal), DRAFT of 01/12/2026

**Status: draft for reading. Not frozen, not tagged.** Frozen means: this file committed, then the tag `a1-prereg` on that commit, and only then `--split test` can run (the code refuses test and gap origins before the tag). After the test run only a dated entry under "Deviations" may be appended. Everything marked `FILL AT TAG` is a value that exists only at the moment of the tag.

- Commit sha at registration: FILL AT TAG
- Date: FILL AT TAG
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

- **K1:** r (Q2 -> Q5) in cohort `naive`, and the interaction naive minus non-naive, for each outcome: Holm family of 6 tests (3 cohort effects, 3 interactions), same bootstrap and same classification rules.
- Declared a val discovery: it was found by looking at val cohorts, so it does not carry the headline; the primary stays pooled.

## 3. Secondary analyses (reported, never used for the headline)

1. **CatBoost Q2 -> Q5** (robustness of the model family): same protocol, one 170-minute wall budget for the whole tuning stage with the number of trials derived once and equal for all studies. Val: +6.7% / +2.5% / +1.6%; within +-delta_min of LightGBM (gate G2c passed).
2. **Transfer matrix:** 12 cells (add one source domain / leave one source domain out, per target), Holm within target. Val: no cell with a negative effect.
3. **Replication Zvuk -> MegaMarket (E1.8).** Population fixed by hard rule: Zvuk users active in the window with no MegaMarket event of any type before the cutoff, no "present in MegaMarket" information anywhere. R1 (volume of the source) -> R5 (+ listening semantics); origins 96 and 103 (day 0 = 2023-01-15, W = B = 30, H = 14, g = 12 h); LightGBM, 50 trials per arm, seed 17 headline, 1,000 replicates; same classification rules. The T-ECD naive-cohort comparator (Q4 -> Q5, descriptive) is reported next to it. Val (origins 74 and 81): r = +1.2% [-4.0%, +6.9%], inconclusive; the models are near random (AUC 0.52).
4. **E1.5 matched event budget** (subpopulation with coverage reported; N = 20, 50, 100). Val: 8 of 9 cells inconclusive, B2 N = 20 +5.3% [+3.0%, +7.7%], B1 negative in all cells. Descriptive.
5. **Sensitivities (E1.7):** calendars `main_v1`, B30, B90, W90, H28, g48; E-retro estimand. Reported as robustness of the sign and size, not as new tests.
6. **Track M, section 5.**

## 4. Data, label, windows, calendar, features

- Dataset: T-ECD Small (reference and licence in `DATA_LICENSES.md`), manifest `configs/datasets/manifests/tecd_small_full.json`; replication: Zvuk and MegaMarket, manifest `configs/datasets/manifests/sber_trio.json`. Both licences are CC BY-NC-SA 4.0; personal non-commercial use.
- Label: strict, as defined in `docs/protocol/a1_protocol.md` (label hashes in the run manifests); E-dep population (users with an outcome inside the 12 h embargo stay with y = 0) is primary, E-retro is a sensitivity.
- W = 60 d, B = 60 d, H = 14 d, g = 12 h; origins every 7 days. Calendar `main`: train 1150 to 1220, inner-train 1150 to 1192, inner-val {1213, 1220}, val {1235, 1242, 1249}, gap {1256} (not read), test {1264, 1271, 1278, 1285, 1292}. Calendar validated by `core/time/split.validate_calendar`.
- Feature registry hash `29c4d79770c3`; config hash and vocabulary hash recorded in every run manifest (`artifacts/runs/*/manifest.json`; vocabulary `f88dbbc8647f`). Excluded: F_emb (not built), prices.
- Evaluation tier S3 (100% of users: about 4.2 M val rows and 10,087 positives for A1), train tier S2 (20%), negatives kept with w = 0.1.

## 5. Track M: protocol locked in advance, run after the tag (addendum)

Track M does not select the model of Track Q and cannot change the primary. If gate G2d is not known when the tag is made, this section is the pre-registered protocol of an addendum that runs on val first and then once on test after the tag.

- **Arms:** GRU + adoption head over the F_seq tokens (cell of the fixed vocabulary + age bucket, newest 500 events of the same 60-day history slice, left-padded); E1.6b the same with the order of the cell tokens shuffled; E1.11 target-domain events only versus all domains; E1.12 hybrid: LightGBM Q6 + GRU representation with temporal cross-fitting (3 blocks), the in-sample representation as control, and a late fusion of the standardised logits of LightGBM Q6 and the GRU, whose weight (grid 0 to 1, step 0.1) is **chosen on the inner-val origins {1213, 1220}** with the models fitted on inner-train, and then kept fixed when val and test are scored.
- **GRU tuning (locked on 01/12/2026 21:00, plan 27.3, written after the untuned result was seen; see Deviations):** Optuna TPE (seed 17) per outcome, objective = macro AP of the inner-val origins; space lr in [3e-4, 3e-3] (log), hidden in {64, 128, 256}, d_cell in {16, 32, 64}, dropout in [0, 0.3], batch in {512, 1024}, patience 3, max 12 epochs; total tuning budget 3.5 GPU-hours, the same number of trials for the 3 outcomes, derived once from a probe trial of the default configuration (x1.25 safety); the stage asserts that CUDA is available. It runs once. Then 3 seeds are refitted, the hybrid on A1 is recomputed and **G2d is evaluated once**, on the tuned run, with the unchanged rule. Both the untuned and the tuned results are reported.
- **Budget:** subset S4 = the 20% of users of tier S2; 3 seeds (17, 23, 42); at most 4 GPU-hours for the fits and 3.5 GPU-hours for tuning; torch 2.11.0 + cu128 on an RTX 5070 Ti.
- **Gate G2d (on val):** the GRU or the hybrid has `r >= delta_min = 6.4%` against LightGBM Q6, or the cross-domain gain of the sequence family (E1.11) has a different sign from LightGBM's. Otherwise Tier 2 is dropped and the article states "sequence representations were not shown to add value within this budget" (a budget decision, not a general claim).
- **Result on val:** untuned run in `docs/results/trackm_report.md`, tuned run and the official G2d in `docs/results/trackm_tuned_report.md` Both ran on 01 to 02/12: **G2d not passed** on the tuned run (best arm late fusion on A1 +5.2% [-1.6%, +12.8%] against delta_min = 6.4%; the sign of E1.11 equals LightGBM's in all outcomes); untuned run also not passed (+4.3%). Tier 2 (M2e) is dropped.

## 6. Expected precision (written before the test, not a design change)

- T-ECD test has 5 origins against 3 on val. If positives scale accordingly, the half-width of the A1 CI of r is about 3.5 x sqrt(3/5) = 2.7 points (target in plan section 6: 2.5).
- The replication test keeps only origins 96 and 103 (110 + 14 > T_end = 120). The expected half-width is about 5.5 points, so an "inconclusive" classification is the likely outcome.

## 7. What is not done before the tag, and what is not read

- Not read: gap origin 1256, test origins, replication test origins 96 and 103.
- Not part of the claim: the activity-decile analysis, the domain-proximity discussion (too few domain pairs), the CatBoost and LR comparisons beyond robustness.
- The test runs once, after tag `a1-prereg`.

## Deviations
(append dated entries only)

- **01/12/2026, Track M, untuned GRU run.** The first Track M queue (19:56 to 20:52) ran **one default GRU configuration** (hidden 128, d_cell 32, lr 1e-3, dropout 0.1, patience 2, at most 12 epochs) against a LightGBM tuned with 50 trials, which breaks tuning parity (amendment A1); in the same run the late-fusion weight was chosen on val and scored on val, which is optimistic. Result on val, seed 17 (`docs/results/trackm_report.md`): G2d not passed; best arm late fusion on A1 +4.3% [-1.6%, +11.2%]; GRU alone A1 -9.2%, B1 +0.2%, B2 -1.2%; cross-domain gain of the GRU (E1.11) A1 +72.5%, B1 +13.4%, B2 +12.9%, the same sign as LightGBM. Reason for the deviation: the budget of the plan allows tuning and tuning had not been run. The conclusion "sequence representations were not shown to add value" is **not** drawn from this run. It is replaced by the locked tuning protocol of section 5, run once, with the fusion weight chosen on inner-val.
