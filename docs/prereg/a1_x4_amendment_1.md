# Amendment 1 to the X4 addendum: deferral of section 8, futility rule, run order

**Date: 2026-12-04. Written before any X4 result exists.** No X4 arm has been run on real data, and no val, gap or test origin has been read for X4 at the time of this commit. `docs/prereg/a1_x4_learners.md` (tag `a1-x4-prereg`) is **not edited**; this file amends it by reference. Plan sections 37 and 38.

## (a) Section 8 (gap origin 1256) is DEFERRED, not dropped

Section 8 of the X4 addendum needs a LightGBM Q5 reference at origin 1256, which exists only after a CPU retraining of the locked core. The user has postponed that CPU run until an apple-to-apple comparison is truly needed. Therefore:

- Section 8 stays registered as written (one confirmatory origin, descriptive only), but is **not executed** in this X4 run. It is not recorded as a drop in Deviations and the X4 report states "section 8: deferred".
- Origin 1256 is not read by any X4 stage. The test origins 1264 to 1292 are not read either.
- If it is run later, the choice of the arm and the sha256 of the val scores are committed before the 1256 features are built, as in section 8.

## (b) Futility rule (replaces nothing; adds a stop after P1)

Evaluated **once**, by its own queue stage (`x4_futility`), after both P1 arms (TabM and XGBoost-GPU, Q2 and Q5, seed 17 final fits) are done and scored on val.

- For each P1 arm L in {TabM, XGBoost} and each outcome in {A1, B1, B2}: `c_L = AP_Q5(L) / AP_Q5(LGBM) - 1`, **point estimate, seed 17, val**, with LightGBM Q5 the existing predictions of run `20261129-140148_a1-ladder-s3_96808d5`, on the same rows (same tier; see section 4 of the addendum).
- **Branch STOP**: if **no** P1 arm has `c_L >= 0` on **any** outcome, then RealMLP, TabICLv2, the XGBoost variants and the remaining X1 stages (SASRec, hybrid, GRU-L) are **skipped**. The ensemble of the arms that exist is still run (it is cheap), then the X4 report is written, then the queue stops.
- **Branch CONTINUE**: otherwise the arms run in the prereg order, and the remaining X1 stages (SASRec, hybrid, GRU-L) run last.
- The existing early-stop rule of section 6 (a P1 arm more than 10% below LightGBM on A1 removes the P2/P3 arms of its class) still applies inside branch CONTINUE, and is evaluated by the same stage and written to the same file.
- `r_L = AP_Q5(L) / AP_Q2(L) - 1` is reported for **every arm that ran**, whichever branch is taken.
- The branch taken, with the six `c_L` numbers, is written to `artifacts/x4/futility.json` and copied into the X4 report. The rule uses only point estimates, so it does not depend on the bootstrap gate.
- Families (section 6 of the addendum) are shrunk to the arms that ran; skipped arms are listed with the reason "futility".

## (c) Run order

0. GPU bootstrap validation gate (section 4 of the addendum).
1. TabM (Q2 and Q5 studies, final fits; the X1 Q6 TabM study is part of the remaining X1 and runs last).
2. XGBoost-GPU (Q2 and Q5).
3. Futility check (`x4_futility`).
4. RealMLP.
5. TabICLv2.
6. XGBoost variants.
7. Ensemble.
8. X4 report.
9. Remaining X1 (SASRec, hybrid, GRU-L, Q6 TabM, X1 report), last, only in branch CONTINUE.

Details that are fixed here so that they are not decided after seeing results:

- **Compute rule (user decision):** GPU only. No LightGBM, no CatBoost on any device. CPU steps (parquet, polars, ensemble weights) run with `POLARS_MAX_THREADS=6 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 nice -n 19`.
- **Bootstrap gate failure:** `ALERT_x4.md` is written and **no stage that reports a CI is run** (this includes the X4 report and the bootstrap stage). GPU stages may still save predictions. The addendum's fallback (CPU bootstrap of the core) is **not** taken automatically, because it is CPU work; it needs a user decision.
- **Dependents of a failed stage** are skipped; independent stages continue.
- **T-ECD Full** is not downloaded; the H-Full holdout is deferred until after the X4 results.

## Implementation notes (2026-12-04, still before any X4 result; the runners were smoke-tested on tier S1 without printing or saving a metric)

These fix details that the addendum left open. They were decided while writing the code, not after seeing a score.

1. **Inner-val size.** The tuning objective and the early stopping use the **tier-S2** inner-val rows {1213, 1220} (about 0.54 M rows for A1), not an S3 table; the S3 rows are only used to score val.
2. **Trial 0 and clipping.** Trial 0 is run with the probe configuration exactly (XGBoost: alpha 0 and gamma 0; RealMLP: pytabkit RealMLP_TD_S defaults with batch 1024, i.e. lr 0.04, no weight decay, no dropout, no embeddings, label smoothing 0.1, 3 x 256). Values outside the declared range (alpha 0, gamma 0, wd 0) are recorded in the Optuna history at the nearest bound.
3. **Preprocessing fitted once.** The TabM quantile scaler, the RealMLP median imputation and the k-means standardisation are fitted on the seed-17 train table (train rows only) and reused for seeds 23 and 42.
4. **RealMLP early stopping.** pytabkit stops on the cross-entropy of the inner-val rows (positives plus negatives kept with w = 0.1, the prior of the training rows), patience 10, at most 256 epochs; the AP objective of the studies is the macro AP on the whole inner-val. The final RealMLP model is the inner-train fit; it is **not refit** on the inner-val origins (pytabkit chooses its own epoch). This differs from XGBoost and TabM, which refit.
5. **Variants.** The per-cohort variant splits `naive` against the rest (`aware` and `highintent`); the k-means features use centring at the train median, scaling by the train standard deviation after clipping at the 0.1% and 99.9% quantiles, NaN set to 0. Variants are scored on the same S3 rows; the rank:map and per-cohort scores are not calibrated logits, which does not matter for AP within (target, origin).
6. **TabICL.** The 25% user sample of inner-val is the users with `uhash_v1 < 5` (the lowest quarter of the S2 buckets 0..19). The 7 GPU-hour cap counts the grid, the inner-val scorings of seed 17 (members of the ensemble) and the final scorings; seed 17 is done for every (outcome, feature set) first, seeds 23 and 42 only while the estimated cost fits under the cap (dropped cells are written to `artifacts/x4/tabicl_cap.json`).
7. **Ensemble.** Scores of each member are standardised within origin (a label-free statistic of the scores of the rows being ranked) and combined with the simplex weights chosen on the inner-val scores of the members fitted on inner-train. Members of a cell are the arms that have inner-val and seed-17 val scores for it.
8. **Futility check.** It reads the seed-17 Q5 val scores of TabM and XGBoost; an arm counts only if all three outcomes exist. If neither arm exists the stage fails (branch UNDETERMINED) and its dependents (RealMLP, TabICLv2, variants, remaining X1) are skipped. In branch STOP the "remaining X1" skipped by the queue include the Q6 TabM study of X1 and the X1 report, because they come after X4 in the run order.
9. **GPU bootstrap.** Implemented in `core/eval/gpuboot.py` (float64 cumulative sums, replicates in batches of 16, `torch.Generator(device="cuda")`). Gate seeds: 17 (headline, decides the gate), 23, 42, 101, 202 (reported). The gate was run once during development on the existing LightGBM predictions of the main run (not an X4 arm result) and the queue repeats it as stage s0.
10. **Scorer vs sample.** Bootstrap resamples users within each outcome's rows (as in the core), 1,000 replicates, seed 17.
