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
