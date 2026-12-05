# X1 on test: sequence models, TabM, hybrid and late fusion vs LightGBM Q6 (seed 17, 1000 paired user-cluster replicates, GPU bootstrap)

Trained on tier S2 (train origins), scored on the tier-S3 test rows (same rows and labels as Q6 of the core test run, preds `/home/aiden/Workspace/csr-a1-exec/artifacts/runs/20261203-144104_a1-ladder-s3_90717d3/preds.parquet`). r = AP_arm / AP_reference - 1 with the 95% percentile CI of the paired user-cluster bootstrap. The reference is LightGBM Q6 for every arm except the feature-level hybrid, which is read against XGBoost-GPU Q6 of the same stage (same rows, seed and parameters; substitution of 05/12/2026). Reading rule (prereg section 8): *has value* = r >= 6.4% and CI lower bound > 0; Holm over arm x outcome (11 comparisons).

## r vs the reference

| Outcome | arm | AP | reference | r [95% CI] | p Holm | has value | r on the naive cohort | r vs LightGBM Q6 (descriptive) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | LightGBM Q6 | 0.02545 | | reference | | | AP 0.00816 (10419 positives) | |
| A1 | sas_all | 0.01907 | LightGBM Q6 | -25.1% [-29.5%, -20.7%] | 0.011 | no | -15.8% [-20.5%, -11.1%] | -25.1% [-29.5%, -20.7%] |
| A1 | sas_tgt | 0.01416 | LightGBM Q6 | -44.4% [-47.7%, -39.9%] |  | not in the family | -81.5% [-82.9%, -80.4%] | -44.4% [-47.7%, -39.9%] |
| A1 | sas_shuf | 0.01941 | LightGBM Q6 | -23.7% [-27.8%, -19.7%] |  | not in the family | -11.7% [-15.7%, -7.2%] | -23.7% [-27.8%, -19.7%] |
| A1 | tabm | 0.02325 | LightGBM Q6 | -8.6% [-12.9%, -3.8%] | 0.011 | no | -6.6% [-9.6%, -3.1%] | -8.6% [-12.9%, -3.8%] |
| A1 | gru_l | 0.01861 | LightGBM Q6 | -26.9% [-31.0%, -22.7%] | 0.011 | no | -10.1% [-14.4%, -7.3%] | -26.9% [-31.0%, -22.7%] |
| A1 | xgb_q6 | 0.02234 | LightGBM Q6 | -12.2% [-16.2%, -8.5%] |  | not in the family | -7.6% [-11.4%, -3.4%] | -12.2% [-16.2%, -8.5%] |
| A1 | hyb_cf | 0.02279 | XGBoost-GPU Q6 | +2.0% [-0.2%, +4.4%] | 0.108 | no | +0.4% [-1.9%, +3.6%] | -10.5% [-14.3%, -6.9%] |
| A1 | hyb_in | 0.02204 | XGBoost-GPU Q6 | -1.4% [-3.8%, +1.1%] |  | not in the family | -0.7% [-3.1%, +1.7%] | -13.4% [-17.3%, -9.7%] |
| A1 | fusion | 0.02459 | LightGBM Q6 | -3.4% [-6.3%, +0.1%] | 0.108 | no | -4.3% [-6.8%, -1.1%] | -3.4% [-6.3%, +0.1%] |
| B1 | LightGBM Q6 | 0.02252 | | reference | | | AP 0.00663 (6498 positives) | |
| B1 | sas_all | 0.01962 | LightGBM Q6 | -12.9% [-14.9%, -11.0%] | 0.011 | no | -10.7% [-16.9%, -3.8%] | -12.9% [-14.9%, -11.0%] |
| B1 | sas_tgt | 0.01687 | LightGBM Q6 | -25.1% [-27.2%, -23.1%] |  | not in the family | -67.4% [-71.5%, -64.7%] | -25.1% [-27.2%, -23.1%] |
| B1 | sas_shuf | 0.01893 | LightGBM Q6 | -15.9% [-18.0%, -14.1%] |  | not in the family | -10.4% [-17.7%, -4.0%] | -15.9% [-18.0%, -14.1%] |
| B1 | tabm | 0.02057 | LightGBM Q6 | -8.7% [-10.9%, -6.8%] | 0.011 | no | -4.8% [-12.6%, +1.6%] | -8.7% [-10.9%, -6.8%] |
| B1 | gru_l | 0.01900 | LightGBM Q6 | -15.6% [-17.9%, -13.5%] | 0.011 | no | -10.6% [-18.2%, -1.3%] | -15.6% [-17.9%, -13.5%] |
| B2 | LightGBM Q6 | 0.04074 | | reference | | | AP 0.00634 (3226 positives) | |
| B2 | sas_all | 0.03804 | LightGBM Q6 | -6.6% [-7.6%, -5.7%] | 0.011 | no | -4.9% [-12.4%, +10.3%] | -6.6% [-7.6%, -5.7%] |
| B2 | sas_tgt | 0.03403 | LightGBM Q6 | -16.5% [-17.8%, -15.3%] |  | not in the family | -45.6% [-55.6%, -41.2%] | -16.5% [-17.8%, -15.3%] |
| B2 | sas_shuf | 0.03758 | LightGBM Q6 | -7.8% [-8.8%, -6.8%] |  | not in the family | -0.1% [-10.5%, +12.6%] | -7.8% [-8.8%, -6.8%] |
| B2 | tabm | 0.04022 | LightGBM Q6 | -1.3% [-2.0%, -0.4%] | 0.011 | no | -3.2% [-12.9%, +9.9%] | -1.3% [-2.0%, -0.4%] |
| B2 | gru_l | 0.03863 | LightGBM Q6 | -5.2% [-6.2%, -4.3%] | 0.011 | no | +5.0% [-7.9%, +23.7%] | -5.2% [-6.2%, -4.3%] |

## Cross-domain gain (E1.11) and order (E1.6b)

| Outcome | LightGBM Q2 -> Q5 | SASRec target only -> all domains | same, naive cohort (LightGBM / SASRec) | SASRec shuffled -> ordered |
| --- | --- | --- | --- | --- |
| A1 | +10.5% [+6.5%, +15.0%] | +34.7% [+25.5%, +41.8%] | +40.1% [+34.3%, +46.7%] / +354.0% [+331.4%, +394.4%] | -1.7% [-6.0%, +2.5%] |
| B1 | +2.6% [+1.1%, +3.9%] | +16.2% [+13.3%, +19.1%] | +6.5% [-2.6%, +17.1%] / +173.6% [+156.4%, +209.3%] | +3.6% [+2.1%, +5.4%] |
| B2 | +2.0% [+1.2%, +2.8%] | +11.8% [+10.2%, +13.5%] | +11.8% [-6.3%, +23.7%] / +74.7% [+59.3%, +128.3%] | +1.2% [+0.3%, +2.2%] |

The target-only and shuffled arms were tuned for their own inputs (separate Optuna studies), so the differences above are not upper bounds.

## Calibration (test, S3)

| Outcome | arm | ECE (10 equal-mass bins) | slope of y on the logit |
| --- | --- | --- | --- |
| A1 | q6 | 0.01973 | 1.024 |
| A1 | sas_all | 0.01625 | 0.948 |
| A1 | sas_tgt | 0.01925 | 0.954 |
| A1 | sas_shuf | 0.01709 | 0.967 |
| A1 | tabm | 0.01840 | 1.017 |
| A1 | gru_l | 0.02712 | 1.038 |
| A1 | xgb_q6 | 0.01941 | 1.022 |
| A1 | hyb_cf | 0.01740 | 1.070 |
| A1 | hyb_in | 0.01940 | 0.996 |
| A1 | fusion | 0.49209 | 1.223 |
| B1 | q6 | 0.03906 | 0.946 |
| B1 | sas_all | 0.03524 | 0.957 |
| B1 | sas_tgt | 0.03799 | 0.858 |
| B1 | sas_shuf | 0.03565 | 0.900 |
| B1 | tabm | 0.04313 | 0.907 |
| B1 | gru_l | 0.02818 | 0.808 |
| B2 | q6 | 0.13234 | 0.988 |
| B2 | sas_all | 0.12002 | 1.039 |
| B2 | sas_tgt | 0.11545 | 1.058 |
| B2 | sas_shuf | 0.11749 | 1.037 |
| B2 | tabm | 0.13705 | 0.954 |
| B2 | gru_l | 0.13187 | 0.909 |

## AP by seed (test, S3)

| run | seed 17 | seed 23 | seed 42 |
| --- | --- | --- | --- |
| A1 / gru_l / all | 0.01861 | n/a | n/a |
| B1 / gru_l / all | 0.01900 | n/a | n/a |
| B2 / gru_l / all | 0.03863 | n/a | n/a |
| A1 / sasrec / all | 0.01907 | 0.01921 | 0.02046 |
| A1 / sasrec / shuffle | 0.01941 | n/a | n/a |
| A1 / sasrec / target | 0.01416 | n/a | n/a |
| B1 / sasrec / all | 0.01962 | 0.01954 | 0.01946 |
| B1 / sasrec / shuffle | 0.01893 | n/a | n/a |
| B1 / sasrec / target | 0.01687 | n/a | n/a |
| B2 / sasrec / all | 0.03804 | 0.03693 | 0.03821 |
| B2 / sasrec / shuffle | 0.03758 | n/a | n/a |
| B2 / sasrec / target | 0.03403 | n/a | n/a |
| A1 / tabm / all | 0.02325 | 0.02258 | 0.02341 |
| B1 / tabm / all | 0.02057 | 0.02055 | n/a |
| B2 / tabm / all | 0.04022 | 0.03983 | n/a |

## Cost

Official cost = the final fit + refit of each run, one job at a time on the GPU (`concurrent` false). Tuning ran alone on the GPU as well (the queue is serial); its GPU-hours are the tuning cost.

| tuning | trials per study | GPU-h used / budget | cap hit | concurrent |
| --- | --- | --- | --- | --- |
| x1_params_sasrec | 9 (done: A1/all 9, A1/target 7, A1/shuffle 9, B1/all 9, B1/target 8, B1/shuffle 9, B2/all 9, B2/target 9, B2/shuffle 9) | 4.0531 / 4.5 | A1/target, B1/all, B1/target | False |
| x1_params_tabm | 50 (done: A1/all 50, B1/all 50, B2/all 50) | 0.9352 / 3.0 | none | False |

| run | GPU-h (fit + refit) | scoring s | peak GPU GB | concurrent |
| --- | --- | --- | --- | --- |
| gru_l_A1_all_s17 | 0.3406 | 517.2 | 10.66 | False |
| gru_l_B1_all_s17 | 0.2358 | 500.3 | 10.67 | False |
| gru_l_B2_all_s17 | 0.2776 | 385.7 | 10.67 | False |
| hybrid_sasrec_A1_s17 | 0.0645 | 170.3 | None | False |
| sasrec_A1_all_s17 | 0.0335 | 137.9 | 1.64 | False |
| sasrec_A1_all_s23 | 0.0521 | 140.7 | 1.64 | False |
| sasrec_A1_all_s42 | 0.0329 | 137.2 | 1.64 | False |
| sasrec_A1_shuffle_s17 | 0.0613 | 255.9 | 1.64 | False |
| sasrec_A1_target_s17 | 0.0372 | 174.6 | 1.64 | False |
| sasrec_B1_all_s17 | 0.0588 | 228.2 | 1.64 | False |
| sasrec_B1_all_s23 | 0.0908 | 227.2 | 1.64 | False |
| sasrec_B1_all_s42 | 0.0425 | 225.1 | 1.64 | False |
| sasrec_B1_shuffle_s17 | 0.0479 | 212.4 | 1.83 | False |
| sasrec_B1_target_s17 | 0.0548 | 237.8 | 1.64 | False |
| sasrec_B2_all_s17 | 0.0672 | 176.9 | 1.64 | False |
| sasrec_B2_all_s23 | 0.0667 | 174.5 | 1.64 | False |
| sasrec_B2_all_s42 | 0.0956 | 173.5 | 1.64 | False |
| sasrec_B2_shuffle_s17 | 0.0677 | 189.4 | 1.99 | False |
| sasrec_B2_target_s17 | 0.0886 | 241.2 | 1.99 | False |
| tabm_A1_all_s17 | 0.0086 | 72.0 | 1.49 | False |
| tabm_A1_all_s23 | 0.0047 | 69.9 | 1.49 | False |
| tabm_A1_all_s42 | 0.0077 | 68.8 | 1.49 | False |
| tabm_B1_all_s17 | 0.0195 | 70.9 | 1.49 | False |
| tabm_B1_all_s23 | 0.0112 | 70.1 | 1.49 | False |
| tabm_B2_all_s17 | 0.0177 | 55.4 | 1.49 | False |
| tabm_B2_all_s23 | 0.0138 | 55.7 | 1.49 | False |

## Deviations and limitations of X1 (the dated entries of 05/12/2026 in `docs/prereg/a1_signal.md` are the record; summarised here)

1. **X1 is run after X4 by decision of the user (05/12/2026).** The protocol locked on 02/12 is unchanged and no X4 result was used to set an X1 choice. The tuned parameters lost with the worktree on 03/12 were re-derived from scratch with the same spaces, probe trial 0, trial-count rule, budgets (SASRec 4.5 GPU-h, TabM 3 GPU-h) and seed; the numbers of this report are those of this tuning. No budget was raised.
2. **Hybrid on the GPU.** The feature-level hybrid uses XGBoost-GPU (tuned X4 Q5 parameters of the outcome, rounds re-chosen on inner-val) instead of LightGBM, so the row measures the increment of the SASRec representation against XGBoost-GPU Q6, not against LightGBM Q6. The pair XGBoost-GPU Q6 vs LightGBM Q6 is shown for the record in the descriptive column.
3. **Late fusion weight.** The weight (grid 0 to 1, step 0.1) is chosen on inner-val {1213, 1220} with the inner-train models; no LightGBM Q6 fit exists on those origins and none was made, so the base of that choice is the XGBoost-GPU Q6 inner-train model, and the chosen weight is applied to the standardised logits of the existing LightGBM Q6 predictions and of SASRec.
4. **Tuning parity.** SASRec is tuned with the number of trials its cost rule allows (table above), against 50 for XGBoost and TabM in X4; this is a limitation of the comparison, not corrected: the budget was not raised after seeing results.
5. **Scoring in chunks and GPU bootstrap (code only).** The S3 rows are scored in slices of 400,000 rows to stay inside the memory guard; scores do not depend on the slicing. The bootstrap is the GPU reimplementation validated in `artifacts/x4/gate_boot.json` (same point estimates, CI endpoints within 10% of the CPU CI width); its replicates differ from the numpy ones by Monte-Carlo error.

## Addendum 06/12/2026: TabM seed 42 for B1 and B2

The two cells that the killed stage `x1_t3_tabm` never scored (see the Deviations entry of 06/12/2026 in `docs/prereg/a1_signal.md`, item 3) were scored once on 06/12/2026 (local time, UTC+7; command started 02:29:09, B1 written 02:31:30, B2 written 02:33:13), after the run-id fix (commit `0150e86`). Command: the same `csr adoption x1-tab-run --tier-train S2 --tier-eval S3 --outcomes A1,B1,B2 --split test --out artifacts/m2b/trackm/x1_test` as stage `x1_t3_tabm` of `scripts/queue_x1.sh`, with `--seeds 42` (the seeds 17 and 23 cells all exist) and the unchanged tuned parameters `artifacts/m2b/trackm/x1_params_tabm.json` (sha256 `cea00eab...c676bb`, unchanged), alone on the GPU, `run_guarded` limit 28 GB, nice 19, exit 0, summed-RSS peak 10.19 GB. The A1 seed-42 cell already existed and was skipped ("already done"). The sha256 of all 53 files of `artifacts/m2b/trackm/x1_test/` was recorded before and after: none of the 53 files that existed changed (the seven earlier TabM cells included); the four new files are `tabm_{B1,B2}_all_s42.json` and `preds_tabm_{B1,B2}_all_s42.parquet`. No scored cell was read again or replaced, and nothing in the table of this report above was regenerated.

AP by seed (test, S3), TabM on Q6 features, all domains; the seed 17 and 23 values are those of the table "AP by seed" above:

| run | seed 17 | seed 23 | seed 42 |
| --- | --- | --- | --- |
| A1 / tabm / all | 0.02325 | 0.02258 | 0.02341 |
| B1 / tabm / all | 0.02057 | 0.02055 | **0.02034** |
| B2 / tabm / all | 0.04022 | 0.03983 | **0.03996** |

For orientation only: against the single LightGBM Q6 of the core test run (AP 0.02252 for B1, 0.04074 for B2; seed 17), the point ratios AP_tabm / AP_Q6 - 1 are B1 -8.7%, -8.7% and -9.7% and B2 -1.3%, -2.2% and -1.9% for seeds 17, 23 and 42. These are arithmetic from the reported APs, not bootstrap estimates: no CI was computed for seeds 23 and 42 (the report's bootstrap is seed 17 only), so no reading is stated from them. The seed-42 cells are in the range of the seed 17 and 23 cells and do not change the picture of the table above (TabM below LightGBM Q6 on B1 and B2).

Cost of the two cells: B1 0.0155 GPU-h (fit 35.1 s, refit 20.8 s, scoring 70.5 s), B2 0.0111 GPU-h (fit 24.7 s, refit 15.4 s, scoring 54.4 s), 1.49 GB of GPU memory each, `concurrent` false.
