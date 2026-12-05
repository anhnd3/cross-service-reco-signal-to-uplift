# X1 on val: sequence models, TabM, hybrid and late fusion vs LightGBM Q6 (seed 17, 1000 paired user-cluster replicates, GPU bootstrap)

Trained on tier S2 (train origins), scored on the tier-S3 val rows (same rows and labels as Q6 of the main S3 run (`20261129-140148_a1-ladder-s3_96808d5`), preds `/home/aiden/Workspace/csr-a1-exec/artifacts/runs/20261129-140148_a1-ladder-s3_96808d5/preds.parquet`). r = AP_arm / AP_reference - 1 with the 95% percentile CI of the paired user-cluster bootstrap. The reference is LightGBM Q6 for every arm except the feature-level hybrid, which is read against XGBoost-GPU Q6 of the same stage (same rows, seed and parameters; substitution of 05/12/2026). Reading rule (prereg section 8): *has value* = r >= 6.4% and CI lower bound > 0; Holm over arm x outcome (11 comparisons).

## r vs the reference

| Outcome | arm | AP | reference | r [95% CI] | p Holm | has value | r on the naive cohort | r vs LightGBM Q6 (descriptive) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | LightGBM Q6 | 0.02764 | | reference | | | AP 0.01018 (7785 positives) | |
| A1 | sas_all | 0.02135 | LightGBM Q6 | -22.8% [-26.8%, -18.8%] | 0.011 | no | -18.6% [-24.1%, -14.8%] | -22.8% [-26.8%, -18.8%] |
| A1 | sas_tgt | 0.01487 | LightGBM Q6 | -46.2% [-49.7%, -42.0%] |  | not in the family | -81.5% [-83.4%, -80.1%] | -46.2% [-49.7%, -42.0%] |
| A1 | sas_shuf | 0.02173 | LightGBM Q6 | -21.4% [-25.3%, -17.1%] |  | not in the family | -17.9% [-23.5%, -13.8%] | -21.4% [-25.3%, -17.1%] |
| A1 | tabm | 0.02506 | LightGBM Q6 | -9.3% [-13.4%, -5.1%] | 0.011 | no | -6.6% [-12.9%, -2.8%] | -9.3% [-13.4%, -5.1%] |
| A1 | gru_l | 0.02417 | LightGBM Q6 | -12.6% [-16.7%, -8.2%] | 0.011 | no | -13.2% [-19.4%, -9.3%] | -12.6% [-16.7%, -8.2%] |
| A1 | xgb_q6 | 0.02547 | LightGBM Q6 | -7.9% [-11.6%, -3.8%] |  | not in the family | -8.5% [-14.9%, -4.5%] | -7.9% [-11.6%, -3.8%] |
| A1 | hyb_cf | 0.02532 | XGBoost-GPU Q6 | -0.6% [-2.9%, +2.0%] | 0.676 | no | -0.3% [-1.9%, +2.2%] | -8.4% [-12.1%, -4.4%] |
| A1 | hyb_in | 0.02499 | XGBoost-GPU Q6 | -1.9% [-4.6%, +1.0%] |  | not in the family | -3.3% [-5.8%, -1.1%] | -9.6% [-13.6%, -5.2%] |
| A1 | fusion | 0.02658 | LightGBM Q6 | -3.8% [-6.2%, -1.2%] | 0.011 | no | -7.7% [-11.9%, -5.0%] | -3.8% [-6.2%, -1.2%] |
| B1 | LightGBM Q6 | 0.02042 | | reference | | | AP 0.00472 (3111 positives) | |
| B1 | sas_all | 0.01725 | LightGBM Q6 | -15.5% [-17.6%, -13.4%] | 0.011 | no | -9.2% [-14.0%, -4.8%] | -15.5% [-17.6%, -13.4%] |
| B1 | sas_tgt | 0.01615 | LightGBM Q6 | -20.9% [-23.7%, -18.0%] |  | not in the family | -63.8% [-67.8%, -60.7%] | -20.9% [-23.7%, -18.0%] |
| B1 | sas_shuf | 0.01731 | LightGBM Q6 | -15.2% [-17.5%, -13.1%] |  | not in the family | -8.6% [-13.3%, -4.4%] | -15.2% [-17.5%, -13.1%] |
| B1 | tabm | 0.01860 | LightGBM Q6 | -8.9% [-11.1%, -6.8%] | 0.011 | no | -2.7% [-6.6%, +2.4%] | -8.9% [-11.1%, -6.8%] |
| B1 | gru_l | 0.01616 | LightGBM Q6 | -20.8% [-23.5%, -18.6%] | 0.011 | no | -10.1% [-14.9%, -5.6%] | -20.8% [-23.5%, -18.6%] |
| B2 | LightGBM Q6 | 0.05961 | | reference | | | AP 0.00804 (2403 positives) | |
| B2 | sas_all | 0.05560 | LightGBM Q6 | -6.7% [-7.6%, -5.9%] | 0.011 | no | -10.2% [-15.3%, -3.9%] | -6.7% [-7.6%, -5.9%] |
| B2 | sas_tgt | 0.05022 | LightGBM Q6 | -15.8% [-17.1%, -14.4%] |  | not in the family | -40.6% [-47.4%, -35.9%] | -15.8% [-17.1%, -14.4%] |
| B2 | sas_shuf | 0.05558 | LightGBM Q6 | -6.8% [-7.6%, -5.9%] |  | not in the family | -11.9% [-17.4%, -4.8%] | -6.8% [-7.6%, -5.9%] |
| B2 | tabm | 0.05880 | LightGBM Q6 | -1.4% [-2.1%, -0.6%] | 0.011 | no | -4.9% [-9.7%, +4.3%] | -1.4% [-2.1%, -0.6%] |
| B2 | gru_l | 0.05703 | LightGBM Q6 | -4.3% [-5.2%, -3.4%] | 0.011 | no | -7.3% [-13.2%, +5.0%] | -4.3% [-5.2%, -3.4%] |

## Cross-domain gain (E1.11) and order (E1.6b)

| Outcome | LightGBM Q2 -> Q5 | SASRec target only -> all domains | same, naive cohort (LightGBM / SASRec) | SASRec shuffled -> ordered |
| --- | --- | --- | --- | --- |
| A1 | +7.7% [+3.5%, +11.1%] | +43.6% [+33.6%, +53.4%] | +31.0% [+22.5%, +38.4%] / +340.0% [+315.8%, +374.7%] | -1.8% [-6.6%, +2.7%] |
| B1 | +2.3% [+0.7%, +3.8%] | +6.8% [+3.3%, +10.2%] | +9.3% [+5.3%, +13.5%] / +151.2% [+132.0%, +178.2%] | -0.4% [-2.3%, +1.7%] |
| B2 | +1.7% [+1.0%, +2.5%] | +10.7% [+9.2%, +12.3%] | +16.1% [+4.0%, +24.5%] / +51.1% [+41.8%, +71.6%] | +0.0% [-0.8%, +0.9%] |

The target-only and shuffled arms were tuned for their own inputs (separate Optuna studies), so the differences above are not upper bounds.

## Calibration (val, S3)

| Outcome | arm | ECE (10 equal-mass bins) | slope of y on the logit |
| --- | --- | --- | --- |
| A1 | q6 | 0.01977 | 1.017 |
| A1 | sas_all | 0.01595 | 0.956 |
| A1 | sas_tgt | 0.01842 | 0.930 |
| A1 | sas_shuf | 0.01751 | 0.917 |
| A1 | tabm | 0.01833 | 1.010 |
| A1 | gru_l | 0.02655 | 1.013 |
| A1 | xgb_q6 | 0.01950 | 1.016 |
| A1 | hyb_cf | 0.02094 | 1.019 |
| A1 | hyb_in | 0.01981 | 1.011 |
| A1 | fusion | 0.49057 | 1.107 |
| B1 | q6 | 0.04012 | 0.951 |
| B1 | sas_all | 0.03513 | 0.969 |
| B1 | sas_tgt | 0.03947 | 0.913 |
| B1 | sas_shuf | 0.03580 | 0.911 |
| B1 | tabm | 0.04373 | 0.914 |
| B1 | gru_l | 0.03917 | 0.927 |
| B2 | q6 | 0.13041 | 1.023 |
| B2 | sas_all | 0.11353 | 0.987 |
| B2 | sas_tgt | 0.14224 | 1.122 |
| B2 | sas_shuf | 0.11424 | 0.998 |
| B2 | tabm | 0.13527 | 0.992 |
| B2 | gru_l | 0.13231 | 0.938 |

## AP by seed (val, S3)

| run | seed 17 | seed 23 | seed 42 |
| --- | --- | --- | --- |
| A1 / gru_l / all | 0.02417 | n/a | n/a |
| B1 / gru_l / all | 0.01616 | n/a | n/a |
| B2 / gru_l / all | 0.05703 | n/a | n/a |
| A1 / sasrec / all | 0.02135 | 0.02231 | 0.02292 |
| A1 / sasrec / shuffle | 0.02173 | 0.02149 | 0.02167 |
| A1 / sasrec / target | 0.01487 | 0.01325 | 0.01392 |
| B1 / sasrec / all | 0.01725 | 0.01760 | 0.01721 |
| B1 / sasrec / shuffle | 0.01731 | 0.01768 | 0.01727 |
| B1 / sasrec / target | 0.01615 | 0.01539 | 0.01574 |
| B2 / sasrec / all | 0.05560 | 0.05543 | 0.05532 |
| B2 / sasrec / shuffle | 0.05558 | 0.05528 | 0.05540 |
| B2 / sasrec / target | 0.05022 | 0.05091 | 0.05090 |
| A1 / tabm / all | 0.02506 | 0.02447 | 0.02500 |
| B1 / tabm / all | 0.01860 | 0.01853 | 0.01865 |
| B2 / tabm / all | 0.05880 | 0.05882 | 0.05869 |

## Cost

Official cost = the final fit + refit of each run, one job at a time on the GPU (`concurrent` false). Tuning ran alone on the GPU as well (the queue is serial); its GPU-hours are the tuning cost.

| tuning | trials per study | GPU-h used / budget | cap hit | concurrent |
| --- | --- | --- | --- | --- |
| x1_params_sasrec | 9 (done: A1/all 9, A1/target 7, A1/shuffle 9, B1/all 9, B1/target 8, B1/shuffle 9, B2/all 9, B2/target 9, B2/shuffle 9) | 4.0531 / 4.5 | A1/target, B1/all, B1/target | False |
| x1_params_tabm | 50 (done: A1/all 50, B1/all 50, B2/all 50) | 0.9352 / 3.0 | none | False |

| run | GPU-h (fit + refit) | scoring s | peak GPU GB | concurrent |
| --- | --- | --- | --- | --- |
| gru_l_A1_all_s17 | 0.2743 | 300.3 | 10.66 | False |
| gru_l_B1_all_s17 | 0.1306 | 293.7 | 10.67 | False |
| gru_l_B2_all_s17 | 0.2788 | 234.7 | 10.67 | False |
| hybrid_sasrec_A1_s17 | 0.0827 | 110.2 | None | False |
| sasrec_A1_all_s17 | 0.0328 | 77.9 | 1.64 | False |
| sasrec_A1_all_s23 | 0.0498 | 79.2 | 1.99 | False |
| sasrec_A1_all_s42 | 0.0416 | 81.3 | 1.99 | False |
| sasrec_A1_shuffle_s17 | 0.0934 | 149.5 | 1.64 | False |
| sasrec_A1_shuffle_s23 | 0.0935 | 148.5 | 1.99 | False |
| sasrec_A1_shuffle_s42 | 0.0772 | 149.7 | 1.99 | False |
| sasrec_A1_target_s17 | 0.0364 | 99.5 | 1.64 | False |
| sasrec_A1_target_s23 | 0.0943 | 102.4 | 1.99 | False |
| sasrec_A1_target_s42 | 0.0468 | 104.5 | 1.99 | False |
| sasrec_B1_all_s17 | 0.0576 | 129.9 | 1.64 | False |
| sasrec_B1_all_s23 | 0.089 | 134.8 | 1.99 | False |
| sasrec_B1_all_s42 | 0.0577 | 130.7 | 1.99 | False |
| sasrec_B1_shuffle_s17 | 0.0476 | 126.7 | 1.83 | False |
| sasrec_B1_shuffle_s23 | 0.0981 | 124.6 | 1.99 | False |
| sasrec_B1_shuffle_s42 | 0.0349 | 121.8 | 1.99 | False |
| sasrec_B1_target_s17 | 0.0541 | 136.4 | 1.64 | False |
| sasrec_B1_target_s23 | 0.1128 | 140.3 | 1.99 | False |
| sasrec_B1_target_s42 | 0.04 | 136.9 | 1.99 | False |
| sasrec_B2_all_s17 | 0.0804 | 106.2 | 1.83 | False |
| sasrec_B2_all_s23 | 0.0798 | 103.5 | 1.99 | False |
| sasrec_B2_all_s42 | 0.0512 | 101.4 | 1.99 | False |
| sasrec_B2_shuffle_s17 | 0.0825 | 113.0 | 1.99 | False |
| sasrec_B2_shuffle_s23 | 0.0685 | 115.2 | 1.99 | False |
| sasrec_B2_shuffle_s42 | 0.0968 | 112.1 | 1.99 | False |
| sasrec_B2_target_s17 | 0.1278 | 145.4 | 1.99 | False |
| sasrec_B2_target_s23 | 0.0893 | 147.8 | 1.99 | False |
| sasrec_B2_target_s42 | 0.0693 | 143.7 | 1.99 | False |
| tabm_A1_all_s17 | 0.0086 | 39.7 | 1.49 | False |
| tabm_A1_all_s23 | 0.0047 | 39.8 | 1.49 | False |
| tabm_A1_all_s42 | 0.0078 | 40.4 | 1.49 | False |
| tabm_B1_all_s17 | 0.0196 | 41.6 | 1.49 | False |
| tabm_B1_all_s23 | 0.0111 | 41.7 | 1.49 | False |
| tabm_B1_all_s42 | 0.0161 | 42.2 | 1.49 | False |
| tabm_B2_all_s17 | 0.0178 | 34.5 | 1.49 | False |
| tabm_B2_all_s23 | 0.0141 | 33.8 | 1.49 | False |
| tabm_B2_all_s42 | 0.011 | 33.3 | 1.49 | False |

## Deviations and limitations of X1 (the dated entries of 05/12/2026 in `docs/prereg/a1_signal.md` are the record; summarised here)

1. **X1 is run after X4 by decision of the user (05/12/2026).** The protocol locked on 02/12 is unchanged and no X4 result was used to set an X1 choice. The tuned parameters lost with the worktree on 03/12 were re-derived from scratch with the same spaces, probe trial 0, trial-count rule, budgets (SASRec 4.5 GPU-h, TabM 3 GPU-h) and seed; the numbers of this report are those of this tuning. No budget was raised.
2. **Hybrid on the GPU.** The feature-level hybrid uses XGBoost-GPU (tuned X4 Q5 parameters of the outcome, rounds re-chosen on inner-val) instead of LightGBM, so the row measures the increment of the SASRec representation against XGBoost-GPU Q6, not against LightGBM Q6. The pair XGBoost-GPU Q6 vs LightGBM Q6 is shown for the record in the descriptive column.
3. **Late fusion weight.** The weight (grid 0 to 1, step 0.1) is chosen on inner-val {1213, 1220} with the inner-train models; no LightGBM Q6 fit exists on those origins and none was made, so the base of that choice is the XGBoost-GPU Q6 inner-train model, and the chosen weight is applied to the standardised logits of the existing LightGBM Q6 predictions and of SASRec.
4. **Tuning parity.** SASRec is tuned with the number of trials its cost rule allows (table above), against 50 for XGBoost and TabM in X4; this is a limitation of the comparison, not corrected: the budget was not raised after seeing results.
5. **Scoring in chunks and GPU bootstrap (code only).** The S3 rows are scored in slices of 400,000 rows to stay inside the memory guard; scores do not depend on the slicing. The bootstrap is the GPU reimplementation validated in `artifacts/x4/gate_boot.json` (same point estimates, CI endpoints within 10% of the CPU CI width); its replicates differ from the numpy ones by Monte-Carlo error.
