# Locked test of the core, tier S3, seed 17 (run `20261203-144104_a1-ladder-s3_90717d3`)

Every model was retrained identically on the CPU with the parameters locked at the tag (prereg 2b). r = AP_Q5 / AP_Q2 - 1; paired user-cluster bootstrap, 95% CI; Holm over the 3 outcomes.

## Primary: Q2 -> Q5

| Outcome | rows | positives | AP Q2 | AP Q5 | r [95% CI] | 90% CI | p | p Holm (3) | direction | reading |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 7,275,364 | 13,501 | 0.02342 | 0.02587 | +10.5% [+6.4%, +15.2%] | [+7.0%, +14.6%] | 0.001 | 0.003 | positive | effect >= MME established |
| B1 | 7,030,319 | 33,700 | 0.02197 | 0.02255 | +2.6% [+1.3%, +3.9%] | [+1.5%, +3.7%] | 0.001 | 0.003 | positive | improvement below MME; practically equivalent (90% CI inside +-MME) |
| B2 | 5,427,907 | 68,068 | 0.03987 | 0.04067 | +2.0% [+1.2%, +2.8%] | [+1.3%, +2.7%] | 0.001 | 0.003 | positive | improvement below MME; practically equivalent (90% CI inside +-MME) |

## K1: naive cohort and interaction (own Holm family of 6; the interaction is read by its 95% CI against 0, not against the MME)

| Outcome | naive r [95% CI] | naive positives | p Holm (6) | reading (naive) | interaction naive - non-naive (points) [95% CI] | p Holm (6) | direction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | +40.1% [+34.7%, +46.5%] | 10,419 | 0.005 | effect >= MME established | +36.4 [+28.3, +44.6] | 0.000 | positive |
| B1 | +6.5% [-3.2%, +16.6%] | 6,498 | 0.776 | inconclusive | +4.0 [-5.4, +14.8] | 0.776 | not determined |
| B2 | +11.8% [-7.5%, +23.8%] | 3,226 | 0.776 | inconclusive | +9.8 [-9.3, +21.8] | 0.776 | not determined |

## A2 strata: users first seen before / from day 1196 (descriptive)

| Outcome | stratum | rows | positives | r (Q2 -> Q5) [95% CI] |
| --- | --- | --- | --- | --- |
| A1 | old_users | 6,940,380 | 13,216 | +10.5% [+6.4%, +15.5%] |
| A1 | new_users | 334,984 | 285 | +3.9% [-16.8%, +34.9%] |
| B1 | old_users | 6,706,129 | 32,453 | +2.7% [+1.2%, +3.9%] |
| B1 | new_users | 324,190 | 1,247 | +3.2% [-4.9%, +12.7%] |
| B2 | old_users | 5,131,865 | 65,425 | +2.0% [+1.2%, +2.8%] |
| B2 | new_users | 296,042 | 2,643 | +1.4% [-3.8%, +7.5%] |

## CatBoost Q2 -> Q5 (robustness) (run `20261203-170614_a1-catboost-s3_9f72a55`)

| Outcome | comparison | r [95% CI] | p Holm | reading |
| --- | --- | --- | --- | --- |
| A1 | primary | +5.7% [+1.9%, +9.4%] | 0.001 | improvement, point >= MME (lower bound < MME) |
| B1 | primary | +2.6% [+1.1%, +3.9%] | 0.002 | improvement below MME; practically equivalent (90% CI inside +-MME) |
| B2 | primary | +2.2% [+1.4%, +3.1%] | 0.002 | improvement below MME; practically equivalent (90% CI inside +-MME) |

## Transfer cells (Holm per target as computed in the run) (run `20261203-161721_a1-ladder-s3_9f72a55`)

| Outcome | comparison | r [95% CI] | p Holm | reading |
| --- | --- | --- | --- | --- |
| A1 | primary | +10.5% [+6.4%, +15.2%] | 0.001 | effect >= MME established |
| A1 | transfer_add_marketplace | +3.3% [+0.3%, +6.9%] | 0.076 | improvement below MME |
| A1 | transfer_add_offers | +7.1% [+3.6%, +11.3%] | 0.004 | improvement, point >= MME (lower bound < MME) |
| A1 | transfer_loo_marketplace | -3.0% [-5.8%, -0.1%] | 0.076 | negative |
| A1 | transfer_loo_offers | -6.4% [-9.2%, -3.1%] | 0.004 | negative |
| B1 | primary | +2.6% [+1.3%, +3.9%] | 0.002 | improvement below MME; practically equivalent (90% CI inside +-MME) |
| B1 | transfer_add_retail | +1.1% [-0.0%, +2.2%] | 0.208 | inconclusive; practically equivalent (90% CI inside +-MME) |
| B1 | transfer_add_offers | +1.6% [+0.5%, +2.7%] | 0.008 | improvement below MME; practically equivalent (90% CI inside +-MME) |
| B1 | transfer_loo_retail | -1.0% [-2.0%, +0.1%] | 0.234 | inconclusive; practically equivalent (90% CI inside +-MME) |
| B1 | transfer_loo_offers | -1.5% [-2.5%, -0.4%] | 0.070 | negative; practically equivalent (90% CI inside +-MME) |
| B2 | primary | +2.0% [+1.2%, +2.8%] | 0.002 | improvement below MME; practically equivalent (90% CI inside +-MME) |
| B2 | transfer_add_retail | +0.2% [-0.5%, +0.8%] | 1.000 | inconclusive; practically equivalent (90% CI inside +-MME) |
| B2 | transfer_add_marketplace | +1.9% [+1.0%, +2.7%] | 0.008 | improvement below MME; practically equivalent (90% CI inside +-MME) |
| B2 | transfer_loo_retail | -0.2% [-0.6%, +0.3%] | 1.000 | inconclusive; practically equivalent (90% CI inside +-MME) |
| B2 | transfer_loo_marketplace | -1.8% [-2.5%, -1.1%] | 0.008 | negative; practically equivalent (90% CI inside +-MME) |

## Ladder AP (E-dep)

| Outcome | q1_act | q2_act_tgt | q3_act_tgt_ntv | q4_act_tgt_srcvol | q5_all_tab | q6_all_tab_trans |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | 0.01716 | 0.02342 | 0.02346 | 0.02325 | 0.02587 | 0.02545 |
| B1 | 0.01559 | 0.02197 | 0.02193 | 0.02206 | 0.02255 | 0.02252 |
| B2 | 0.03449 | 0.03987 | 0.04026 | 0.04020 | 0.04067 | 0.04074 |

## Replication Zvuk -> MegaMarket on the locked test (prereg section 3, item 3)

Added after the first version of this report (plan 34.3.1). Source of every number below: the JSON printed in `artifacts/m2b/t10_rep_test.log` (stage `t10_rep_test`, `csr replication test --split test --params artifacts/m2b/sber_params.json`; the same content is in `artifacts/m2b/sber_test.json`). Design as in the prereg: population fixed by the hard rule (Zvuk users active in the window with no MegaMarket event of any type before the cutoff), test origins 96 and 103, W = B = 30, H = 14, g = 12 h, comparison R1 (Zvuk volume) -> R5 (+ Zvuk listening semantics), LightGBM, seed 17 headline, 1,000 paired user-cluster replicates, same classification rules as the core. One outcome (first MegaMarket order), so there is no Holm family.

| Item | Value |
| --- | --- |
| Comparison | R1 (Zvuk volume) -> R5 (+ Zvuk semantics) |
| n / positives | 156,793 / 3,342 |
| AP R1 / R5 | 0.02305 / 0.02395 |
| AP of the Q0 baselines (frequency / recency) | 0.02195 / 0.02256 |
| **r = AP_R5 / AP_R1 - 1** | **+3.9%**, 95% CI [-2.7%, +10.6%], 90% CI [-1.8%, +9.4%], p = 0.28 |
| Delta AP (R5 - R1) | +0.00091, 95% CI [-0.00064, +0.00240] |
| r by seed (17 / 23 / 42) | +3.9% / +5.5% / +6.6% (mean +5.3%, SD 1.3 points); descriptive, the log holds no CI for seeds 23 and 42 |

**Verdict by the prereg rule: inconclusive.** The 95% CI contains 0, so no direction is established, and the 90% CI [-1.8%, +9.4%] is not inside (-5%, +5%), so practical equivalence is not shown either (a CI that contains 0 does not mean equivalence). The replication neither confirms nor refutes the cross-domain gain in this pair; the val result of the same design was also inconclusive (+1.2% [-4.0%, +6.9%], `e1_8_replication_val.md`).

## T-ECD naive-cohort comparator Q4 -> Q5 on the locked test (prereg section 3, item 3; descriptive)

The replication population has no event in the target service before the cutoff, which corresponds to the T-ECD cohort `naive`. The comparable step is therefore Q4 -> Q5 (source semantics added on top of source volume) inside the naive cohort of the main test run `20261203-144104_a1-ladder-s3_90717d3` (the t04 run that completed serially; the aborted directories under `artifacts/runs/_aborted_20261203/` are not used). No model was trained and the test split was not re-run: the scores are the stored `preds.parquet` of that run (models `lightgbm_act_tgt_srcvol` = Q4 and `lightgbm` = Q5), computed with `csr adoption naive-comparator --run 20261203-144104_a1-ladder-s3_90717d3`, CPU paired user-cluster bootstrap, 1,000 replicates, seed 17 (the same code as the val comparator of `e1_8_replication_val.md`; result file `artifacts/m2b/naive_comparator_test.json`, not under git). Check: Q2 -> Q5 inside the naive cohort gives the point estimates of the K1 table above (A1 +40.1%, B1 +6.5%, B2 +11.8%); the CIs differ slightly because the bootstrap resamples only the naive users. On all rows the same code reproduces the primary Q2 -> Q5 (A1 +10.5% [+6.4%, +15.2%]).

| Outcome | naive rows | naive positives | Q4 -> Q5 r [95% CI] | 90% CI | reading (prereg classification) | Q3 -> Q5 r [95% CI] | Q2 -> Q5 r [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 7,123,628 | 10,419 | +37.9% [+32.8%, +44.1%] | [+33.8%, +43.1%] | effect >= MME established | +40.6% [+35.3%, +47.3%] | +40.1% [+34.5%, +46.6%] |
| B1 | 3,070,633 | 6,498 | +6.0% [-1.4%, +17.1%] | [-0.1%, +14.8%] | inconclusive | +7.9% [-2.3%, +17.7%] | +6.5% [-3.4%, +18.1%] |
| B2 | 935,298 | 3,226 | +12.5% [-0.8%, +24.3%] | [+2.1%, +22.2%] | inconclusive | +12.8% [-1.8%, +23.1%] | +11.8% [-6.4%, +24.2%] |

| Outcome | Arm | AP (naive cohort) | AP of a random ranking | AP / random | AUC |
| --- | --- | --- | --- | --- | --- |
| A1 | Q4 | 0.0059 | 0.0015 | 3.91 | 0.768 |
| A1 | Q5 | 0.0082 | 0.0015 | 5.40 | 0.791 |
| B1 | Q4 | 0.0063 | 0.0022 | 2.92 | 0.676 |
| B1 | Q5 | 0.0067 | 0.0022 | 3.09 | 0.679 |
| B2 | Q4 | 0.0056 | 0.0035 | 1.62 | 0.581 |
| B2 | Q5 | 0.0063 | 0.0035 | 1.82 | 0.612 |

Reading next to the replication (descriptive, no test of the difference): in T-ECD the step Q4 -> Q5 is large in the naive cohort for A1 (+37.9% [+32.8%, +44.1%]) and not determined for B1 and B2 (CIs contain 0). The Zvuk -> MegaMarket step R1 -> R5 is +3.9% [-2.7%, +10.6%], inconclusive. The two numbers come from different data, outcomes, windows (W = B = 60 versus 30) and populations, and the replication models are close to random (see the prereg: AUC 0.52 on val), so the replication does not reproduce the A1 naive-cohort size, and it also does not contradict it.
