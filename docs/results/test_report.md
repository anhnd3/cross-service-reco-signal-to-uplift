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
