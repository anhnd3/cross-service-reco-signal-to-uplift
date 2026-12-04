# X4 on val: non-sequential learner classes (seed 17 headline, GPU only)

Prereg: `docs/prereg/a1_x4_learners.md` (tag `a1-x4-prereg`) and `docs/prereg/a1_x4_amendment_1.md`. Val origins 1235, 1242, 1249, tier S3 (all users); training on tier S2. Reference = LightGBM of the main val run `20261129-140148_a1-ladder-s3_96808d5` (no retraining, same rows asserted). 1000 paired user-cluster replicates on the GPU (torch, seed 17); r_L = AP_Q5 / AP_Q2 - 1 (reading 1, robustness of the gain), c_L = AP_Q5(L) / AP_Q5(LGBM) - 1 (reading 2, ceiling). The two readings are never merged; no claim is stated from a CI that contains 0.

## Bootstrap validation gate

Result: **PASS**. CPU reference r = +0.076729 [+0.038658, +0.108985] (width 0.070327); GPU seed 17: point relative difference 2.89e-15, endpoint differences -0.049 / +0.034 CI widths (tolerance 0.1). Spread over 5 GPU seeds: lower endpoint range 0.046 widths, upper 0.012 widths.

## Futility check (amendment 1, b)

Branch taken: **STOP** (no P1 arm has c_L >= 0 on any outcome; best c_L = -0.0176).

| P1 arm | c_L A1 | c_L B1 | c_L B2 |
| --- | --- | --- | --- |
| TabM | -10.37% | -9.96% | -1.76% |
| XGBoost (GPU) | -8.96% | -4.60% | -1.95% |

Run flags: RealMLP False, TabICLv2 False, XGBoost variants False, remaining X1 False; 10%-below early stop on A1: {'tabm_below': True, 'xgb_below': False}.

## Reading 1: r_L (Q2 -> Q5), per arm

Holm family: 9 tests (arm x outcome, arms that ran). `r_L - r_LGBM` is descriptive and outside Holm.

| Outcome | arm | AP Q2 | AP Q5 | r_L [95% CI] | p Holm | r_L - r_LGBM (pp) [CI] | r_L naive cohort |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | LightGBM (locked, main run) | 0.02583 | 0.02781 | +7.7% [+3.5%, +11.1%] | | reference | +31.0% [+22.5%, +38.4%] |
| A1 | TabM | 0.02264 | 0.02493 | +10.1% [+5.6%, +14.1%] | 0.009 | +2.44 [-1.84, +7.06] | +24.3% [+17.6%, +31.5%] |
| A1 | XGBoost (GPU) | 0.02295 | 0.02532 | +10.3% [+6.5%, +14.7%] | 0.009 | +2.66 [-1.06, +7.17] | +29.9% [+23.4%, +38.4%] |
| A1 | Ensemble (z-score weighted) | 0.02264 | 0.02493 | +10.1% [+5.6%, +14.1%] | 0.009 | +2.44 [-1.84, +7.06] | +24.3% [+17.6%, +31.5%] |
| A1 | Ensemble (rank average) | 0.02412 | 0.02580 | +6.9% [+2.5%, +10.9%] | (alternative, not in family) | -0.74 [-4.99, +3.51] | +24.6% [+17.4%, +31.2%] |
| B1 | LightGBM (locked, main run) | 0.02001 | 0.02047 | +2.3% [+0.7%, +3.8%] | | reference | +9.3% [+5.3%, +13.5%] |
| B1 | TabM | 0.01848 | 0.01843 | -0.3% [-2.1%, +1.3%] | 1.000 | -2.54 [-4.65, -0.67] | +6.0% [+1.2%, +15.3%] |
| B1 | XGBoost (GPU) | 0.01930 | 0.01952 | +1.2% [-0.8%, +3.4%] | 0.732 | -1.12 [-3.29, +1.35] | +8.8% [+1.9%, +18.2%] |
| B1 | Ensemble (z-score weighted) | 0.01918 | 0.01919 | +0.1% [-1.7%, +1.8%] | 1.000 | -2.18 [-4.03, -0.20] | +7.3% [+2.3%, +14.4%] |
| B1 | Ensemble (rank average) | 0.01939 | 0.01948 | +0.5% [-1.2%, +2.2%] | (alternative, not in family) | -1.80 [-3.67, +0.34] | +7.8% [+2.3%, +14.2%] |
| B2 | LightGBM (locked, main run) | 0.05840 | 0.05940 | +1.7% [+1.0%, +2.5%] | | reference | +16.1% [+4.0%, +24.5%] |
| B2 | TabM | 0.05764 | 0.05836 | +1.2% [+0.5%, +1.9%] | 0.009 | -0.49 [-1.23, +0.32] | +10.6% [+1.4%, +16.8%] |
| B2 | XGBoost (GPU) | 0.05653 | 0.05824 | +3.0% [+2.1%, +4.1%] | 0.009 | +1.31 [+0.41, +2.30] | +13.7% [-1.4%, +30.7%] |
| B2 | Ensemble (z-score weighted) | 0.05767 | 0.05863 | +1.7% [+0.9%, +2.6%] | 0.009 | -0.06 [-0.84, +0.74] | +5.7% [-9.8%, +22.2%] |
| B2 | Ensemble (rank average) | 0.05764 | 0.05882 | +2.1% [+1.3%, +2.8%] | (alternative, not in family) | +0.33 [-0.40, +1.09] | +4.6% [-9.5%, +21.4%] |

p is floored at 1/1000 before Holm (1000 replicates); 0.009 = floor x 9 (the family size), so a Holm p of 0.009 means "at the floor", not an estimated value.

## Reading 2: c_L = AP_Q5(L) / AP_Q5(LGBM) - 1

Holm family: 9 tests (arm and variant x outcome, those that ran). "Better than LightGBM" needs c_L >= 6.4% and CI lower bound > 0.

| Outcome | arm | AP Q5 | c_L [95% CI] | p Holm | better than LGBM | c_L naive cohort |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | TabM | 0.02493 | -10.4% [-14.4%, -6.2%] | 0.009 | no | -7.0% [-11.5%, -3.0%] |
| A1 | XGBoost (GPU) | 0.02532 | -9.0% [-12.5%, -5.3%] | 0.009 | no | -6.9% [-11.8%, -2.1%] |
| A1 | Ensemble (z-score weighted) | 0.02493 | -10.4% [-14.4%, -6.2%] | 0.009 | no | -7.0% [-11.5%, -3.0%] |
| A1 | Ensemble (rank average) | 0.02580 | -7.3% [-11.1%, -3.6%] | (alternative, not in family) | no | -6.3% [-10.9%, -2.4%] |
| B1 | TabM | 0.01843 | -10.0% [-12.3%, -7.9%] | 0.009 | no | -1.9% [-5.2%, +4.4%] |
| B1 | XGBoost (GPU) | 0.01952 | -4.6% [-6.5%, -2.9%] | 0.009 | no | -3.5% [-7.6%, +3.8%] |
| B1 | Ensemble (z-score weighted) | 0.01919 | -6.2% [-8.2%, -4.4%] | 0.009 | no | -1.5% [-4.6%, +2.3%] |
| B1 | Ensemble (rank average) | 0.01948 | -4.8% [-6.7%, -2.9%] | (alternative, not in family) | no | -1.8% [-4.9%, +1.8%] |
| B2 | TabM | 0.05836 | -1.8% [-2.4%, -1.0%] | 0.009 | no | -7.6% [-12.2%, -0.7%] |
| B2 | XGBoost (GPU) | 0.05824 | -2.0% [-2.6%, -1.2%] | 0.009 | no | -4.8% [-10.2%, +2.2%] |
| B2 | Ensemble (z-score weighted) | 0.05863 | -1.3% [-1.9%, -0.6%] | 0.009 | no | -3.6% [-8.8%, +2.6%] |
| B2 | Ensemble (rank average) | 0.05882 | -1.0% [-1.6%, -0.3%] | (alternative, not in family) | no | -4.0% [-7.8%, +0.3%] |

p is floored at 1/1000 before Holm (1000 replicates); 0.009 = floor x 9 (the family size), so a Holm p of 0.009 means "at the floor", not an estimated value.

## Calibration (val, Q5 scores)

| Outcome | arm | ECE (10 equal-mass bins) | slope of y on the logit |
| --- | --- | --- | --- |
| A1 | xgb | 0.01957 | 1.025 |
| A1 | tabm | 0.02063 | 1.115 |
| A1 | lgbm | 0.01983 | 1.015 |
| B1 | xgb | 0.04021 | 0.947 |
| B1 | tabm | 0.04461 | 0.931 |
| B1 | lgbm | 0.04024 | 0.951 |
| B2 | xgb | 0.13325 | 0.993 |
| B2 | tabm | 0.14556 | 1.014 |
| B2 | lgbm | 0.13048 | 1.018 |

## AP by seed (val, S3; seeds 23 and 42 are compared with the LightGBM seed 17 and are descriptive only)

| arm | feature set | outcome | seed 17 | seed 23 | seed 42 |
| --- | --- | --- | --- | --- | --- |
| tabm | q2 | A1 | 0.02264 | 0.02251 | 0.02257 |
| tabm | q2 | B1 | 0.01848 | 0.01842 | 0.01816 |
| tabm | q2 | B2 | 0.05764 | 0.05783 | 0.05752 |
| tabm | q5 | A1 | 0.02493 | 0.02481 | 0.02364 |
| tabm | q5 | B1 | 0.01843 | 0.01851 | 0.01829 |
| tabm | q5 | B2 | 0.05836 | 0.05798 | 0.05805 |
| xgb | q2 | A1 | 0.02295 | 0.02319 | 0.02307 |
| xgb | q2 | B1 | 0.01930 | 0.01930 | 0.01923 |
| xgb | q2 | B2 | 0.05653 | 0.05690 | 0.05640 |
| xgb | q5 | A1 | 0.02532 | 0.02514 | 0.02567 |
| xgb | q5 | B1 | 0.01952 | 0.01917 | 0.01937 |
| xgb | q5 | B2 | 0.05824 | 0.05817 | 0.05790 |

## Cost

| arm | study | trials done (of 50) | cap 0.5 GPU-h hit | GPU-h | best inner-val AP |
| --- | --- | --- | --- | --- | --- |
| tabm | A1/q2 | 50 | False | 0.1283 | 0.02401 |
| tabm | A1/q5 | 50 | False | 0.3075 | 0.02733 |
| tabm | B1/q2 | 50 | False | 0.2536 | 0.02475 |
| tabm | B1/q5 | 50 | False | 0.3156 | 0.02429 |
| tabm | B2/q2 | 50 | False | 0.1861 | 0.04964 |
| tabm | B2/q5 | 50 | False | 0.3325 | 0.05054 |
| xgb | A1/q2 | 50 | False | 0.0189 | 0.02282 |
| xgb | A1/q5 | 50 | False | 0.033 | 0.02477 |
| xgb | B1/q2 | 50 | False | 0.0227 | 0.02099 |
| xgb | B1/q5 | 50 | False | 0.0271 | 0.02298 |
| xgb | B2/q2 | 50 | False | 0.0162 | 0.04961 |
| xgb | B2/q5 | 50 | False | 0.0253 | 0.05125 |

Scoring rows/s, VRAM peak and mean GPU util are measured once per cell (arm x feature set x outcome): the three seeds are fitted and scored together in one monitored block, so these three columns are shared by seeds 17/23/42 of a cell (rows/s counts rows scored across the three seeds). GPU-h (fit + refit) is per seed.

| run | GPU-h (fit + refit), per seed | scoring rows/s, per cell, shared by seeds | VRAM peak MiB, per cell, shared by seeds | mean GPU util %, per cell, shared by seeds | device |
| --- | --- | --- | --- | --- | --- |
| tabm q2 A1 s17 | 0.0024 | 709002 | 1224.0 | 41.3 | NVIDIA GeForce RTX 5070 Ti |
| tabm q2 A1 s23 | 0.0018 | 709002 | 1224.0 | 41.3 | NVIDIA GeForce RTX 5070 Ti |
| tabm q2 A1 s42 | 0.0023 | 709002 | 1224.0 | 41.3 | NVIDIA GeForce RTX 5070 Ti |
| tabm q2 B1 s17 | 0.008 | 570518 | 1294.0 | 68.0 | NVIDIA GeForce RTX 5070 Ti |
| tabm q2 B1 s23 | 0.0067 | 570518 | 1294.0 | 68.0 | NVIDIA GeForce RTX 5070 Ti |
| tabm q2 B1 s42 | 0.0063 | 570518 | 1294.0 | 68.0 | NVIDIA GeForce RTX 5070 Ti |
| tabm q2 B2 s17 | 0.0062 | 913199 | 2006.0 | 77.0 | NVIDIA GeForce RTX 5070 Ti |
| tabm q2 B2 s23 | 0.0052 | 913199 | 2006.0 | 77.0 | NVIDIA GeForce RTX 5070 Ti |
| tabm q2 B2 s42 | 0.0039 | 913199 | 2006.0 | 77.0 | NVIDIA GeForce RTX 5070 Ti |
| tabm q5 A1 s17 | 0.0071 | 324705 | 1536.0 | 47.1 | NVIDIA GeForce RTX 5070 Ti |
| tabm q5 A1 s23 | 0.0036 | 324705 | 1536.0 | 47.1 | NVIDIA GeForce RTX 5070 Ti |
| tabm q5 A1 s42 | 0.0069 | 324705 | 1536.0 | 47.1 | NVIDIA GeForce RTX 5070 Ti |
| tabm q5 B1 s17 | 0.0192 | 239028 | 2236.0 | 71.2 | NVIDIA GeForce RTX 5070 Ti |
| tabm q5 B1 s23 | 0.0109 | 239028 | 2236.0 | 71.2 | NVIDIA GeForce RTX 5070 Ti |
| tabm q5 B1 s42 | 0.0101 | 239028 | 2236.0 | 71.2 | NVIDIA GeForce RTX 5070 Ti |
| tabm q5 B2 s17 | 0.0171 | 235340 | 2236.0 | 71.9 | NVIDIA GeForce RTX 5070 Ti |
| tabm q5 B2 s23 | 0.0088 | 235340 | 2236.0 | 71.9 | NVIDIA GeForce RTX 5070 Ti |
| tabm q5 B2 s42 | 0.0106 | 235340 | 2236.0 | 71.9 | NVIDIA GeForce RTX 5070 Ti |
| xgb q2 A1 s17 | 0.0008 | 2982945 | 566.0 | 17.5 | NVIDIA GeForce RTX 5070 Ti |
| xgb q2 A1 s23 | 0.0006 | 2982945 | 566.0 | 17.5 | NVIDIA GeForce RTX 5070 Ti |
| xgb q2 A1 s42 | 0.0005 | 2982945 | 566.0 | 17.5 | NVIDIA GeForce RTX 5070 Ti |
| xgb q2 B1 s17 | 0.0008 | 2345409 | 608.0 | 19.4 | NVIDIA GeForce RTX 5070 Ti |
| xgb q2 B1 s23 | 0.0008 | 2345409 | 608.0 | 19.4 | NVIDIA GeForce RTX 5070 Ti |
| xgb q2 B1 s42 | 0.0005 | 2345409 | 608.0 | 19.4 | NVIDIA GeForce RTX 5070 Ti |
| xgb q2 B2 s17 | 0.0005 | 5725552 | 432.0 | 15.3 | NVIDIA GeForce RTX 5070 Ti |
| xgb q2 B2 s23 | 0.0003 | 5725552 | 432.0 | 15.3 | NVIDIA GeForce RTX 5070 Ti |
| xgb q2 B2 s42 | 0.0004 | 5725552 | 432.0 | 15.3 | NVIDIA GeForce RTX 5070 Ti |
| xgb q5 A1 s17 | 0.0012 | 763339 | 864.0 | 30.1 | NVIDIA GeForce RTX 5070 Ti |
| xgb q5 A1 s23 | 0.0013 | 763339 | 864.0 | 30.1 | NVIDIA GeForce RTX 5070 Ti |
| xgb q5 A1 s42 | 0.001 | 763339 | 864.0 | 30.1 | NVIDIA GeForce RTX 5070 Ti |
| xgb q5 B1 s17 | 0.0009 | 1003907 | 862.0 | 24.1 | NVIDIA GeForce RTX 5070 Ti |
| xgb q5 B1 s23 | 0.0008 | 1003907 | 862.0 | 24.1 | NVIDIA GeForce RTX 5070 Ti |
| xgb q5 B1 s42 | 0.0008 | 1003907 | 862.0 | 24.1 | NVIDIA GeForce RTX 5070 Ti |
| xgb q5 B2 s17 | 0.0008 | 994543 | 844.0 | 15.7 | NVIDIA GeForce RTX 5070 Ti |
| xgb q5 B2 s23 | 0.0007 | 994543 | 844.0 | 15.7 | NVIDIA GeForce RTX 5070 Ti |
| xgb q5 B2 s42 | 0.0008 | 994543 | 844.0 | 15.7 | NVIDIA GeForce RTX 5070 Ti |

## Scorer proposed for article 2

Rule: the arm with the largest c_L on A1 that is better than LightGBM (c_L >= 6.4%, CI lower bound > 0). No arm qualifies: **LightGBM Q5 stays the scorer of article 2**.

## Review notes

- (a) The ensemble weights were chosen on the same inner-val origins {1213, 1220} on which the members were tuned. This favours the member that fits inner-val best (on A1 the TabM weight is 1.0 although XGBoost is better on val). Descriptive only; no conclusion depends on it.
- (b) On A1 the z-score ensemble equals TabM, so the Holm families count that test twice (conservative).
- (c) TabM seed spread on A1 Q5 is about 5% (see the AP by seed table); seed 17 is the headline, per the prereg.
- (d) Section 8 (gap origin 1256) is deferred, so X4 has no confirmatory holdout.

## Not run and deferred

- Section 8 (gap origin 1256): **deferred**, not dropped (it needs a CPU LightGBM retraining that the user postponed; amendment 1, a). Origin 1256 and the test origins were not read.
- Arms skipped by the futility rule or the early-stop rule are listed in the futility section above; they are removed from the Holm families.
- Ensemble members exclude LightGBM and CatBoost (no inner-val predictions exist); the GBDT class in the ensemble is XGBoost-GPU.
