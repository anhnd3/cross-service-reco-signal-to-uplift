# M2b report: LightGBM ladder on val (Track Q)

Branch `m2b-ladder`. **All numbers are on val** (origins 1235 / 1242 / 1249); test and gap were not read. Main run `20261129-140148_a1-ladder-s3_96808d5` (tier S3, seed 17, w = 0.1, tuned parameters, 1000 paired user-cluster bootstrap replicates; r = AP_B / AP_A - 1). MME = +5% and every threshold are unchanged from the plan.

## 1. Ladder (val, E-dep, macro AP over origins weighted by positives)

| Arm | A1 (pos 10087) | B1 (pos 18203) | B2 (pos 59553) |
| --- | --- | --- | --- |
| q0_global_pop | 0.0024 | 0.0044 | 0.0185 |
| q0_frequency | 0.0130 | 0.0114 | 0.0462 |
| q0_recency | 0.0054 | 0.0077 | 0.0325 |
| q0_target_engagement | 0.0093 | 0.0136 | 0.0452 |
| q0_cohort_pop | 0.0042 | 0.0053 | 0.0216 |
| q1_act | 0.0195 | 0.0135 | 0.0521 |
| q2_act_tgt | 0.0258 | 0.0200 | 0.0584 |
| q3_act_tgt_ntv | 0.0258 | 0.0202 | 0.0586 |
| q4_act_tgt_srcvol | 0.0256 | 0.0201 | 0.0586 |
| q5_all_tab | 0.0278 | 0.0205 | 0.0594 |
| q5_src_missing | 0.0236 | 0.0187 | 0.0557 |
| q5_src_perm | 0.0174 | 0.0188 | 0.0533 |
| q6_all_tab_trans | 0.0276 | 0.0204 | 0.0596 |

Q0 rows are the baselines (global popularity = prevalence floor). `q5_src_*` rows are controls (section 4).

### A1: ladder steps

| Step | r | 95% CI | 90% CI | p (Holm, per task) | Direction | Practical meaning |
| --- | --- | --- | --- | --- | --- | --- |
| Q1 -> Q2 (F_tgt) | +32.3% | [+24.8%, +40.4%] | [+26.1%, +38.8%] | 0.008 | positive | effect >= MME established |
| **Q2 -> Q5 (primary)** | +7.7% | [+3.9%, +10.9%] | [+4.4%, +10.5%] | 0.008 | positive | improvement, point >= MME (lower bound < MME) |
| Q2 -> Q3 (ntv: representation only) | -0.3% | [-2.9%, +2.4%] | [-2.5%, +1.9%] | 1.000 | undetermined | inconclusive; practically equivalent (90% CI inside +-MME) |
| Q3 -> Q4 (volume split across sources) | -0.7% | [-3.7%, +2.3%] | [-3.4%, +1.7%] | 1.000 | undetermined | inconclusive; practically equivalent (90% CI inside +-MME) |
| Q4 -> Q5 (source semantics) | +8.8% | [+5.8%, +11.6%] | [+6.2%, +11.2%] | 0.008 | positive | effect >= MME established |
| Q2 -> Q4 (source volume) | -1.0% | [-3.9%, +1.6%] | [-3.4%, +1.2%] | 1.000 | undetermined | inconclusive; practically equivalent (90% CI inside +-MME) |
| Q1 -> Q5 | +42.4% | [+34.7%, +50.4%] | [+35.8%, +49.0%] | 0.008 | positive | effect >= MME established |
| Q5 -> Q6 (F_transition) | -0.6% | [-2.6%, +1.4%] | [-2.4%, +1.1%] | 1.000 | undetermined | inconclusive; practically equivalent (90% CI inside +-MME) |

### B1: ladder steps

| Step | r | 95% CI | 90% CI | p (Holm, per task) | Direction | Practical meaning |
| --- | --- | --- | --- | --- | --- | --- |
| Q1 -> Q2 (F_tgt) | +48.2% | [+43.1%, +54.6%] | [+43.7%, +53.5%] | 0.016 | positive | effect >= MME established |
| **Q2 -> Q5 (primary)** | +2.3% | [+0.7%, +3.8%] | [+0.9%, +3.5%] | 0.020 | positive | improvement below MME; practically equivalent (90% CI inside +-MME) |
| Q2 -> Q3 (ntv: representation only) | +0.7% | [-0.2%, +1.8%] | [-0.1%, +1.6%] | 0.720 | undetermined | inconclusive; practically equivalent (90% CI inside +-MME) |
| Q3 -> Q4 (volume split across sources) | -0.4% | [-1.4%, +0.6%] | [-1.3%, +0.4%] | 1.000 | undetermined | inconclusive; practically equivalent (90% CI inside +-MME) |
| Q4 -> Q5 (source semantics) | +1.9% | [+0.5%, +3.1%] | [+0.8%, +3.0%] | 0.020 | positive | improvement below MME; practically equivalent (90% CI inside +-MME) |
| Q2 -> Q4 (source volume) | +0.3% | [-0.8%, +1.3%] | [-0.6%, +1.2%] | 1.000 | undetermined | inconclusive; practically equivalent (90% CI inside +-MME) |
| Q1 -> Q5 | +51.6% | [+46.5%, +57.7%] | [+47.2%, +56.8%] | 0.016 | positive | effect >= MME established |
| Q5 -> Q6 (F_transition) | -0.2% | [-1.5%, +0.9%] | [-1.3%, +0.7%] | 1.000 | undetermined | inconclusive; practically equivalent (90% CI inside +-MME) |

### B2: ladder steps

| Step | r | 95% CI | 90% CI | p (Holm, per task) | Direction | Practical meaning |
| --- | --- | --- | --- | --- | --- | --- |
| Q1 -> Q2 (F_tgt) | +12.1% | [+11.0%, +13.2%] | [+11.2%, +13.0%] | 0.016 | positive | effect >= MME established |
| **Q2 -> Q5 (primary)** | +1.7% | [+1.0%, +2.4%] | [+1.2%, +2.3%] | 0.016 | positive | improvement below MME; practically equivalent (90% CI inside +-MME) |
| Q2 -> Q3 (ntv: representation only) | +0.4% | [+0.1%, +0.8%] | [+0.1%, +0.7%] | 0.144 | positive | improvement below MME; practically equivalent (90% CI inside +-MME) |
| Q3 -> Q4 (volume split across sources) | +0.0% | [-0.4%, +0.4%] | [-0.3%, +0.3%] | 1.000 | undetermined | inconclusive; practically equivalent (90% CI inside +-MME) |
| Q4 -> Q5 (source semantics) | +1.3% | [+0.8%, +1.9%] | [+0.8%, +1.8%] | 0.016 | positive | improvement below MME; practically equivalent (90% CI inside +-MME) |
| Q2 -> Q4 (source volume) | +0.4% | [-0.1%, +0.9%] | [+0.0%, +0.8%] | 0.532 | undetermined | inconclusive; practically equivalent (90% CI inside +-MME) |
| Q1 -> Q5 | +14.1% | [+12.8%, +15.3%] | [+13.0%, +15.0%] | 0.016 | positive | effect >= MME established |
| Q5 -> Q6 (F_transition) | +0.4% | [-0.0%, +0.7%] | [+0.0%, +0.7%] | 0.532 | undetermined | inconclusive; practically equivalent (90% CI inside +-MME) |

Reading of the decomposition (amendment A4): `act = tgt + sum(src)` exactly, so Q3 adds no information, only a representation a tree cannot form itself. The effect of how volume is split across sources is Q4 - Q3; Q3 - Q2 is the representation effect.

## 2. Precision and seeds

| Outcome | Half-width of 95% CI of r (val, 3 origins) | Target (0.5 x MME) | Met | Expected on test (x sqrt(3/5)) |
| --- | --- | --- | --- | --- |
| A1 | 3.5 pts | 2.5 pts | **no** | 2.7 pts |
| B1 | 1.6 pts | 2.5 pts | yes | 1.2 pts |
| B2 | 0.7 pts | 2.5 pts | yes | 0.6 pts |

The heuristic is planning-only. Decision (plan 20.1 / 21.1): H = 14 stays primary; H = 28 is a sensitivity of E1.7.

| Outcome | r by seed (17, 23, 42) | mean | SD (points) |
| --- | --- | --- | --- |
| A1 | +7.7% / +7.2% / +12.9% | +9.3% | 3.2 |
| B1 | +2.3% / +3.7% / +3.2% | +3.1% | 0.7 |
| B2 | +1.7% / +2.3% / +1.9% | +2.0% | 0.3 |

**delta_min = +6.4%** (max(2%, 2 x largest SD over seeds of r = AP_Q5 / AP_Q2 - 1)); it is used for G2c and for every Track M gate. The seed SD includes the variance of the negative-subsampling mask (the mask depends on the seed). Seed 17 is the headline model. A1 keeps the classification "point >= MME" for all three seeds.

## 3. Cohorts, estimand, activity strata

| Outcome | Subset | n | positives | r (Q2 -> Q5) | 95% CI |
| --- | --- | --- | --- | --- | --- |
| A1 | naive | 4,148,979 | 7,785 | +31.0% | [+22.8%, +37.7%] |
| A1 | aware | 58,252 | 1,032 | +7.0% | [-1.8%, +16.8%] |
| A1 | highintent | 27,967 | 1,270 | +1.2% | [-4.8%, +7.2%] |
| A1 | nonnaive | 86,219 | 2,302 | +1.6% | [-3.4%, +6.2%] |
| A1 | E-retro (embargo outcomes removed) | | | +7.6% | [+3.8%, +11.0%] |
| A1 | interaction r(naive) - r(non-naive) | | | +29.4% | [+20.0%, +37.7%] (p = 0.000) |
| B1 | naive | 1,825,144 | 3,111 | +9.3% | [+5.5%, +13.3%] |
| B1 | aware | 2,273,589 | 14,497 | +2.2% | [+0.2%, +4.2%] |
| B1 | highintent | 15,800 | 595 | +1.0% | [-5.9%, +6.9%] |
| B1 | nonnaive | 2,289,389 | 15,092 | +2.2% | [+0.5%, +3.7%] |
| B1 | E-retro (embargo outcomes removed) | | | +2.3% | [+0.6%, +3.8%] |
| B1 | interaction r(naive) - r(non-naive) | | | +7.1% | [+3.1%, +11.3%] (p = 0.002) |
| B2 | naive | 510,649 | 2,403 | +16.1% | [+4.4%, +23.7%] |
| B2 | aware | 2,717,964 | 54,955 | +1.7% | [+1.0%, +2.4%] |
| B2 | highintent | 25,950 | 2,195 | +3.2% | [-0.8%, +7.5%] |
| B2 | nonnaive | 2,743,914 | 57,150 | +1.7% | [+1.0%, +2.4%] |
| B2 | E-retro (embargo outcomes removed) | | | +1.7% | [+1.0%, +2.4%] |
| B2 | interaction r(naive) - r(non-naive) | | | +14.4% | [+2.7%, +22.1%] (p = 0.006) |

Activity deciles (60-day event count over the pooled eval rows) and source history (`nosrc`: no event outside the target domain in 60 days):

| Outcome | Stratum | n | positives | r | 95% CI |
| --- | --- | --- | --- | --- | --- |
| A1 | dec01 | 536,839 | 175 | +1.7% | [-46.0%, +52.7%] |
| A1 | dec02 | 378,677 | 201 | +25.8% | [-8.4%, +80.1%] |
| A1 | dec03 | 362,309 | 241 | +0.2% | [-37.9%, +66.0%] |
| A1 | dec04 | 436,790 | 360 | -4.9% | [-53.3%, +114.4%] |
| A1 | dec05 | 404,011 | 470 | +6.6% | [-31.8%, +84.1%] |
| A1 | dec06 | 422,538 | 593 | +61.9% | [+21.5%, +119.6%] |
| A1 | dec07 | 431,215 | 800 | +19.6% | [-4.1%, +43.6%] |
| A1 | dec08 | 418,638 | 1,116 | +17.0% | [-2.6%, +39.0%] |
| A1 | dec09 | 421,888 | 1,612 | +1.5% | [-14.4%, +18.8%] |
| A1 | dec10 | 422,293 | 4,519 | +6.9% | [+2.5%, +10.9%] |
| A1 | nosrc | 222 | 2 | +3.3% | [-13.6%, +23.7%] |
| A1 | hassrc | 4,234,976 | 10,085 | +7.7% | [+3.8%, +10.9%] |
| B1 | dec01 | 529,369 | 726 | -1.6% | [-11.7%, +22.9%] |
| B1 | dec02 | 297,126 | 497 | +33.3% | [-11.8%, +68.1%] |
| B1 | dec03 | 430,746 | 813 | -12.6% | [-25.8%, +15.9%] |
| B1 | dec04 | 399,029 | 956 | +1.7% | [-7.5%, +13.3%] |
| B1 | dec05 | 401,150 | 1,188 | +4.6% | [-5.7%, +12.3%] |
| B1 | dec06 | 415,326 | 1,409 | +6.2% | [-5.2%, +19.7%] |
| B1 | dec07 | 410,113 | 1,738 | -0.8% | [-12.8%, +7.9%] |
| B1 | dec08 | 413,299 | 2,241 | +3.2% | [-0.6%, +7.1%] |
| B1 | dec09 | 408,452 | 3,165 | +3.7% | [-0.1%, +7.9%] |
| B1 | dec10 | 409,923 | 5,470 | +2.3% | [-0.5%, +4.9%] |
| B1 | nosrc | 495,471 | 1,967 | +1.3% | [-2.3%, +6.8%] |
| B1 | hassrc | 3,619,062 | 16,236 | +2.2% | [+0.2%, +3.7%] |
| B2 | dec01 | 336,913 | 1,783 | -1.6% | [-9.2%, +9.5%] |
| B2 | dec02 | 351,528 | 2,414 | -1.9% | [-8.2%, +4.5%] |
| B2 | dec03 | 292,334 | 2,335 | +2.0% | [-5.0%, +10.2%] |
| B2 | dec04 | 334,124 | 3,287 | +5.5% | [+2.1%, +13.4%] |
| B2 | dec05 | 317,297 | 3,927 | +1.3% | [-1.3%, +5.0%] |
| B2 | dec06 | 334,083 | 4,988 | +3.9% | [+1.3%, +7.2%] |
| B2 | dec07 | 317,396 | 5,973 | +5.0% | [+2.4%, +8.1%] |
| B2 | dec08 | 321,540 | 7,514 | +3.9% | [+1.6%, +6.7%] |
| B2 | dec09 | 324,674 | 10,104 | +1.5% | [-0.3%, +3.5%] |
| B2 | dec10 | 324,674 | 17,228 | +1.8% | [+0.5%, +3.1%] |
| B2 | nosrc | 1,451,126 | 21,942 | -0.7% | [-1.2%, -0.2%] |
| B2 | hassrc | 1,803,437 | 37,611 | +2.3% | [+1.4%, +3.2%] |

## 4. Controls (E1.5)

Q5 scored with every `src*` column set to missing, or permuted across users within each origin (marginals kept). Warning rule (plan 21.1): if r(permuted Q5 vs Q2) >= half of r(primary), the gain may come from volume or event chains.

| Outcome | r primary | Q5 -> Q5 source-missing | Q2 -> Q5 source-missing | Q5 -> Q5 permuted | Q2 -> Q5 permuted | Warning |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | +7.7% | -15.1% [-18.5%, -11.4%] | -8.6% [-11.2%, -5.4%] | -37.3% [-40.7%, -33.0%] | -32.5% [-36.2%, -28.5%] | no |
| B1 | +2.3% | -8.7% [-10.3%, -6.7%] | -6.6% [-8.2%, -4.8%] | -8.1% [-9.8%, -6.2%] | -6.0% [-7.5%, -4.2%] | no |
| B2 | +1.7% | -6.2% [-7.1%, -5.3%] | -4.6% [-5.4%, -3.7%] | -10.3% [-11.3%, -9.4%] | -8.8% [-9.7%, -7.8%] | no |

Matched event budget (E1.5) is not built yet; it needs a feature builder over the last N events (plan 20.4).

## 5. Diagnostic warnings (plan section 10)

| Warning | Outcome | Result | Conclusion |
| --- | --- | --- | --- |
| F_act-only LightGBM above a strong heuristic | A1 | Q1 0.0195 vs q0_frequency 0.0130 | no warning |
| One feature reaches > 90% of the full model | A1 | `act__n_30d` ratio 0.48 | no warning |
| F_act-only LightGBM above a strong heuristic | B1 | Q1 0.0135 vs q0_target_engagement 0.0136 | **warning**: the heuristic `q0_target_engagement` uses target-domain counts that F_act does not contain, so it is not a like-for-like comparator; Q2 (0.0200) is above it |
| One feature reaches > 90% of the full model | B1 | `tgt__n_items_30d` ratio 0.68 | no warning |
| F_act-only LightGBM above a strong heuristic | B2 | Q1 0.0521 vs q0_frequency 0.0462 | no warning |
| One feature reaches > 90% of the full model | B2 | `act__n_30d` ratio 0.78 | no warning |

## 6. Embargo 12 h vs 48 h (common val origins)

Runs: {'main_S2': '20261129-094135_a1-ladder-s2_0ad0db5-dirty', 'g48_S2': '20261129-140017_a1-ladder-s2_96808d5'}. Tier S2, tuned parameters of the main calendar, seed 17, w = 0.1. Calendar `g48` has val 1235 / 1242 only and train 1150-1213, so the comparison is on the common origins and the g48 model is trained on fewer, earlier origins (a confound that, if anything, lowers its AP).

| Outcome | Origins | AP Q2 12 h | AP Q2 48 h | AP Q5 12 h | AP Q5 48 h | r 12 h | r 48 h | AP rises with the embargo? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | [1235, 1242] | 0.0234 | 0.0206 | 0.0263 | 0.0238 | +12.1% | +15.7% | no |
| B1 | [1235, 1242] | 0.0213 | 0.0195 | 0.0217 | 0.0197 | +2.1% | +0.9% | no |
| B2 | [1235, 1242] | 0.0565 | 0.0538 | 0.0569 | 0.0549 | +0.7% | +2.0% | no |

## 7. Calibration and negative subsampling (plan 19.2)

Scores are corrected by `+ ln(w)` before the metrics. Pooled val rows of each run; `slope` is the logistic slope of y on the corrected logit; `CITL` is the intercept at slope 1; ECE uses 10 equal-frequency bins. Raw = without the correction.

| Tier | w | seed | Outcome | Arm | log loss | Brier | slope | CITL | ECE | CITL raw | log loss raw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S2 | 0.1 | 17 | A1 | q2_act_tgt | 0.01490 | 0.002358 | 1.03 | -0.04 | 0.00015 | -2.34 | 0.03061 |
| S2 | 0.1 | 17 | A1 | q5_all_tab | 0.01468 | 0.002354 | 1.03 | -0.02 | 0.00010 | -2.32 | 0.03006 |
| S2 | 0.1 | 17 | B1 | q2_act_tgt | 0.02685 | 0.004482 | 1.05 | -0.09 | 0.00046 | -2.39 | 0.05873 |
| S2 | 0.1 | 17 | B1 | q5_all_tab | 0.02675 | 0.004480 | 0.97 | -0.09 | 0.00044 | -2.40 | 0.05864 |
| S2 | 0.1 | 17 | B2 | q2_act_tgt | 0.08548 | 0.017796 | 0.99 | -0.06 | 0.00128 | -2.37 | 0.19655 |
| S2 | 0.1 | 17 | B2 | q5_all_tab | 0.08530 | 0.017786 | 1.01 | -0.05 | 0.00109 | -2.36 | 0.19529 |
| S2 | 0.1 | 23 | A1 | q2_act_tgt | 0.01492 | 0.002359 | 1.02 | -0.02 | 0.00015 | -2.33 | 0.03039 |
| S2 | 0.1 | 23 | A1 | q5_all_tab | 0.01467 | 0.002356 | 1.00 | -0.01 | 0.00006 | -2.31 | 0.02965 |
| S2 | 0.1 | 23 | B1 | q2_act_tgt | 0.02685 | 0.004482 | 1.05 | -0.09 | 0.00045 | -2.39 | 0.05876 |
| S2 | 0.1 | 23 | B1 | q5_all_tab | 0.02676 | 0.004481 | 0.98 | -0.09 | 0.00043 | -2.39 | 0.05863 |
| S2 | 0.1 | 23 | B2 | q2_act_tgt | 0.08547 | 0.017795 | 1.00 | -0.06 | 0.00125 | -2.36 | 0.19603 |
| S2 | 0.1 | 23 | B2 | q5_all_tab | 0.08530 | 0.017786 | 0.99 | -0.05 | 0.00108 | -2.35 | 0.19449 |
| S2 | 0.1 | 42 | A1 | q2_act_tgt | 0.01491 | 0.002358 | 1.02 | -0.03 | 0.00012 | -2.33 | 0.03048 |
| S2 | 0.1 | 42 | A1 | q5_all_tab | 0.01466 | 0.002354 | 1.02 | -0.01 | 0.00009 | -2.31 | 0.02980 |
| S2 | 0.1 | 42 | B1 | q2_act_tgt | 0.02683 | 0.004482 | 0.98 | -0.09 | 0.00041 | -2.39 | 0.05857 |
| S2 | 0.1 | 42 | B1 | q5_all_tab | 0.02674 | 0.004481 | 0.97 | -0.10 | 0.00052 | -2.40 | 0.05872 |
| S2 | 0.1 | 42 | B2 | q2_act_tgt | 0.08545 | 0.017793 | 1.00 | -0.05 | 0.00115 | -2.36 | 0.19548 |
| S2 | 0.1 | 42 | B2 | q5_all_tab | 0.08526 | 0.017781 | 1.00 | -0.05 | 0.00096 | -2.35 | 0.19391 |
| S2 | 1.0 | 17 | A1 | q2_act_tgt | 0.01494 | 0.002361 | 1.04 | -0.04 | 0.00011 | -0.04 | 0.01494 |
| S2 | 1.0 | 17 | A1 | q5_all_tab | 0.01467 | 0.002354 | 1.03 | -0.02 | 0.00009 | -0.02 | 0.01467 |
| S2 | 1.0 | 17 | B1 | q2_act_tgt | 0.02686 | 0.004483 | 1.03 | -0.09 | 0.00045 | -0.09 | 0.02686 |
| S2 | 1.0 | 17 | B1 | q5_all_tab | 0.02675 | 0.004481 | 0.97 | -0.10 | 0.00048 | -0.10 | 0.02675 |
| S2 | 1.0 | 17 | B2 | q2_act_tgt | 0.08548 | 0.017796 | 1.00 | -0.06 | 0.00129 | -0.06 | 0.08548 |
| S2 | 1.0 | 17 | B2 | q5_all_tab | 0.08528 | 0.017786 | 1.00 | -0.05 | 0.00112 | -0.05 | 0.08528 |
| S2 | 1.0 | 23 | A1 | q2_act_tgt | 0.01491 | 0.002359 | 1.02 | -0.03 | 0.00009 | -0.03 | 0.01491 |
| S2 | 1.0 | 23 | A1 | q5_all_tab | 0.01467 | 0.002355 | 1.00 | -0.01 | 0.00007 | -0.01 | 0.01467 |
| S2 | 1.0 | 23 | B1 | q2_act_tgt | 0.02687 | 0.004483 | 1.02 | -0.10 | 0.00050 | -0.10 | 0.02687 |
| S2 | 1.0 | 23 | B1 | q5_all_tab | 0.02679 | 0.004482 | 1.02 | -0.10 | 0.00049 | -0.10 | 0.02679 |
| S2 | 1.0 | 23 | B2 | q2_act_tgt | 0.08547 | 0.017796 | 0.99 | -0.06 | 0.00124 | -0.06 | 0.08547 |
| S2 | 1.0 | 23 | B2 | q5_all_tab | 0.08526 | 0.017784 | 1.00 | -0.05 | 0.00110 | -0.05 | 0.08526 |
| S2 | 1.0 | 42 | A1 | q2_act_tgt | 0.01494 | 0.002361 | 1.02 | -0.04 | 0.00013 | -0.04 | 0.01494 |
| S2 | 1.0 | 42 | A1 | q5_all_tab | 0.01470 | 0.002354 | 1.05 | -0.02 | 0.00013 | -0.02 | 0.01470 |
| S2 | 1.0 | 42 | B1 | q2_act_tgt | 0.02683 | 0.004484 | 0.96 | -0.10 | 0.00045 | -0.10 | 0.02683 |
| S2 | 1.0 | 42 | B1 | q5_all_tab | 0.02681 | 0.004481 | 1.05 | -0.10 | 0.00049 | -0.10 | 0.02681 |
| S2 | 1.0 | 42 | B2 | q2_act_tgt | 0.08548 | 0.017797 | 0.99 | -0.06 | 0.00126 | -0.06 | 0.08548 |
| S2 | 1.0 | 42 | B2 | q5_all_tab | 0.08528 | 0.017785 | 1.00 | -0.05 | 0.00108 | -0.05 | 0.08528 |
| S3 | 0.1 | 17 | A1 | q2_act_tgt | 0.01483 | 0.002347 | 1.02 | -0.05 | 0.00011 | -2.35 | 0.03069 |
| S3 | 0.1 | 17 | A1 | q5_all_tab | 0.01456 | 0.002344 | 1.01 | -0.03 | 0.00010 | -2.34 | 0.03003 |
| S3 | 0.1 | 17 | B1 | q2_act_tgt | 0.02621 | 0.004373 | 0.95 | -0.12 | 0.00058 | -2.42 | 0.05837 |
| S3 | 0.1 | 17 | B1 | q5_all_tab | 0.02616 | 0.004372 | 0.95 | -0.12 | 0.00060 | -2.43 | 0.05840 |
| S3 | 0.1 | 17 | B2 | q2_act_tgt | 0.08467 | 0.017628 | 1.01 | -0.06 | 0.00108 | -2.36 | 0.19459 |
| S3 | 0.1 | 17 | B2 | q5_all_tab | 0.08449 | 0.017617 | 1.02 | -0.05 | 0.00096 | -2.36 | 0.19344 |
| S3 | 0.1 | 23 | A1 | q2_act_tgt | 0.01482 | 0.002346 | 1.02 | -0.05 | 0.00011 | -2.35 | 0.03071 |
| S3 | 0.1 | 23 | A1 | q5_all_tab | 0.01455 | 0.002344 | 1.01 | -0.03 | 0.00009 | -2.33 | 0.02998 |
| S3 | 0.1 | 23 | B1 | q2_act_tgt | 0.02622 | 0.004373 | 0.95 | -0.13 | 0.00059 | -2.43 | 0.05853 |
| S3 | 0.1 | 23 | B1 | q5_all_tab | 0.02614 | 0.004371 | 0.94 | -0.13 | 0.00062 | -2.43 | 0.05850 |
| S3 | 0.1 | 23 | B2 | q2_act_tgt | 0.08467 | 0.017628 | 1.01 | -0.06 | 0.00107 | -2.36 | 0.19458 |
| S3 | 0.1 | 23 | B2 | q5_all_tab | 0.08448 | 0.017615 | 1.02 | -0.05 | 0.00093 | -2.35 | 0.19313 |
| S3 | 0.1 | 42 | A1 | q2_act_tgt | 0.01484 | 0.002349 | 1.01 | -0.04 | 0.00010 | -2.34 | 0.03057 |
| S3 | 0.1 | 42 | A1 | q5_all_tab | 0.01455 | 0.002344 | 1.02 | -0.03 | 0.00008 | -2.33 | 0.02998 |
| S3 | 0.1 | 42 | B1 | q2_act_tgt | 0.02622 | 0.004372 | 0.95 | -0.12 | 0.00057 | -2.42 | 0.05841 |
| S3 | 0.1 | 42 | B1 | q5_all_tab | 0.02613 | 0.004371 | 0.94 | -0.13 | 0.00062 | -2.43 | 0.05843 |
| S3 | 0.1 | 42 | B2 | q2_act_tgt | 0.08466 | 0.017627 | 1.01 | -0.06 | 0.00107 | -2.36 | 0.19439 |
| S3 | 0.1 | 42 | B2 | q5_all_tab | 0.08449 | 0.017616 | 1.02 | -0.05 | 0.00095 | -2.36 | 0.19330 |

Flags (slope outside [0.8, 1.2], or ECE at w = 0.1 worse than at w = 1 by > 2x): 0.


Relative gain r (Q2 -> Q5) at S2 by w (amendment A3):

| Outcome | w = 0.1 (mean, SD pts) | w = 1 (mean, SD pts) |
| --- | --- | --- |
| A1 | +9.9%, 1.9 | +13.3%, 4.8 |
| B1 | +1.6%, 0.4 | +2.0%, 2.0 |
| B2 | +1.2%, 0.4 | +1.5%, 0.4 |

The difference between w values is smaller than the SD over seeds in every outcome. Two runs with the same seed give bit-identical AP.

## 8. Resources (each stage a separate process, `/usr/bin/time -v`)

| Stage | wall | peak RSS GB |
| --- | --- | --- |
| tune | 69.2 min | 6.6 |
| run_S2_w01 | 10.9 min | 4.5 |
| run_S2_w1 | 10.8 min | 6.9 |
| run_S3_s17 | 26.7 min | 17.5 |
| run_S3_s23 | 4.9 min | 15.9 |
| run_S3_s42 | 5.2 min | 15.4 |
| run_S3_s17_ctrl | 52.8 min | 19.2 |
| g48_features_S2 | 1.4 min | 3.3 |
| g48_run_S2 | 1.5 min | 3.2 |
