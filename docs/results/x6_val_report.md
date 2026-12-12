# X6 on val: long lookback, reviews, receipts, pseudo-sectors and a source lattice (XGBoost-GPU, seed 17 headline, GPU bootstrap)

Prereg: `docs/prereg/a1_x6_signal_ext.md` (tag `a1-x6-prereg`). 1000 paired user-cluster replicates (torch GPU, seed 17); MME = +5%. E1 is the only confirmatory family (Holm over 3 outcomes); E2, E3, E4 and every subgroup, secondary and difference are descriptive. No claim is stated from a CI that contains 0.

`q5` and `q5p` are the X5 arms as saved (params, boosters, predictions; no rescoring): the identity checks of section 10 passed (`artifacts/x6/reuse_check.json`).

## E1 (PRIMARY): r_L = AP(Q5L) / AP(Q2L) - 1, Holm over A1, B1, B2

Q2L = Q2 + L(target); Q5L = Q5 + V + L(target) + L(sources). The signal persists with a long lookback only if r_L >= +5% and the lower bound of the 95% CI > 0.

| Outcome | AP Q2L | AP Q5L | r_L [95% CI] | 90% CI | p | p Holm | reading | persists (r >= 5%, lb > 0) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 (headline) | 0.02728 | 0.02977 | +9.1% [+4.7%, +13.6%] | [+5.6%, +12.7%] | 0.001 | 0.003 | improvement, point >= MME (lower bound < MME) | yes |
| B1 | 0.02056 | 0.02106 | +2.4% [+0.3%, +4.6%] | [+0.6%, +4.3%] | 0.018 | 0.018 | improvement below MME; practically equivalent (90% CI inside +-MME) | no |
| B2 | 0.05627 | 0.05977 | +6.2% [+5.0%, +7.4%] | [+5.2%, +7.2%] | 0.001 | 0.003 | effect >= MME established | yes |

### E1 secondary (descriptive, outside Holm)

| Outcome | r_short = AP(Q5)/AP(Q2) - 1 | r_L - r_short (points) | r_L naive | r_L never | r_L lapsed | r_L true-first |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | +10.2% [+5.8%, +14.5%] | -1.1 [-5.6, +3.6] | +17.8% [+13.3%, +22.3%] | +37.3% [+20.6%, +52.4%] | +8.8% [+3.2%, +14.7%] | +9.1% [+3.9%, +15.1%] |
| B1 | +1.3% [-0.9%, +3.0%] | +1.2 [-0.8, +3.7] | +19.1% [+12.1%, +30.6%] | +24.3% [+11.5%, +36.4%] | +13.2% [+2.5%, +34.9%] | +2.6% [+0.3%, +5.2%] |
| B2 | +2.5% [+1.5%, +3.5%] | +3.8 [+2.5, +4.9] | +18.5% [+8.9%, +35.0%] | +47.6% [+7.0%, +112.6%] | +19.1% [+9.0%, +36.7%] | +5.9% [+4.6%, +7.3%] |

Non-stationarity of L (descriptive, same bootstrap, no extra fits): the gain of the long windows over the arm without them.

| Outcome | AP(Q2L)/AP(Q2) - 1 | AP(Q5L)/AP(Q5) - 1 |
| --- | --- | --- |
| A1 | +18.9% [+13.3%, +24.3%] | +17.7% [+12.5%, +23.3%] |
| B1 | +7.4% [+4.2%, +10.0%] | +8.6% [+6.0%, +11.5%] |
| B2 | -1.0% [-1.8%, -0.1%] | +2.7% [+1.9%, +3.4%] |

Share of the total gain of the Q5L booster (seed 17) by unit (descriptive): base = act, tgt, L(target); U1, U2 = core source columns and L of the two other domains; U3 = V and reviews L.

- A1: U1 9.6%, U2 38.2%, U3 1.4%, base 50.8%
- B1: U1 3.0%, U2 11.7%, U3 1.4%, base 83.9%
- B2: U1 5.7%, U2 9.4%, U3 2.7%, base 82.1%

Coverage of the L windows per origin (rows and users of the sample users with at least one event in the window):

| origin | retail__60_180d | retail__180_365d | marketplace__60_180d | marketplace__180_365d | reviews__60_180d | reviews__180_365d | offers__60_120d |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1150 (S2) | 5,230,798 rows / 7,954 users | 1,396,195 rows / 4,442 users | 5,283,576 rows / 73,793 users | 994,579 rows / 24,931 users | 56,429 rows / 13,796 users | 90,349 rows / 16,889 users | 29,185,404 rows / 140,124 users |
| 1157 (S2) | 5,925,160 rows / 9,073 users | 1,758,309 rows / 5,398 users | 6,275,168 rows / 93,412 users | 1,300,519 rows / 33,329 users | 61,368 rows / 15,590 users | 105,060 rows / 20,228 users | 32,364,476 rows / 176,782 users |
| 1164 (S2) | 6,021,064 rows / 9,613 users | 2,347,172 rows / 5,881 users | 6,911,342 rows / 106,724 users | 1,546,780 rows / 39,992 users | 62,321 rows / 16,141 users | 112,978 rows / 22,236 users | 33,045,696 rows / 199,981 users |
| 1171 (S2) | 6,045,738 rows / 9,934 users | 2,820,535 rows / 6,247 users | 7,456,862 rows / 116,520 users | 1,768,436 rows / 45,742 users | 62,607 rows / 16,392 users | 117,068 rows / 23,352 users | 32,706,442 rows / 215,568 users |
| 1178 (S2) | 6,325,351 rows / 10,032 users | 3,338,221 rows / 6,676 users | 7,882,731 rows / 123,057 users | 1,949,710 rows / 50,391 users | 61,843 rows / 16,476 users | 119,193 rows / 24,023 users | 32,077,612 rows / 224,729 users |
| 1185 (S2) | 7,005,003 rows / 10,141 users | 3,760,705 rows / 7,178 users | 8,235,285 rows / 128,617 users | 2,198,143 rows / 55,004 users | 62,229 rows / 16,624 users | 120,998 rows / 24,644 users | 31,080,572 rows / 231,687 users |
| 1192 (S2) | 7,809,499 rows / 10,573 users | 4,029,881 rows / 7,530 users | 8,636,626 rows / 134,195 users | 2,442,366 rows / 59,632 users | 61,011 rows / 16,491 users | 121,035 rows / 25,160 users | 30,199,896 rows / 238,825 users |
| 1199 (S2) | 8,762,153 rows / 10,891 users | 4,220,063 rows / 7,778 users | 9,002,638 rows / 139,223 users | 2,679,300 rows / 64,364 users | 59,095 rows / 16,308 users | 123,153 rows / 25,761 users | 29,690,682 rows / 244,347 users |
| 1206 (S2) | 9,708,680 rows / 11,102 users | 4,287,378 rows / 8,035 users | 9,380,029 rows / 143,535 users | 2,919,027 rows / 68,914 users | 58,031 rows / 16,083 users | 124,246 rows / 26,320 users | 29,114,020 rows / 246,732 users |
| 1213 (S2) | 9,719,623 rows / 11,463 users | 4,504,725 rows / 8,239 users | 9,748,702 rows / 148,068 users | 3,187,942 rows / 72,705 users | 56,134 rows / 15,559 users | 125,683 rows / 26,836 users | 28,113,840 rows / 246,382 users |
| 1220 (S2) | 9,830,771 rows / 11,988 users | 4,636,479 rows / 8,536 users | 10,102,691 rows / 152,521 users | 3,499,405 rows / 76,356 users | 54,086 rows / 15,092 users | 126,449 rows / 27,262 users | 28,654,374 rows / 248,072 users |
| 1235 (S3) | 50,954,826 rows / 62,209 users | 26,295,797 rows / 46,714 users | 51,913,662 rows / 792,572 users | 21,643,880 rows / 428,704 users | 248,368 rows / 69,851 users | 614,330 rows / 136,826 users | 147,384,980 rows / 1,239,160 users |
| 1242 (S3) | 51,617,410 rows / 62,552 users | 27,567,548 rows / 47,814 users | 51,947,357 rows / 803,821 users | 23,996,318 rows / 456,497 users | 238,231 rows / 67,522 users | 612,574 rows / 137,345 users | 150,317,468 rows / 1,235,117 users |
| 1249 (S3) | 51,312,874 rows / 64,319 users | 29,086,716 rows / 49,496 users | 51,897,760 rows / 818,196 users | 26,885,272 rows / 487,578 users | 231,502 rows / 65,480 users | 613,585 rows / 138,495 users | 154,785,848 rows / 1,235,259 users |

## E2 (descriptive): receipts, r_R = AP(Q5 + P + R*) / AP(Q5 + P) - 1

Primary receipts block **R** (decided by the registered diagnostic, `docs/results/x6_leak_diagnostic.md`); sensitivity arm R_nocat. No "adds value" claim is made; p is unadjusted.

Diagnostic: 24.77% of the A1 positives against 12.34% of the negatives, RR 2.01 [1.92, 2.09] -> R is primary.

| Outcome | r_R, primary (R) [95% CI] | 90% CI | p (unadjusted) | reading | persists-style rule (descriptive) |
| --- | --- | --- | --- | --- | --- |
| A1 | +1.8% [-1.2%, +5.3%] | [-0.8%, +4.7%] | 0.240 | inconclusive; practically equivalent (90% CI inside +-MME) | no |
| B1 | +0.6% [-1.4%, +3.1%] | [-1.1%, +2.7%] | 0.596 | inconclusive; practically equivalent (90% CI inside +-MME) | no |
| B2 | +0.8% [+0.2%, +1.4%] | [+0.3%, +1.3%] | 0.002 | improvement below MME; practically equivalent (90% CI inside +-MME) | no |

Sensitivity arm (R_nocat):

| Outcome | r_R [95% CI] | 90% CI | p (unadjusted) | reading | rule |
| --- | --- | --- | --- | --- | --- |
| A1 | +5.0% [+2.4%, +7.7%] | [+2.8%, +7.5%] | 0.001 | improvement, point >= MME (lower bound < MME) | yes |
| B1 | +0.7% [-1.3%, +2.6%] | [-1.0%, +2.3%] | 0.508 | inconclusive; practically equivalent (90% CI inside +-MME) | no |
| B2 | +1.0% [+0.4%, +1.6%] | [+0.5%, +1.5%] | 0.002 | improvement below MME; practically equivalent (90% CI inside +-MME) | no |

| Outcome | share of rows with a receipt in W | r_R naive | r_R with receipt | r_R without receipt | gain share on matched (n_m_*) / category columns |
| --- | --- | --- | --- | --- | --- |
| A1 | 88.3% | +10.8% [+7.3%, +14.8%] | +1.4% [-1.5%, +4.7%] | +4.5% [-42.3%, +183.9%] | 6.6% / 4.4% |
| B1 | 88.5% | +6.3% [-5.6%, +16.1%] | +0.6% [-1.5%, +3.2%] | -0.8% [-12.3%, +11.2%] | 1.6% / 3.8% |
| B2 | 86.3% | +0.0% [-4.8%, +3.3%] | +0.7% [+0.1%, +1.3%] | +1.3% [-1.8%, +4.0%] | 0.9% / 2.1% |

Coverage of R per origin (rows, users, thin days inside the window):

| origin | rows in W | users with a row | thin days in W |
| --- | --- | --- | --- |
| 1150 (S2) | 27,149,845 | 136,967 | 2 |
| 1157 (S2) | 31,061,568 | 172,404 | 4 |
| 1164 (S2) | 35,145,226 | 195,056 | 4 |
| 1171 (S2) | 35,992,115 | 209,667 | 7 |
| 1178 (S2) | 35,318,799 | 218,289 | 9 |
| 1185 (S2) | 35,671,617 | 225,328 | 10 |
| 1192 (S2) | 34,406,946 | 231,670 | 13 |
| 1199 (S2) | 35,443,351 | 237,301 | 13 |
| 1206 (S2) | 37,522,170 | 242,377 | 12 |
| 1213 (S2) | 38,526,783 | 245,928 | 11 |
| 1220 (S2) | 40,674,480 | 249,725 | 9 |
| 1235 (S3) | 219,738,735 | 1,274,471 | 6 |
| 1242 (S3) | 232,196,800 | 1,286,479 | 3 |
| 1249 (S3) | 239,202,753 | 1,297,088 | 2 |

## E3 (descriptive, sensitivity): pseudo-sectors, r_S = AP(Q5 + P + S) / AP(Q5 + P) - 1

| Outcome | r_S [95% CI] | 90% CI | p (unadjusted) | reading | r_S naive | r_S with payments |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | -1.8% [-3.5%, +0.4%] | [-3.1%, +0.1%] | 0.116 | inconclusive; practically equivalent (90% CI inside +-MME) | -0.8% [-2.5%, +1.6%] | -1.8% [-3.5%, +0.4%] |
| B1 | -1.6% [-3.6%, +0.4%] | [-3.3%, +0.2%] | 0.144 | inconclusive; practically equivalent (90% CI inside +-MME) | +1.8% [-8.1%, +16.5%] | -1.5% [-3.6%, +0.5%] |
| B2 | +0.3% [-0.1%, +0.8%] | [-0.1%, +0.8%] | 0.168 | inconclusive; practically equivalent (90% CI inside +-MME) | -1.9% [-6.3%, +3.1%] | +0.4% [-0.1%, +0.9%] |

Cluster sizes (K = 32, sha256 `98f5908767ec`): [1651, 2632, 1648, 1082, 1358, 2138, 2566, 1389, 609, 1374, 10395, 14986, 465, 2207, 1662, 713, 4461, 414, 8323, 8561, 1418, 1666, 2148, 450, 2228, 1131, 2674, 8883, 7585, 1471, 2069, 1387]

## E4 (descriptive): source lattice, exact Shapley values of macro AP over the 5 units (conditional on the shared `act__*` block)

### A1: base AP(Q2L-node) 0.02626, all units 0.02946, difference +0.00320 (bootstrap mode: **full**)

| unit | Shapley value | share of the total | 95% CI |
| --- | --- | --- | --- |
| U1 | +0.00053 | 16.7% | [-0.00013, +0.00125] |
| U2 | +0.00104 | 32.5% | [+0.00045, +0.00166] |
| U3 | +0.00018 | 5.5% | [-0.00019, +0.00056] |
| U4 | +0.00044 | 13.9% | [-0.00037, +0.00122] |
| U5 | +0.00101 | 31.4% | [+0.00026, +0.00176] |

| contrast | value | 95% CI |
| --- | --- | --- |
| top_minus_U1 | +0.00036 | [-0.00046, +0.00115] |
| top_minus_U2 | +0.00084 | [+0.00006, +0.00170] |
| top_minus_U3 | -0.00016 | [-0.00068, +0.00038] |
| top_minus_U4 | +0.00019 | [-0.00072, +0.00091] |
| top_minus_U5 | +0.00036 | [-0.00044, +0.00119] |
| base_plus_U1 | +0.00099 | [+0.00018, +0.00201] |
| base_plus_U2 | +0.00187 | [+0.00106, +0.00270] |
| base_plus_U3 | +0.00063 | [+0.00000, +0.00130] |
| base_plus_U4 | +0.00115 | [+0.00013, +0.00218] |
| base_plus_U5 | +0.00217 | [+0.00115, +0.00327] |

Shapley interaction index (positive = synergy, negative = redundancy) and plain pairwise term, pairs of units:

| pair | interaction index | pairwise v(ij)-v(i)-v(j)+v(base) |
| --- | --- | --- |
| U1-U2 | +0.000044 | -0.000504 |
| U1-U3 | -0.000357 | -0.000504 |
| U1-U4 | +0.000023 | -0.000437 |
| U1-U5 | -0.000345 | -0.000596 |
| U2-U3 | -0.000112 | -0.000467 |
| U2-U4 | -0.000251 | -0.000927 |
| U2-U5 | -0.000709 | -0.001105 |
| U3-U4 | -0.000149 | -0.000141 |
| U3-U5 | -0.000177 | -0.000593 |
| U4-U5 | -0.000579 | -0.000990 |

### B1: base AP(Q2L-node) 0.02002, all units 0.02039, difference +0.00037 (bootstrap mode: **full**)

| unit | Shapley value | share of the total | 95% CI |
| --- | --- | --- | --- |
| U1 | +0.00022 | 57.4% | [-0.00002, +0.00045] |
| U2 | -0.00014 | -38.6% | [-0.00044, +0.00011] |
| U3 | +0.00003 | 7.2% | [-0.00009, +0.00015] |
| U4 | +0.00010 | 27.3% | [-0.00018, +0.00041] |
| U5 | +0.00017 | 46.7% | [-0.00007, +0.00040] |

| contrast | value | 95% CI |
| --- | --- | --- |
| top_minus_U1 | +0.00065 | [+0.00016, +0.00113] |
| top_minus_U2 | -0.00005 | [-0.00052, +0.00038] |
| top_minus_U3 | +0.00013 | [-0.00018, +0.00050] |
| top_minus_U4 | +0.00014 | [-0.00033, +0.00061] |
| top_minus_U5 | +0.00015 | [-0.00031, +0.00055] |
| base_plus_U1 | +0.00022 | [-0.00024, +0.00068] |
| base_plus_U2 | -0.00026 | [-0.00076, +0.00017] |
| base_plus_U3 | -0.00005 | [-0.00038, +0.00024] |
| base_plus_U4 | +0.00011 | [-0.00039, +0.00063] |
| base_plus_U5 | +0.00024 | [-0.00019, +0.00062] |

Shapley interaction index (positive = synergy, negative = redundancy) and plain pairwise term, pairs of units:

| pair | interaction index | pairwise v(ij)-v(i)-v(j)+v(base) |
| --- | --- | --- |
| U1-U2 | -0.000059 | -0.000182 |
| U1-U3 | +0.000239 | -0.000043 |
| U1-U4 | +0.000147 | -0.000097 |
| U1-U5 | +0.000106 | +0.000004 |
| U2-U3 | +0.000147 | +0.000335 |
| U2-U4 | +0.000005 | +0.000111 |
| U2-U5 | +0.000115 | +0.000235 |
| U3-U4 | -0.000008 | +0.000434 |
| U3-U5 | -0.000196 | +0.000020 |
| U4-U5 | -0.000117 | +0.000066 |

### B2: base AP(Q2L-node) 0.05741, all units 0.06082, difference +0.00340 (bootstrap mode: **full**)

| unit | Shapley value | share of the total | 95% CI |
| --- | --- | --- | --- |
| U1 | +0.00214 | 63.0% | [+0.00178, +0.00253] |
| U2 | +0.00029 | 8.5% | [-0.00006, +0.00063] |
| U3 | -0.00019 | -5.5% | [-0.00034, -0.00005] |
| U4 | +0.00042 | 12.3% | [+0.00012, +0.00071] |
| U5 | +0.00074 | 21.8% | [+0.00054, +0.00094] |

| contrast | value | 95% CI |
| --- | --- | --- |
| top_minus_U1 | +0.00294 | [+0.00226, +0.00358] |
| top_minus_U2 | -0.00032 | [-0.00090, +0.00019] |
| top_minus_U3 | -0.00053 | [-0.00095, -0.00016] |
| top_minus_U4 | +0.00003 | [-0.00045, +0.00050] |
| top_minus_U5 | +0.00262 | [+0.00201, +0.00325] |
| base_plus_U1 | +0.00145 | [+0.00093, +0.00198] |
| base_plus_U2 | +0.00141 | [+0.00084, +0.00198] |
| base_plus_U3 | +0.00073 | [+0.00037, +0.00110] |
| base_plus_U4 | +0.00050 | [-0.00006, +0.00107] |
| base_plus_U5 | +0.00005 | [-0.00053, +0.00063] |

Shapley interaction index (positive = synergy, negative = redundancy) and plain pairwise term, pairs of units:

| pair | interaction index | pairwise v(ij)-v(i)-v(j)+v(base) |
| --- | --- | --- |
| U1-U2 | -0.000492 | -0.000680 |
| U1-U3 | -0.000467 | -0.000603 |
| U1-U4 | +0.000764 | +0.001167 |
| U1-U5 | +0.001679 | +0.000932 |
| U2-U3 | -0.000842 | -0.001013 |
| U2-U4 | -0.000790 | -0.001206 |
| U2-U5 | +0.000389 | -0.000880 |
| U3-U4 | -0.000448 | -0.000898 |
| U3-U5 | +0.000498 | -0.000934 |
| U4-U5 | +0.000007 | -0.000131 |


## AP by seed (seeds 23 and 42 are robustness only)

| Outcome | seed | q2 | q2l | q5 | q5l | q5p | q5pr | q5prs | q5ps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 17 | 0.02295 | 0.02728 | 0.02528 | 0.02977 | 0.02583 | 0.02630 | 0.02713 | 0.02537 |
| A1 | 23 | 0.02319 | 0.02638 | 0.02471 | 0.02958 | 0.02507 | 0.02570 | 0.02612 | 0.02537 |
| A1 | 42 | 0.02307 | 0.02641 | 0.02504 | 0.02944 | 0.02598 | 0.02641 | 0.02724 | 0.02570 |
| B1 | 17 | 0.01915 | 0.02056 | 0.01939 | 0.02106 | 0.01901 | 0.01913 | 0.01915 | 0.01870 |
| B1 | 23 | 0.01917 | 0.02070 | 0.01962 | 0.02092 | 0.01906 | 0.01901 | 0.01959 | 0.01878 |
| B1 | 42 | 0.01903 | 0.02052 | 0.01964 | 0.02102 | 0.01876 | 0.01931 | 0.01958 | 0.01915 |
| B2 | 17 | 0.05681 | 0.05627 | 0.05822 | 0.05977 | 0.05947 | 0.05995 | 0.06005 | 0.05967 |
| B2 | 23 | 0.05712 | 0.05617 | 0.05804 | 0.05999 | 0.05986 | 0.06087 | 0.06073 | 0.06005 |
| B2 | 42 | 0.05695 | 0.05776 | 0.05849 | 0.05998 | 0.05969 | 0.06068 | 0.06066 | 0.05971 |

## Counts of rows and positives per subgroup (seed-17 rows)

- A1: all 4,235,198 rows / 10,087 positives; naive 4,148,979 / 7,785, true_first 4,146,631 / 8,233, never 3,969,946 / 5,725, lapsed 179,033 / 2,060, rcpt 3,741,595 / 9,942, no_rcpt 493,603 / 145, pay 4,061,458 / 10,050, no_pay 173,740 / 37, rev 76,043 / 278, no_rev 4,159,155 / 9,809, rcpt_s 3,724,431 / 9,933, no_rcpt_s 510,767 / 154
- B1: all 4,114,533 rows / 18,203 positives; naive 1,825,144 / 3,111, true_first 4,003,980 / 16,418, never 1,319,134 / 1,825, lapsed 506,010 / 1,286, rcpt 3,642,442 / 17,025, no_rcpt 472,091 / 1,178, pay 3,949,115 / 17,858, no_pay 165,418 / 345, rev 70,751 / 574, no_rev 4,043,782 / 17,629, rcpt_s 3,625,869 / 16,990, no_rcpt_s 488,664 / 1,213
- B2: all 3,254,563 rows / 59,553 positives; naive 510,649 / 2,403, true_first 3,024,231 / 48,880, never 164,871 / 348, lapsed 345,778 / 2,055, rcpt 2,808,551 / 56,462, no_rcpt 446,012 / 3,091, pay 3,095,548 / 58,411, no_pay 159,015 / 1,142, rev 44,345 / 1,628, no_rev 3,210,218 / 57,925, rcpt_s 2,793,485 / 56,347, no_rcpt_s 461,078 / 3,206

## Cost

GPU-hours so far (tuning + fits): 1.28; stage wall times and peak RSS (each timed stage ran alone): 
- check_reuse: 7.3 s, peak RSS 3.565 GB
- coverage_check: 3.1 s, peak RSS 0.675 GB
- decide: 2.8 s, peak RSS 0.674 GB
- e0a: 5.5 s, peak RSS 1.199 GB
- features_train_S2_L: 26.5 s, peak RSS 2.589 GB
- features_train_S2_R: 140.7 s, peak RSS 3.264 GB
- features_train_S2_R_nocat: 133.2 s, peak RSS 2.889 GB
- features_train_S2_S: 12.5 s, peak RSS 1.467 GB
- features_train_S2_V: 3.4 s, peak RSS 0.741 GB
- features_val_S3_L: 32.9 s, peak RSS 3.03 GB
- features_val_S3_R: 227.9 s, peak RSS 3.857 GB
- features_val_S3_R_nocat: 213.7 s, peak RSS 3.193 GB
- features_val_S3_S: 16.9 s, peak RSS 1.566 GB
- features_val_S3_V: 3.3 s, peak RSS 1.316 GB
- index_dev: 9.3 s, peak RSS 1.857 GB
- kmeans: 6.2 s, peak RSS 1.663 GB
- lattice: 1788.8 s, peak RSS 11.142 GB
- leak_diag: 23.3 s, peak RSS 1.303 GB
- registry_check: 2.8 s, peak RSS 0.675 GB
- run_e1: 219.8 s, peak RSS 8.51 GB
- run_rcpt: 307.5 s, peak RSS 8.555 GB
- run_ref: 0.1 s, peak RSS 0.688 GB
- run_s: 160.9 s, peak RSS 8.789 GB
- run_top: 206.1 s, peak RSS 9.526 GB
- tune_e1: 896.0 s, peak RSS 5.428 GB
- tune_rcpt: 960.0 s, peak RSS 6.32 GB
- tune_ref: 0.1 s, peak RSS 0.688 GB
- tune_s: 649.6 s, peak RSS 6.86 GB
- tune_top: 890.8 s, peak RSS 8.022 GB

## Notes

- Seeds 23 and 42 are descriptive; seed 17 is the headline.
- The test (if this is the test report) scored the boosters that scored val: no retraining, no tuning on the test origins.
