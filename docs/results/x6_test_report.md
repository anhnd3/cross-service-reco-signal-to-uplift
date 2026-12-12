# X6 on test: long lookback, reviews, receipts, pseudo-sectors and a source lattice (XGBoost-GPU, seed 17 headline, GPU bootstrap)

Prereg: `docs/prereg/a1_x6_signal_ext.md` (tag `a1-x6-prereg`). 1000 paired user-cluster replicates (torch GPU, seed 17); MME = +5%. E1 is the only confirmatory family (Holm over 3 outcomes); E2, E3, E4 and every subgroup, secondary and difference are descriptive. No claim is stated from a CI that contains 0.

`q5` and `q5p` are the X5 arms as saved (params, boosters, predictions; no rescoring): the identity checks of section 10 passed (`artifacts/x6/reuse_check.json`).

Val result for reference (headline A1, r_L): +9.1% [+4.7%, +13.6%].

## E1 (PRIMARY): r_L = AP(Q5L) / AP(Q2L) - 1, Holm over A1, B1, B2

Q2L = Q2 + L(target); Q5L = Q5 + V + L(target) + L(sources). The signal persists with a long lookback only if r_L >= +5% and the lower bound of the 95% CI > 0.

| Outcome | AP Q2L | AP Q5L | r_L [95% CI] | 90% CI | p | p Holm | reading | persists (r >= 5%, lb > 0) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 (headline) | 0.02292 | 0.02378 | +3.8% [-1.0%, +8.8%] | [-0.3%, +8.0%] | 0.136 | 0.136 | inconclusive | no |
| B1 | 0.02130 | 0.02208 | +3.7% [+1.9%, +5.3%] | [+2.2%, +5.0%] | 0.001 | 0.003 | improvement below MME | no |
| B2 | 0.03833 | 0.04045 | +5.5% [+4.3%, +6.8%] | [+4.4%, +6.6%] | 0.001 | 0.003 | improvement, point >= MME (lower bound < MME) | yes |

### E1 secondary (descriptive, outside Holm)

| Outcome | r_short = AP(Q5)/AP(Q2) - 1 | r_L - r_short (points) | r_L naive | r_L never | r_L lapsed | r_L true-first |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | +8.4% [+2.5%, +13.4%] | -4.6 [-8.9, +0.3] | +17.9% [+14.1%, +22.4%] | +50.5% [+39.9%, +66.6%] | +3.4% [-2.1%, +9.4%] | +6.3% [+0.7%, +12.7%] |
| B1 | +2.4% [+0.8%, +4.0%] | +1.2 [-0.7, +3.0] | +23.5% [+16.5%, +33.2%] | +21.7% [+8.1%, +37.9%] | +19.5% [+9.5%, +36.3%] | +3.7% [+1.8%, +5.4%] |
| B2 | +2.8% [+1.8%, +3.8%] | +2.7 [+1.6, +3.9] | +21.6% [+12.1%, +34.8%] | +58.9% [+4.4%, +122.2%] | +21.7% [+11.9%, +35.6%] | +4.8% [+3.4%, +6.1%] |

Non-stationarity of L (descriptive, same bootstrap, no extra fits): the gain of the long windows over the arm without them.

| Outcome | AP(Q2L)/AP(Q2) - 1 | AP(Q5L)/AP(Q5) - 1 |
| --- | --- | --- |
| A1 | +16.0% [+11.0%, +20.8%] | +11.0% [+6.7%, +15.3%] |
| B1 | +2.6% [+0.5%, +4.6%] | +3.8% [+2.0%, +5.7%] |
| B2 | -0.4% [-1.3%, +0.6%] | +2.3% [+1.4%, +3.1%] |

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
| 1264 (S3) | 57,272,539 rows / 67,752 users | 33,119,441 rows / 52,285 users | 52,384,660 rows / 866,902 users | 32,235,585 rows / 537,422 users | 225,109 rows / 63,626 users | 599,831 rows / 137,846 users | 156,600,652 rows / 1,234,232 users |
| 1271 (S3) | 60,323,456 rows / 68,966 users | 35,722,361 rows / 53,155 users | 52,859,151 rows / 892,338 users | 34,685,798 rows / 558,922 users | 223,609 rows / 62,966 users | 585,688 rows / 136,268 users | 157,083,172 rows / 1,230,930 users |
| 1278 (S3) | 71,982,722 rows / 72,443 users | 38,197,017 rows / 54,494 users | 54,329,346 rows / 910,133 users | 36,829,157 rows / 580,039 users | 223,492 rows / 62,473 users | 569,245 rows / 134,221 users | 157,814,032 rows / 1,230,899 users |
| 1285 (S3) | 81,974,066 rows / 75,473 users | 40,719,175 rows / 55,801 users | 55,588,624 rows / 921,822 users | 38,906,272 rows / 601,597 users | 215,042 rows / 60,436 users | 564,152 rows / 133,323 users | 155,792,012 rows / 1,228,220 users |
| 1292 (S3) | 91,213,332 rows / 77,288 users | 43,157,587 rows / 56,868 users | 56,725,497 rows / 928,969 users | 40,859,094 rows / 619,622 users | 207,469 rows / 58,176 users | 555,757 rows / 132,700 users | 155,413,208 rows / 1,224,836 users |

## E2 (descriptive): receipts, r_R = AP(Q5 + P + R*) / AP(Q5 + P) - 1

Primary receipts block **R** (decided by the registered diagnostic, `docs/results/x6_leak_diagnostic.md`); sensitivity arm R_nocat. No "adds value" claim is made; p is unadjusted.

Diagnostic: 24.77% of the A1 positives against 12.34% of the negatives, RR 2.01 [1.92, 2.09] -> R is primary.

| Outcome | r_R, primary (R) [95% CI] | 90% CI | p (unadjusted) | reading | persists-style rule (descriptive) |
| --- | --- | --- | --- | --- | --- |
| A1 | +3.8% [-0.5%, +7.5%] | [+0.4%, +7.0%] | 0.070 | inconclusive | no |
| B1 | -0.2% [-1.8%, +1.2%] | [-1.6%, +1.0%] | 0.730 | inconclusive; practically equivalent (90% CI inside +-MME) | no |
| B2 | +0.4% [-0.3%, +0.9%] | [-0.2%, +0.9%] | 0.296 | inconclusive; practically equivalent (90% CI inside +-MME) | no |

Sensitivity arm (R_nocat):

| Outcome | r_R [95% CI] | 90% CI | p (unadjusted) | reading | rule |
| --- | --- | --- | --- | --- | --- |
| A1 | +5.4% [+2.2%, +8.6%] | [+2.7%, +8.1%] | 0.001 | improvement, point >= MME (lower bound < MME) | yes |
| B1 | +2.5% [+0.9%, +4.1%] | [+1.2%, +3.8%] | 0.004 | improvement below MME; practically equivalent (90% CI inside +-MME) | no |
| B2 | +0.6% [-0.0%, +1.2%] | [+0.1%, +1.1%] | 0.062 | inconclusive; practically equivalent (90% CI inside +-MME) | no |

| Outcome | share of rows with a receipt in W | r_R naive | r_R with receipt | r_R without receipt | gain share on matched (n_m_*) / category columns |
| --- | --- | --- | --- | --- | --- |
| A1 | 88.3% | +9.1% [+4.2%, +14.5%] | +3.9% [-0.4%, +7.7%] | -13.0% [-50.4%, +79.5%] | 6.6% / 4.4% |
| B1 | 88.5% | +3.5% [-5.4%, +11.2%] | -0.0% [-1.6%, +1.6%] | -4.8% [-14.9%, +4.2%] | 1.6% / 3.8% |
| B2 | 86.0% | -1.1% [-6.0%, +3.4%] | +0.3% [-0.3%, +0.9%] | +2.1% [-2.8%, +8.9%] | 0.9% / 2.1% |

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
| 1264 (S3) | 253,651,362 | 1,319,867 | 0 |
| 1271 (S3) | 256,063,808 | 1,325,332 | 0 |
| 1278 (S3) | 256,716,530 | 1,330,799 | 0 |
| 1285 (S3) | 258,018,108 | 1,335,337 | 0 |
| 1292 (S3) | 260,913,452 | 1,338,819 | 0 |

## E3 (descriptive, sensitivity): pseudo-sectors, r_S = AP(Q5 + P + S) / AP(Q5 + P) - 1

| Outcome | r_S [95% CI] | 90% CI | p (unadjusted) | reading | r_S naive | r_S with payments |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | +0.2% [-2.3%, +2.2%] | [-1.9%, +1.8%] | 0.998 | inconclusive; practically equivalent (90% CI inside +-MME) | +1.3% [-1.5%, +5.3%] | +0.2% [-2.3%, +2.2%] |
| B1 | -0.4% [-2.0%, +1.0%] | [-1.8%, +0.8%] | 0.498 | inconclusive; practically equivalent (90% CI inside +-MME) | +1.6% [-4.5%, +8.8%] | -0.4% [-2.0%, +1.0%] |
| B2 | -0.6% [-1.2%, -0.1%] | [-1.1%, -0.2%] | 0.016 | negative; practically equivalent (90% CI inside +-MME) | +2.0% [-3.6%, +10.7%] | -0.7% [-1.2%, -0.2%] |

Cluster sizes (K = 32, sha256 `98f5908767ec`): [1651, 2632, 1648, 1082, 1358, 2138, 2566, 1389, 609, 1374, 10395, 14986, 465, 2207, 1662, 713, 4461, 414, 8323, 8561, 1418, 1666, 2148, 450, 2228, 1131, 2674, 8883, 7585, 1471, 2069, 1387]

## E4 (descriptive): source lattice, exact Shapley values of macro AP over the 5 units (conditional on the shared `act__*` block)

### A1: base AP(Q2L-node) 0.02159, all units 0.02503, difference +0.00344 (bootstrap mode: **full**)

| unit | Shapley value | share of the total | 95% CI |
| --- | --- | --- | --- |
| U1 | +0.00031 | 9.0% | [-0.00021, +0.00092] |
| U2 | +0.00034 | 10.0% | [-0.00031, +0.00092] |
| U3 | +0.00026 | 7.6% | [-0.00004, +0.00058] |
| U4 | +0.00111 | 32.2% | [+0.00043, +0.00184] |
| U5 | +0.00142 | 41.3% | [+0.00074, +0.00211] |

| contrast | value | 95% CI |
| --- | --- | --- |
| top_minus_U1 | +0.00074 | [+0.00008, +0.00141] |
| top_minus_U2 | +0.00080 | [-0.00010, +0.00167] |
| top_minus_U3 | +0.00037 | [-0.00015, +0.00092] |
| top_minus_U4 | +0.00071 | [-0.00003, +0.00142] |
| top_minus_U5 | +0.00113 | [+0.00032, +0.00191] |
| base_plus_U1 | +0.00012 | [-0.00073, +0.00104] |
| base_plus_U2 | +0.00038 | [-0.00048, +0.00108] |
| base_plus_U3 | +0.00015 | [-0.00047, +0.00068] |
| base_plus_U4 | +0.00179 | [+0.00072, +0.00290] |
| base_plus_U5 | +0.00220 | [+0.00125, +0.00321] |

Shapley interaction index (positive = synergy, negative = redundancy) and plain pairwise term, pairs of units:

| pair | interaction index | pairwise v(ij)-v(i)-v(j)+v(base) |
| --- | --- | --- |
| U1-U2 | +0.000702 | +0.000433 |
| U1-U3 | -0.000054 | +0.000135 |
| U1-U4 | -0.000222 | -0.000238 |
| U1-U5 | +0.000195 | -0.000045 |
| U2-U3 | +0.000138 | +0.000062 |
| U2-U4 | +0.000041 | -0.000211 |
| U2-U5 | -0.000466 | -0.001106 |
| U3-U4 | +0.000013 | +0.000140 |
| U3-U5 | +0.000119 | -0.000221 |
| U4-U5 | -0.000915 | -0.001342 |

### B1: base AP(Q2L-node) 0.02058, all units 0.02180, difference +0.00123 (bootstrap mode: **full**)

| unit | Shapley value | share of the total | 95% CI |
| --- | --- | --- | --- |
| U1 | +0.00012 | 9.8% | [-0.00006, +0.00030] |
| U2 | +0.00029 | 23.3% | [+0.00007, +0.00051] |
| U3 | -0.00003 | -2.1% | [-0.00012, +0.00007] |
| U4 | +0.00036 | 29.5% | [+0.00017, +0.00058] |
| U5 | +0.00048 | 39.4% | [+0.00030, +0.00068] |

| contrast | value | 95% CI |
| --- | --- | --- |
| top_minus_U1 | +0.00082 | [+0.00042, +0.00127] |
| top_minus_U2 | +0.00071 | [+0.00034, +0.00107] |
| top_minus_U3 | +0.00006 | [-0.00024, +0.00036] |
| top_minus_U4 | +0.00057 | [+0.00022, +0.00094] |
| top_minus_U5 | +0.00047 | [+0.00012, +0.00086] |
| base_plus_U1 | -0.00009 | [-0.00036, +0.00018] |
| base_plus_U2 | +0.00029 | [-0.00004, +0.00064] |
| base_plus_U3 | +0.00015 | [-0.00006, +0.00040] |
| base_plus_U4 | +0.00052 | [+0.00019, +0.00087] |
| base_plus_U5 | +0.00101 | [+0.00072, +0.00142] |

Shapley interaction index (positive = synergy, negative = redundancy) and plain pairwise term, pairs of units:

| pair | interaction index | pairwise v(ij)-v(i)-v(j)+v(base) |
| --- | --- | --- |
| U1-U2 | +0.000281 | -0.000090 |
| U1-U3 | +0.000252 | +0.000061 |
| U1-U4 | +0.000264 | -0.000094 |
| U1-U5 | +0.000107 | -0.000410 |
| U2-U3 | +0.000080 | -0.000150 |
| U2-U4 | +0.000078 | -0.000296 |
| U2-U5 | -0.000028 | -0.000548 |
| U3-U4 | -0.000049 | +0.000036 |
| U3-U5 | -0.000380 | -0.000803 |
| U4-U5 | -0.000244 | -0.000620 |

### B2: base AP(Q2L-node) 0.03869, all units 0.04124, difference +0.00255 (bootstrap mode: **full**)

| unit | Shapley value | share of the total | 95% CI |
| --- | --- | --- | --- |
| U1 | +0.00188 | 73.6% | [+0.00162, +0.00216] |
| U2 | +0.00001 | 0.6% | [-0.00022, +0.00027] |
| U3 | -0.00011 | -4.3% | [-0.00020, -0.00001] |
| U4 | +0.00026 | 10.2% | [+0.00009, +0.00046] |
| U5 | +0.00051 | 19.9% | [+0.00037, +0.00064] |

| contrast | value | 95% CI |
| --- | --- | --- |
| top_minus_U1 | +0.00242 | [+0.00194, +0.00288] |
| top_minus_U2 | -0.00036 | [-0.00074, +0.00007] |
| top_minus_U3 | -0.00010 | [-0.00038, +0.00019] |
| top_minus_U4 | +0.00036 | [+0.00006, +0.00070] |
| top_minus_U5 | +0.00205 | [+0.00162, +0.00251] |
| base_plus_U1 | +0.00138 | [+0.00104, +0.00174] |
| base_plus_U2 | +0.00102 | [+0.00066, +0.00139] |
| base_plus_U3 | +0.00068 | [+0.00047, +0.00092] |
| base_plus_U4 | +0.00004 | [-0.00034, +0.00042] |
| base_plus_U5 | -0.00003 | [-0.00043, +0.00036] |

Shapley interaction index (positive = synergy, negative = redundancy) and plain pairwise term, pairs of units:

| pair | interaction index | pairwise v(ij)-v(i)-v(j)+v(base) |
| --- | --- | --- |
| U1-U2 | -0.000603 | -0.000841 |
| U1-U3 | -0.000430 | -0.000659 |
| U1-U4 | +0.000816 | +0.001315 |
| U1-U5 | +0.001259 | +0.000885 |
| U2-U3 | -0.000581 | -0.001144 |
| U2-U4 | -0.000526 | -0.000994 |
| U2-U5 | +0.000328 | -0.000845 |
| U3-U4 | -0.000114 | -0.000735 |
| U3-U5 | +0.000351 | -0.001015 |
| U4-U5 | +0.000145 | +0.000042 |


## AP by seed (seeds 23 and 42 are robustness only)

| Outcome | seed | q2 | q2l | q5 | q5l | q5p | q5pr | q5prs | q5ps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 17 | 0.01976 | 0.02292 | 0.02142 | 0.02378 | 0.02282 | 0.02369 | 0.02404 | 0.02285 |
| A1 | 23 | 0.02028 | 0.02102 | 0.02157 | 0.02415 | 0.02256 | 0.02285 | 0.02297 | 0.02242 |
| A1 | 42 | 0.01930 | 0.02035 | 0.02159 | 0.02353 | 0.02325 | 0.02363 | 0.02401 | 0.02316 |
| B1 | 17 | 0.02077 | 0.02130 | 0.02127 | 0.02208 | 0.02056 | 0.02051 | 0.02108 | 0.02047 |
| B1 | 23 | 0.02073 | 0.02168 | 0.02116 | 0.02193 | 0.02063 | 0.02056 | 0.02100 | 0.02047 |
| B1 | 42 | 0.02047 | 0.02120 | 0.02104 | 0.02179 | 0.01982 | 0.02065 | 0.02088 | 0.02056 |
| B2 | 17 | 0.03847 | 0.03833 | 0.03955 | 0.04045 | 0.04083 | 0.04097 | 0.04108 | 0.04057 |
| B2 | 23 | 0.03863 | 0.03818 | 0.03958 | 0.04071 | 0.04096 | 0.04174 | 0.04163 | 0.04106 |
| B2 | 42 | 0.03827 | 0.03925 | 0.03977 | 0.04053 | 0.04074 | 0.04155 | 0.04131 | 0.04069 |

## Counts of rows and positives per subgroup (seed-17 rows)

- A1: all 7,275,364 rows / 13,501 positives; naive 7,123,628 / 10,419, true_first 7,135,054 / 11,513, never 6,787,459 / 7,710, lapsed 336,169 / 2,709, rcpt 6,426,494 / 13,303, no_rcpt 848,870 / 198, pay 6,939,904 / 13,454, no_pay 335,460 / 47, rev 75,814 / 255, no_rev 7,199,550 / 13,246, rcpt_s 6,399,667 / 13,285, no_rcpt_s 875,697 / 216
- B1: all 7,030,319 rows / 33,700 positives; naive 3,070,633 / 6,498, true_first 6,856,147 / 30,989, never 2,062,046 / 3,708, lapsed 1,008,587 / 2,790, rcpt 6,221,065 / 31,753, no_rcpt 809,254 / 1,947, pay 6,711,597 / 33,168, no_pay 318,722 / 532, rev 69,514 / 751, no_rev 6,960,805 / 32,949, rcpt_s 6,195,359 / 31,693, no_rcpt_s 834,960 / 2,007
- B2: all 5,427,907 rows / 68,068 positives; naive 935,298 / 3,226, true_first 5,087,478 / 57,739, never 272,381 / 408, lapsed 662,917 / 2,818, rcpt 4,667,929 / 64,131, no_rcpt 759,978 / 3,937, pay 5,123,873 / 66,478, no_pay 304,034 / 1,590, rev 41,626 / 948, no_rev 5,386,281 / 67,120, rcpt_s 4,644,627 / 63,983, no_rcpt_s 783,280 / 4,085

## Cost

GPU-hours so far (tuning + fits): 1.28; stage wall times and peak RSS (each timed stage ran alone): 
- check_reuse: 7.3 s, peak RSS 3.565 GB
- coverage_check: 3.1 s, peak RSS 0.675 GB
- decide: 2.8 s, peak RSS 0.674 GB
- e0a: 5.5 s, peak RSS 1.199 GB
- e0b: 2848.1 s, peak RSS 12.979 GB
- features_test_S3_L: 64.5 s, peak RSS 3.038 GB
- features_test_S3_R: 440.6 s, peak RSS 3.989 GB
- features_test_S3_R_nocat: 394.8 s, peak RSS 3.432 GB
- features_test_S3_S: 27.1 s, peak RSS 1.637 GB
- features_test_S3_V: 4.0 s, peak RSS 1.31 GB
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
- index_full: 9.5 s, peak RSS 2.041 GB
- kmeans: 6.2 s, peak RSS 1.663 GB
- lattice: 1788.8 s, peak RSS 11.142 GB
- leak_diag: 23.3 s, peak RSS 1.303 GB
- registry_check: 2.8 s, peak RSS 0.675 GB
- report_test: 1402.4 s, peak RSS 9.805 GB
- report_val: 1008.7 s, peak RSS 6.184 GB
- run_e1: 219.8 s, peak RSS 8.51 GB
- run_rcpt: 307.5 s, peak RSS 8.555 GB
- run_ref: 0.1 s, peak RSS 0.688 GB
- run_s: 160.9 s, peak RSS 8.789 GB
- run_top: 206.1 s, peak RSS 9.526 GB
- test_e1: 180.9 s, peak RSS 7.133 GB
- test_lattice: 1817.6 s, peak RSS 11.234 GB
- test_rcpt: 255.9 s, peak RSS 7.303 GB
- test_ref: 0.1 s, peak RSS 0.688 GB
- test_s: 137.1 s, peak RSS 7.468 GB
- test_top: 166.6 s, peak RSS 8.328 GB
- tune_e1: 896.0 s, peak RSS 5.428 GB
- tune_rcpt: 960.0 s, peak RSS 6.32 GB
- tune_ref: 0.1 s, peak RSS 0.688 GB
- tune_s: 649.6 s, peak RSS 6.86 GB
- tune_top: 890.8 s, peak RSS 8.022 GB

## E0b (descriptive re-analysis of the already saved core predictions; the test was read before)

# E0 table, test origins

Labels of the existing S3 sample tables (descriptive, not new test evidence).

All numbers are descriptive; no E0 result changes any choice of E1 to E4. `returning` = a qualifying target outcome (A1 retail `order`, B1 marketplace `clickout`, B2 offers `clickout`) in the history files before day 1082 (retail from 730, marketplace from 516, offers from 1022: the B2 audit is weak). `never` / `lapsed` split the `naive` cohort by the existence of a target-domain event of any action before c - W in all available history.

## A1

| split | rows | positives | returning share of rows | returning share of positives | positives returning / true-first | rate returning | rate true-first |
| --- | --- | --- | --- | --- | --- | --- | --- |
| test | 7,275,364 | 13,501 | 1.93% | 14.72% | 1,988 / 11,513 | 1.42% | 0.16% |

| split | naive rows | naive positives | naive rate | never share of naive | rate never | positives never | lapsed share of naive | rate lapsed | positives lapsed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test | 7,123,628 | 10,419 | 0.15% | 95.28% | 0.11% | 7,710 | 4.72% | 0.81% | 2,709 |

## B1

| split | rows | positives | returning share of rows | returning share of positives | positives returning / true-first | rate returning | rate true-first |
| --- | --- | --- | --- | --- | --- | --- | --- |
| test | 7,030,319 | 33,700 | 2.48% | 8.04% | 2,711 / 30,989 | 1.56% | 0.45% |

| split | naive rows | naive positives | naive rate | never share of naive | rate never | positives never | lapsed share of naive | rate lapsed | positives lapsed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test | 3,070,633 | 6,498 | 0.21% | 67.15% | 0.18% | 3,708 | 32.85% | 0.28% | 2,790 |

## B2

| split | rows | positives | returning share of rows | returning share of positives | positives returning / true-first | rate returning | rate true-first |
| --- | --- | --- | --- | --- | --- | --- | --- |
| test | 5,427,907 | 68,068 | 6.27% | 15.17% | 10,329 / 57,739 | 3.03% | 1.13% |

| split | naive rows | naive positives | naive rate | never share of naive | rate never | positives never | lapsed share of naive | rate lapsed | positives lapsed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test | 935,298 | 3,226 | 0.34% | 29.12% | 0.15% | 408 | 70.88% | 0.43% | 2,818 |

### Core predictions re-analysed on val (run `20261129-140148_a1-ladder-s3_96808d5`, manifest sha256 `b7603ea3af35`)

Descriptive re-analysis of stored scores (no model trained): r = AP(Q5) / AP(Q2) - 1, paired user-cluster bootstrap on the CPU, 1000 replicates, seed 17, percentile 95% CI; read by the CI against 0 only, no Holm family, no classification.

| outcome | rows / positives | returning rows / positives | r (all) | r naive (K1) | interaction naive - non-naive (points) | r true-first | r naive, true-first | interaction, true-first (points) | r never | r lapsed | never - lapsed (points) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 4,235,198 / 10,087 | 88,567 / 1,854 | +7.7% [+3.9%, +10.9%] | +31.0% [+22.8%, +37.7%] | +29.4 [+20.0, +37.7] | +8.3% [+3.9%, +12.3%] | +31.4% [+20.9%, +39.7%] | +28.9 [+17.2, +39.3] | +31.8% [+19.3%, +40.9%] | +13.6% [+6.0%, +25.1%] | +18.2 [+0.9, +29.0] |
| B1 | 4,114,533 / 18,203 | 110,553 / 1,785 | +2.3% [+0.7%, +3.8%] | +9.3% [+5.5%, +13.3%] | +7.1 [+3.1, +11.3] | +2.5% [+0.7%, +4.2%] | +9.1% [+5.1%, +13.3%] | +6.7 [+2.5, +11.2] | +10.0% [+4.8%, +15.7%] | +9.2% [+2.1%, +17.1%] | +0.8 [-8.5, +9.4] |
| B2 | 3,254,563 / 59,553 | 230,332 / 10,673 | +1.7% [+1.0%, +2.4%] | +16.1% [+4.4%, +23.7%] | +14.4 [+2.7, +22.1] | +1.9% [+1.1%, +2.7%] | +18.4% [+9.6%, +25.4%] | +16.5 [+7.4, +23.6] | +30.4% [-6.3%, +63.6%] | +9.3% [+0.6%, +17.6%] | +21.1 [-16.7, +54.9] |

### Core predictions re-analysed on test (run `20261203-144104_a1-ladder-s3_90717d3`, manifest sha256 `1cf0a2860a3a`)

Descriptive re-analysis of stored scores (no model trained): r = AP(Q5) / AP(Q2) - 1, paired user-cluster bootstrap on the CPU, 1000 replicates, seed 17, percentile 95% CI; read by the CI against 0 only, no Holm family, no classification.

| outcome | rows / positives | returning rows / positives | r (all) | r naive (K1) | interaction naive - non-naive (points) | r true-first | r naive, true-first | interaction, true-first (points) | r never | r lapsed | never - lapsed (points) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 7,275,364 / 13,501 | 140,310 / 1,988 | +10.5% [+6.4%, +15.2%] | +40.1% [+34.7%, +46.5%] | +36.4 [+28.3, +44.6] | +11.9% [+7.0%, +17.5%] | +42.4% [+36.2%, +49.3%] | +37.3 [+27.9, +46.6] | +44.5% [+38.0%, +52.5%] | +17.7% [+6.7%, +30.3%] | +26.8 [+12.5, +40.4] |
| B1 | 7,030,319 / 33,700 | 174,172 / 2,711 | +2.6% [+1.3%, +3.9%] | +6.5% [-3.2%, +16.6%] | +4.0 [-5.4, +14.8] | +2.7% [+1.2%, +4.1%] | +7.3% [-2.5%, +18.9%] | +4.7 [-4.8, +16.4] | +3.0% [-10.6%, +15.2%] | +16.6% [-7.8%, +49.6%] | -13.7 [-50.2, +12.1] |
| B2 | 5,427,907 / 68,068 | 340,429 / 10,329 | +2.0% [+1.2%, +2.8%] | +11.8% [-7.5%, +23.8%] | +9.8 [-9.3, +21.8] | +2.1% [+1.1%, +3.0%] | +12.5% [-7.4%, +24.7%] | +10.5 [-9.7, +22.5] | -5.9% [-26.4%, +76.8%] | +3.1% [-13.7%, +13.7%] | -9.0 [-31.0, +73.9] |


## Notes

- Seeds 23 and 42 are descriptive; seed 17 is the headline.
- The test (if this is the test report) scored the boosters that scored val: no retraining, no tuning on the test origins.

## Deviations

- E0b crashed in the queue on a reader/format mismatch of `configs/x6/core_runs.json` (TypeError: the free-text `note` key was read as a run). Fixed after the queue with commit 5fbcced (no analysis change). E0b (first attempt killed by the 12 GB memory guard, rerun once at 28 GB, the registered retry rule) and this test report were re-run on the saved predictions with no refit and no rescoring. All previously reported numbers are unchanged (verified by diff against the pre-E0b report); the "r_L never", "r_L lapsed" and "r_L true-first" cells of the E1 secondary table were filled by this re-run, and the E0b section and the cost lines for `e0b` and `report_test` were added.
