# X5 leakage diagnostic (amendment 1) and the primary-block decision

Registered in `docs/prereg/a1_x5_amendment_1.md` (tag `a1-x5-amend1`) before any X5 result. Train origins 1150 to 1220 only, tier S2, no model, no val / gap / test origin. A1 uses the 8 retail-catalogue brands, B2 (descriptive) the 5,683 offers-catalogue brands.

## Decision: **P** is the primary block

A1: 24.54% of the positives and 15.99% of the negatives have a retail-brand payment in the last 24 h before origin - g: RR 1.53 [1.46, 1.60] does not meet the registered rule (RR >= 3 and lower bound >= 2): P stays the primary block, P_noretail is the sensitivity arm

Rule: RR(c24) >= 3 and 95% CI lower bound >= 2 -> P_noretail primary. Origins 1150..1220 (11), payments of days 1089..1233, 1000 user-cluster bootstrap replicates (seed 17), percentile 95% CI. Wall time 8.8 s.

## A1 (retail brands): 7,085 positive and 2,566,641 negative rows, 319,970 users

p = order time (positives) or a matched random time point (negatives); c = origin - 12 h. Share = rows with at least one payment at a brand of the set in the window.

| window | positives k / n | share pos | negatives k / n | share neg | risk ratio [95% CI] |
| --- | --- | --- | --- | --- | --- |
| [c-24h, c) (**decision**) | 1,739 / 7,085 | 24.54% | 410,510 / 2,566,641 | 15.99% | 1.53 [1.46, 1.60] |
| [c-48h, c) | 2,907 / 7,085 | 41.03% | 681,130 / 2,566,641 | 26.54% | 1.55 [1.50, 1.59] |
| [p-24h, p) | 1,680 / 7,085 | 23.71% | 418,486 / 2,566,641 | 16.30% | 1.45 [1.37, 1.54] |
| [p-48h, p) | 2,715 / 7,085 | 38.32% | 674,552 / 2,566,641 | 26.28% | 1.46 [1.40, 1.52] |
| [p-24h, p) and < c | 22 / 7,085 | 0.31% | 4,760 / 2,566,641 | 0.19% | 1.67 [1.02, 2.36] |
| [p-48h, p) and < c | 139 / 7,085 | 1.96% | 32,475 / 2,566,641 | 1.27% | 1.55 [1.30, 1.80] |

Gap p - (last payment at a brand of the set before c, within 60 days), hours; rows that have one:

| group | n | p5 | p25 | p50 | p75 | p95 | bins [h) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| positives (to the order) | 6,822 | 75 | 179 | 286 | 402 | 919 | [12,24): 22, [24,48): 117, [48,72): 171, [72,168): 1247, [168,720): 4665, [720,inf): 600 |
| negatives (to the matched point) | 2,161,031 | 86 | 209 | 335 | 554 | 1235 | [12,24): 4760, [24,48): 27715, [48,72): 45629, [72,168): 298101, [168,720): 1414108, [720,inf): 370718 |

## B2 (offers brands): 45,535 positive and 2,021,945 negative rows, 276,097 users

p = order time (positives) or a matched random time point (negatives); c = origin - 12 h. Share = rows with at least one payment at a brand of the set in the window.

| window | positives k / n | share pos | negatives k / n | share neg | risk ratio [95% CI] |
| --- | --- | --- | --- | --- | --- |
| [c-24h, c) (**decision**) | 21,097 / 45,535 | 46.33% | 683,646 / 2,021,945 | 33.81% | 1.37 [1.35, 1.39] |
| [c-48h, c) | 28,699 / 45,535 | 63.03% | 959,881 / 2,021,945 | 47.47% | 1.33 [1.32, 1.34] |
| [p-24h, p) | 22,614 / 45,535 | 49.66% | 691,173 / 2,021,945 | 34.18% | 1.45 [1.43, 1.47] |
| [p-48h, p) | 29,686 / 45,535 | 65.19% | 950,350 / 2,021,945 | 47.00% | 1.39 [1.37, 1.40] |
| [p-24h, p) and < c | 382 / 45,535 | 0.84% | 10,868 / 2,021,945 | 0.54% | 1.56 [1.39, 1.73] |
| [p-48h, p) and < c | 1,935 / 45,535 | 4.25% | 60,975 / 2,021,945 | 3.02% | 1.41 [1.35, 1.47] |

Gap p - (last payment at a brand of the set before c, within 60 days), hours; rows that have one:

| group | n | p5 | p25 | p50 | p75 | p95 | bins [h) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| positives (to the order) | 44,503 | 52 | 138 | 235 | 330 | 643 | [12,24): 382, [24,48): 1553, [48,72): 2108, [72,168): 10533, [168,720): 28145, [720,inf): 1782 |
| negatives (to the matched point) | 1,855,122 | 60 | 160 | 269 | 387 | 1028 | [12,24): 10868, [24,48): 50107, [48,72): 70427, [72,168): 368914, [168,720): 1168851, [720,inf): 185955 |

Reading: only the A1 `c24` line decides. The order-anchored lines (`o*`) show whether payments at these brands pile up just before the order (for positives) compared with a random time point; the lines cut at c are what a feature can see. B2 is descriptive.
