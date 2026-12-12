# X6 receipts leakage diagnostic and the primary receipts-block decision

Registered in `docs/prereg/a1_x6_signal_ext.md` section 7.1 (tag `a1-x6-prereg`) before any receipts feature. Train origins 1150 to 1220 only, tier S2, no model, no val / gap / test origin. A1 uses receipts matched to the Small retail catalogue, B1 (descriptive) those matched to the marketplace catalogue; the reviews row (A1, descriptive) uses reviews at the 8 retail-catalogue brands (a review needs a prior experience, not the future order) and never changes a decision.

## Decision: **R** is the primary receipts block

A1: 24.77% of the positives and 12.34% of the negatives have a receipt matched to the retail catalogue in the last 24 h before origin - g: RR 2.01 [1.92, 2.09] does not meet the registered rule: R stays the primary receipts block, R_nocat is the sensitivity arm

Rule: A1 receipts RR(c24) >= 3 and 95% CI lower bound >= 2 -> R_nocat primary. Origins 1150..1220 (11), days 1089..1233, 1000 user-cluster bootstrap replicates (seed 17), percentile 95% CI. Wall time 20.1 s.

## A1: receipts matched to the retail catalogue: 7,085 positive and 2,566,641 negative rows, 319,970 users, 14,494,233 events

p = order time (positives) or a matched random time point (negatives); c = origin - 12 h. Share = rows with at least one event in the window.

| window | positives k / n | share pos | negatives k / n | share neg | risk ratio [95% CI] |
| --- | --- | --- | --- | --- | --- |
| [c-24h, c) (**decision**) | 1,755 / 7,085 | 24.77% | 316,832 / 2,566,641 | 12.34% | 2.01 [1.92, 2.09] |
| [c-48h, c) | 2,700 / 7,085 | 38.11% | 517,338 / 2,566,641 | 20.16% | 1.89 [1.83, 1.95] |
| [p-24h, p) | 1,627 / 7,085 | 22.96% | 300,707 / 2,566,641 | 11.72% | 1.96 [1.85, 2.08] |
| [p-48h, p) | 2,545 / 7,085 | 35.92% | 498,201 / 2,566,641 | 19.41% | 1.85 [1.77, 1.93] |
| [p-24h, p) and < c | 26 / 7,085 | 0.37% | 3,987 / 2,566,641 | 0.16% | 2.36 [1.46, 3.25] |
| [p-48h, p) and < c | 118 / 7,085 | 1.67% | 23,614 / 2,566,641 | 0.92% | 1.81 [1.48, 2.13] |

Gap p - (last event before c within 60 days), hours; rows that have one:

| group | n | p5 | p25 | p50 | p75 | p95 | bins [h) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| positives (to the order) | 6,678 | 79 | 181 | 287 | 402 | 947 | [12,24): 26, [24,48): 92, [48,72): 164, [72,168): 1177, [168,720): 4659, [720,inf): 560 |
| negatives (to the matched point) | 1,937,293 | 93 | 226 | 354 | 617 | 1308 | [12,24): 3987, [24,48): 19627, [48,72): 33543, [72,168): 237336, [168,720): 1251216, [720,inf): 391584 |

## B1 (descriptive): receipts matched to the marketplace catalogue: 12,596 positive and 2,507,719 negative rows, 314,515 users, 8,900,382 events

p = order time (positives) or a matched random time point (negatives); c = origin - 12 h. Share = rows with at least one event in the window.

| window | positives k / n | share pos | negatives k / n | share neg | risk ratio [95% CI] |
| --- | --- | --- | --- | --- | --- |
| [c-24h, c) (**decision**) | 2,167 / 12,596 | 17.20% | 304,103 / 2,507,719 | 12.13% | 1.42 [1.36, 1.47] |
| [c-48h, c) | 3,524 / 12,596 | 27.98% | 509,282 / 2,507,719 | 20.31% | 1.38 [1.34, 1.42] |
| [p-24h, p) | 2,265 / 12,596 | 17.98% | 300,190 / 2,507,719 | 11.97% | 1.50 [1.42, 1.57] |
| [p-48h, p) | 3,715 / 12,596 | 29.49% | 511,929 / 2,507,719 | 20.41% | 1.44 [1.39, 1.50] |
| [p-24h, p) and < c | 29 / 12,596 | 0.23% | 3,605 / 2,507,719 | 0.14% | 1.60 [1.07, 2.17] |
| [p-48h, p) and < c | 175 / 12,596 | 1.39% | 25,097 / 2,507,719 | 1.00% | 1.39 [1.19, 1.61] |

Gap p - (last event before c within 60 days), hours; rows that have one:

| group | n | p5 | p25 | p50 | p75 | p95 | bins [h) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| positives (to the order) | 10,868 | 83 | 201 | 313 | 468 | 1055 | [12,24): 29, [24,48): 146, [48,72): 253, [72,168): 1570, [168,720): 7565, [720,inf): 1305 |
| negatives (to the matched point) | 1,943,735 | 91 | 222 | 346 | 563 | 1238 | [12,24): 3605, [24,48): 21492, [48,72): 36759, [72,168): 242281, [168,720): 1303324, [720,inf): 336274 |

## A1, reviews at the retail-catalogue brands (descriptive only): reviews at the 8 retail-catalogue brands (descriptive only): 7,085 positive and 2,566,641 negative rows, 319,970 users, 9,069 events

p = order time (positives) or a matched random time point (negatives); c = origin - 12 h. Share = rows with at least one event in the window.

| window | positives k / n | share pos | negatives k / n | share neg | risk ratio [95% CI] |
| --- | --- | --- | --- | --- | --- |
| [c-24h, c) (**decision**) | 3 / 7,085 | 0.04% | 301 / 2,566,641 | 0.01% | 3.61 [0.00, 8.53] |
| [c-48h, c) | 5 / 7,085 | 0.07% | 602 / 2,566,641 | 0.02% | 3.01 [0.61, 5.75] |
| [p-24h, p) | 2 / 7,085 | 0.03% | 275 / 2,566,641 | 0.01% | 2.63 [0.00, 8.34] |
| [p-48h, p) | 4 / 7,085 | 0.06% | 554 / 2,566,641 | 0.02% | 2.62 [0.00, 6.77] |
| [p-24h, p) and < c | 0 / 7,085 | 0.00% | 7 / 2,566,641 | 0.00% | 0.00 [0.00, 0.00] |
| [p-48h, p) and < c | 1 / 7,085 | 0.01% | 29 / 2,566,641 | 0.00% | 12.49 [0.00, 46.28] |

Gap p - (last event before c within 60 days), hours; rows that have one:

| group | n | p5 | p25 | p50 | p75 | p95 | bins [h) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| positives (to the order) | 78 | 308 | 564 | 782 | 1048 | 1480 | [12,24): 0, [24,48): 1, [48,72): 0, [72,168): 0, [168,720): 31, [720,inf): 46 |
| negatives (to the matched point) | 19,062 | 242 | 568 | 930 | 1289 | 1581 | [12,24): 7, [24,48): 22, [48,72): 36, [72,168): 385, [168,720): 6304, [720,inf): 12308 |

Reading: only the A1 receipts `c24` line decides. The order-anchored lines (`o*`) show whether events pile up just before the order compared with a random time point; the lines cut at c are what a feature can see. B1 and the reviews row are descriptive.
