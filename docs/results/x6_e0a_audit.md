# X6 E0a: label and cohort audit (train and val)

Registered in `docs/prereg/a1_x6_signal_ext.md` section 5 (tag `a1-x6-prereg`). No model; train = S2 sample tables of the origins 1150 to 1220, val = S3 sample tables of 1235 to 1249; no test or gap origin.

All numbers are descriptive; no E0 result changes any choice of E1 to E4. `returning` = a qualifying target outcome (A1 retail `order`, B1 marketplace `clickout`, B2 offers `clickout`) in the history files before day 1082 (retail from 730, marketplace from 516, offers from 1022: the B2 audit is weak). `never` / `lapsed` split the `naive` cohort by the existence of a target-domain event of any action before c - W in all available history.

## A1

| split | rows | positives | returning share of rows | returning share of positives | positives returning / true-first | rate returning | rate true-first |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 2,573,726 | 7,085 | 2.63% | 26.55% | 1,881 / 5,204 | 2.78% | 0.21% |
| val | 4,235,198 | 10,087 | 2.09% | 18.38% | 1,854 / 8,233 | 2.09% | 0.20% |

| split | naive rows | naive positives | naive rate | never share of naive | rate never | positives never | lapsed share of naive | rate lapsed | positives lapsed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 2,527,290 | 5,884 | 0.23% | 95.75% | 0.17% | 3,999 | 4.25% | 1.75% | 1,885 |
| val | 4,148,979 | 7,785 | 0.19% | 95.68% | 0.14% | 5,725 | 4.32% | 1.15% | 2,060 |

## B1

| split | rows | positives | returning share of rows | returning share of positives | positives returning / true-first | rate returning | rate true-first |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 2,520,315 | 12,596 | 3.26% | 13.21% | 1,664 / 10,932 | 2.02% | 0.45% |
| val | 4,114,533 | 18,203 | 2.69% | 9.81% | 1,785 / 16,418 | 1.61% | 0.41% |

| split | naive rows | naive positives | naive rate | never share of naive | rate never | positives never | lapsed share of naive | rate lapsed | positives lapsed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 1,283,017 | 2,476 | 0.19% | 77.99% | 0.16% | 1,601 | 22.01% | 0.31% | 875 |
| val | 1,825,144 | 3,111 | 0.17% | 72.28% | 0.14% | 1,825 | 27.72% | 0.25% | 1,286 |

## B2

| split | rows | positives | returning share of rows | returning share of positives | positives returning / true-first | rate returning | rate true-first |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 2,067,480 | 45,535 | 9.44% | 24.12% | 10,981 / 34,554 | 5.63% | 1.85% |
| val | 3,254,563 | 59,553 | 7.08% | 17.92% | 10,673 / 48,880 | 4.63% | 1.62% |

| split | naive rows | naive positives | naive rate | never share of naive | rate never | positives never | lapsed share of naive | rate lapsed | positives lapsed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 238,960 | 1,222 | 0.51% | 40.16% | 0.25% | 244 | 59.84% | 0.68% | 978 |
| val | 510,649 | 2,403 | 0.47% | 32.29% | 0.21% | 348 | 67.71% | 0.59% | 2,055 |

## Burn-in ambiguity (descriptive)

The core `first_event` index is built from the Small files (days 1082 to 1308) only. Number of Small users whose first event in the full history (history files plus Small files, retail, marketplace and offers) is earlier than their first event in the Small files:

- **1,527,242** of 2,316,470 users (65.93%); 232,858 further users have history events only and are not in the core index.

| domain | users with a history event | users with a Small event | both | history only |
| --- | --- | --- | --- | --- |
| retail | 71,548 | 117,670 | 32,389 | 39,159 |
| marketplace | 850,223 | 1,454,851 | 638,573 | 211,650 |
| offers | 1,472,204 | 2,074,382 | 1,295,268 | 176,936 |
