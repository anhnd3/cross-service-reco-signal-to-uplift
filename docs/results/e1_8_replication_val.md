# E1.8 replication Zvuk -> MegaMarket: gate G-R and R-val

*Hand-written (30/11/2026) from `docs/results/sber_probe.json` and `artifacts/m2b/sber_val.json`. Design: `docs/protocol/e1_8_replication.md`. **Val only** (origins 74 and 81); the test origins 96 and 103 are refused by the code until tag `a1-prereg` exists and were not read.*

## Setup in one paragraph

Source: Zvuk (music listening). Target: first MegaMarket order within H = 14 days. Day 0 = 2023-01-15, W = 30, B = 30, g = 0.5 d. **Population (hard rule, plan 22.2):** Zvuk users active in the window with no MegaMarket event of any type before the cutoff; no "present in MegaMarket" information is used anywhere. Arms: R1 (13 volume columns of Zvuk) and R5 (R1 + 39 listening-semantics columns, 52 in total). LightGBM, Optuna 50 trials per arm (inner-train 31 / 38, inner-val 59), seeds 17 / 23 / 42, seed 17 is the headline, paired bootstrap with 1,000 replicates. Data: Zvuk 244,673,551 rows (0 unmatched tracks), MegaMarket 196,644,020 rows. Both licences are CC BY-NC-SA 4.0 (`DATA_LICENSES.md`).

## Gate G-R: passed

| Criterion | Required | Observed |
| --- | --- | --- |
| Positives on val | >= 1,000 | **2,919** |
| Positives per val origin | >= 300 | **1,374** (origin 74), **1,545** (origin 81) |
| Common users (Zvuk and MegaMarket) with an order, dev days only | >= 5,000 | **188,845** (199,327 common users) |

Funnel check on dev days: 224,933 orders, 80.9% preceded by a view or cart of the same item, so MegaMarket `order` behaves like a purchase. Eligible users: 76,328 (origin 74) and 77,558 (origin 81); prevalence 1.80% and 1.99%. No fallback to MBD-mini is needed.

## R-val

| Item | Value |
| --- | --- |
| Comparison (primary, seed 17) | R1 (Zvuk volume) -> R5 (+ semantics) |
| AP R1 / R5 | 0.02059 / 0.02083 |
| AP of the baselines | recency 0.01980, frequency 0.01905 |
| **r = AP_R5 / AP_R1 - 1** | **+1.2%**, 95% CI [-4.0%, +6.9%], 90% CI [-3.1%, +5.9%], p = 0.62 |
| Delta AP | +0.00024 [-0.00084, +0.00138] |
| n / positives | 153,886 / 2,919 |
| r by seed (17 / 23 / 42) | +1.2% / +1.9% / +4.1% (mean +2.4%, SD 1.5 pts) |
| Tuning (check of plan 24.4) | 50 Optuna trials for each arm (R1: inner-val AP 0.0315, pilot 0.0306, 13 columns; R5: 0.0324, pilot 0.0313, 52 columns) |

**Classification (plan section 6, MME +5% unchanged): inconclusive.** The 95% CI contains both 0 and +5%, so neither a signal nor its absence can be claimed at val; the 90% CI reaches +5.9%, so practical equivalence to 0 within +-MME is not established either. All three seeds are positive but below the MME. The result is a statement about this population on val, not a replication of the T-ECD effect: R1 and R5 are only 4% above the recency heuristic.

## Notes

* The replication result enters the article only after the locked test (origins 96 and 103), once, under the pre-registration.
* No threshold, MME or primary comparison was changed after seeing this result.
* Timings (each stage a separate process): interim build 29 s, features 16 s, R-val 1 min 46 s; peak RSS 5.6 GB.
