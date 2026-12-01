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

## Matched comparator on T-ECD (plan 25.2.4, descriptive, val)

The replication population has no event in the target service before the cutoff, which corresponds to the T-ECD cohort `naive`. The pooled +7.7% of A1 is therefore not the comparable number. The comparable step is **Q4 -> Q5** (source semantics added on top of source volume) and, as a second reading, Q3 -> Q5, inside the naive cohort of the main run `20261129-140148_a1-ladder-s3_96808d5` (seed 17, scores of the exported run, 1,000 paired user-cluster replicates; `csr adoption naive-comparator`, `artifacts/m2b/naive_comparator.json`). Q2 -> Q5 is repeated as a check: its point estimates equal the cohort table of `m2b_report.md` (the CIs differ slightly because the bootstrap resamples only the naive users).

| Outcome | n | positives | Q4 -> Q5 r [95% CI] | Q3 -> Q5 r [95% CI] | Q2 -> Q5 r [95% CI] |
| --- | --- | --- | --- | --- | --- |
| A1 | 4,148,979 | 7,785 | +29.1% [+21.0%, +36.7%] | +32.1% [+23.3%, +40.1%] | +31.0% [+22.8%, +38.7%] |
| B1 | 1,825,144 | 3,111 | +5.1% [+0.4%, +8.6%] | +10.6% [+6.3%, +14.6%] | +9.3% [+5.7%, +13.2%] |
| B2 | 510,649 | 2,403 | +13.4% [+4.1%, +20.7%] | +9.2% [-3.4%, +20.5%] | +16.1% [+4.7%, +24.7%] |

Ranking quality in the naive cohort against the replication (AP of a random ranking = positives-weighted prevalence; AUC averaged over origins weighted by positives):

| Data | Arm | AP | AP of a random ranking | AP / random | AUC |
| --- | --- | --- | --- | --- | --- |
| T-ECD A1, naive | Q4 | 0.0078 | 0.0019 | 4.15 | 0.768 |
| T-ECD A1, naive | Q5 | 0.0101 | 0.0019 | 5.35 | 0.788 |
| T-ECD B1, naive | Q4 | 0.0044 | 0.0017 | 2.58 | 0.666 |
| T-ECD B1, naive | Q5 | 0.0046 | 0.0017 | 2.72 | 0.674 |
| T-ECD B2, naive | Q4 | 0.0071 | 0.0048 | 1.49 | 0.581 |
| T-ECD B2, naive | Q5 | 0.0081 | 0.0048 | 1.69 | 0.614 |
| Replication (Zvuk -> MegaMarket) | R1 | 0.0206 | 0.0190 | 1.08 | 0.524 |
| Replication (Zvuk -> MegaMarket) | R5 | 0.0208 | 0.0190 | 1.10 | 0.525 |
| Replication, heuristic | recency | 0.0198 | 0.0190 | 1.04 | 0.514 |
| Replication, heuristic | frequency | 0.0190 | 0.0190 | 1.00 | 0.508 |

**Reading.**
* In the naive cohort of T-ECD the semantic step is +29.1% (A1), +5.1% (B1) and +13.4% (B2), with CIs above 0. The replication's +1.2% [-4.0%, +6.9%] is smaller than all three point estimates, but it is not a like-for-like contradiction.
* **The replication models are close to random ranking.** AUC is 0.52 for both arms and AP is 1.08 and 1.10 times the AP of a random ranking, against AUC 0.79 and AP 5.4 times random for Q5 in A1-naive (B1: 0.67 and 2.7; B2: 0.61 and 1.7). A relative AP difference between two nearly random rankings has little to detect, so the replication cannot confirm or refute a semantic gain at val; the inconclusive classification above is the honest summary.
* The comparison is descriptive and was not tested. T-ECD cohort naive and the replication population differ in service, data, window and feature blocks.

## Notes

* The replication result enters the article only after the locked test (origins 96 and 103), once, under the pre-registration.
* No threshold, MME or primary comparison was changed after seeing this result.
* Timings (each stage a separate process): interim build 29 s, features 16 s, R-val 1 min 46 s; peak RSS 5.6 GB.
