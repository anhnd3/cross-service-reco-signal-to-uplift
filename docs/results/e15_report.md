# E1.5 conclusion (hand-written, 01/12/2026, val only)

**At the same event budget, replacing half of the target events by source events does not give a reliable gain.** Of 9 outcome x N cells, 8 have a 95% CI that contains 0 and one (B2, N = 20: +5.3% [+3.0%, +7.7%]) is above 0 with a lower bound below the MME of +5%, i.e. "improvement", not "above MME". A1 moves from -5.7% (N = 20) to +7.0% (N = 100) with CIs of 10-20 points; B1 is negative in all three cells (-3.0% to -4.6%, upper bounds <= +3.5%).

* The subpopulation is small on A1 (0.5-1.0% of rows, 8.6-13.6% of positives) and on B1/B2 at N = 100 (2.5-3.1% of rows, 11-12% of positives); only N = 20 reaches 17-19% of rows and 39-44% of positives on B1/B2. The result does not describe the primary population.
* The reference column (Q2 -> Q5 on the same rows, +0.9% to +2.6%) is context only: different features and a different question (adding source events to the target history vs substituting them within a fixed budget).
* Reading for the article: the semantic source signal of M2b is not explained by "source events are worth as much as target events"; at a fixed budget substitution is neutral to slightly negative on B1 and not distinguishable from 0 elsewhere. No threshold, MME or primary comparison was changed. This is a val subpopulation analysis, not a pre-registered test.
* Run: tier S2 -> S3, 1,000 replicates, wall 310 s, peak RSS 5.7 GB (`artifacts/m2b/q12_e15.*`).
# E1.5 matched event budget (val)

Subpopulation analysis, **val only**. Eligible users with >= N events in the target domain and >= N/2 outside it inside the 60-day window; arm T sees the last N target events, arm M the last N/2 target and the last N/2 source events (same features, same LightGBM protocol, pilot parameters, seed 17, negatives kept with w = 0.1 in train). Train rows from tier S2, evaluation rows from tier S3, 1000 paired user-cluster bootstrap replicates; r = AP_M / AP_T - 1. Coverage is the share of the outcome's val rows (and of its positives) that fall into the subpopulation; the primary population is unchanged.

| Outcome | N | eval rows | positives | coverage rows | coverage positives | AP T | AP M | r (M vs T) [95% CI] | reference r (Q2 -> Q5) on the same rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 20 | 40,794 | 1,372 | 1.0% | 13.6% | 0.0731 | 0.0689 | -5.7% [-14.1%, +3.5%] | +2.6% [-3.1%, +8.9%] |
| A1 | 50 | 29,266 | 1,076 | 0.7% | 10.7% | 0.0721 | 0.0715 | -0.8% [-9.3%, +8.0%] | +2.2% [-5.2%, +9.4%] |
| A1 | 100 | 21,791 | 865 | 0.5% | 8.6% | 0.0712 | 0.0762 | +7.0% [-2.2%, +20.1%] | +1.5% [-6.9%, +9.4%] |
| B1 | 20 | 716,393 | 8,068 | 17.4% | 44.3% | 0.0205 | 0.0199 | -3.0% [-6.5%, +0.8%] | +1.3% [-1.0%, +3.4%] |
| B1 | 50 | 278,584 | 4,491 | 6.8% | 24.7% | 0.0290 | 0.0276 | -4.6% [-9.5%, +0.3%] | +1.2% [-2.0%, +3.8%] |
| B1 | 100 | 103,670 | 2,255 | 2.5% | 12.4% | 0.0362 | 0.0347 | -4.1% [-11.3%, +3.5%] | +0.9% [-3.3%, +4.9%] |
| B2 | 20 | 623,068 | 23,230 | 19.1% | 39.0% | 0.0651 | 0.0686 | +5.3% [+3.0%, +7.7%] | +2.3% [+1.2%, +3.5%] |
| B2 | 50 | 269,428 | 13,605 | 8.3% | 22.8% | 0.0848 | 0.0864 | +1.9% [-0.9%, +5.1%] | +2.4% [+1.0%, +4.0%] |
| B2 | 100 | 100,946 | 6,873 | 3.1% | 11.5% | 0.1079 | 0.1090 | +1.0% [-2.7%, +4.8%] | +1.9% [-0.2%, +4.0%] |

Reading: r > 0 with a CI above 0 means that, at the same number of events, replacing half of the target events by source events ranks adopters better; a CI containing 0 means the data do not separate the two compositions (not equivalence). The reference column is the Q2 -> Q5 gain of the main ladder on the same users and origins (different features, so it is context, not a test of the same hypothesis).
Wall time 310.3 s.
