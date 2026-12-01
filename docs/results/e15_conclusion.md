# E1.5 conclusion (hand-written, 01/12/2026, val only)

**At the same event budget, replacing half of the target events by source events does not give a reliable gain.** Of 9 outcome x N cells, 8 have a 95% CI that contains 0 and one (B2, N = 20: +5.3% [+3.0%, +7.7%]) is above 0 with a lower bound below the MME of +5%, i.e. "improvement", not "above MME". A1 moves from -5.7% (N = 20) to +7.0% (N = 100) with CIs of 10-20 points; B1 is negative in all three cells (-3.0% to -4.6%, upper bounds <= +3.5%).

* The subpopulation is small on A1 (0.5-1.0% of rows, 8.6-13.6% of positives) and on B1/B2 at N = 100 (2.5-3.1% of rows, 11-12% of positives); only N = 20 reaches 17-19% of rows and 39-44% of positives on B1/B2. The result does not describe the primary population.
* The reference column (Q2 -> Q5 on the same rows, +0.9% to +2.6%) is context only: different features and a different question (adding source events to the target history vs substituting them within a fixed budget).
* Reading for the article: the semantic source signal of M2b is not explained by "source events are worth as much as target events"; at a fixed budget substitution is neutral to slightly negative on B1 and not distinguishable from 0 elsewhere. No threshold, MME or primary comparison was changed. This is a val subpopulation analysis, not a pre-registered test.
* Run: tier S2 -> S3, 1,000 replicates, wall 310 s, peak RSS 5.7 GB (`artifacts/m2b/q12_e15.*`).
