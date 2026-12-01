# Track M Tier 1 conclusion and gate G2d (hand-written, 02/12/2026, val only)

**Gate G2d: not passed**, evaluated once on the tuned run with the unchanged rule (delta_min = 6.4%, or the sign of the E1.11 cross-domain gain differs from LightGBM). The GRU was tuned under the protocol locked in plan 27.3 (Optuna TPE, 33 trials per outcome planned, 3.13 of 3.5 GPU-hours, RTX 5070 Ti), so the comparison with the tuned LightGBM is now at tuning parity. This is a budget decision, not a general claim: within this budget (S4 = 20% of users, one GRU layer, 500 tokens) sequence representations were not shown to add value over the tabular Q6.

* **GRU alone** is not better than LightGBM Q6: A1 -4.7% [-15.7%, +12.1%], B1 -0.3% [-7.0%, +4.9%], B2 -2.5% [-5.0%, -0.2%]. The three seeds agree (A1 AP 0.0254 / 0.0241 / 0.0248 against Q6 0.0267).
* **Best arm** is the late fusion on A1: +5.2% [-1.6%, +12.8%], below delta_min and with a CI containing 0. The fusion weight was chosen on inner-val {1213, 1220} and kept fixed on val, so this number is not optimistic by selection on val. The cross-fitted hybrid gives +2.3% [-3.1%, +9.2%]; the in-sample control gives -0.1% [-8.4%, +11.5%].
* **E1.11 (cross-domain gain) has the same sign as LightGBM** in all three outcomes (GRU: A1 +56.1%, B1 +15.7%, B2 +11.6%; LightGBM Q2 -> Q5: +8.9%, +1.4%, +1.5%), so the sign rule does not fire. The GRU numbers are large because the target-only GRU is weak (A1 AP 0.016 against 0.025 for LightGBM Q2) and are upper bounds: only the arm `gru` was tuned and `gru_tgt` / `gru_shuf` reuse its parameters. They are not used as a headline.
* **Order of events (E1.6b)** helps the GRU: ordered against shuffled +12.9% [+1.1%, +27.7%] on A1, +6.7% on B1 (CI contains 0), +1.4% on B2 (CI contains 0). Same upper-bound caveat.
* **Tuning gain** on inner-val: A1 0.0231 -> 0.0273, B1 0.0232 -> 0.0240, B2 0.0511 -> 0.0521. A1 hit its cost cap at 27 of 33 trials (the caps are proportional to the probe cost); the best A1 and B1 configurations have hidden = 256, the upper edge of the space, which was not extended after the fact.
* **Untuned run** (default configuration, fusion weight chosen on val): G2d not passed either (best arm A1 fusion +4.3% [-1.6%, +11.2%]); kept in `trackm_report.md` and in the Deviations of the prereg. The tuned and untuned runs lead to the same decision.

**Decision (plan 7, G2d):** drop M2e (Tier 2); the article states that sequence representations were not shown to add value within this budget. Nothing about Track Q, the primary comparison, the MME, thresholds, seed 17 or `--split val` changed. No test or gap origin was read.

Bonus tail (queue 2, seeds 23 and 42, S3, val): LightGBM Q2 -> Q5 A1 +7.2% / +12.9%, B1 +3.7% / +3.2%, B2 +2.3% / +1.9% (identical to the earlier seed runs); CatBoost A1 +4.9% / +7.3%, B1 +2.9% / +1.5%, B2 +1.3% / +1.8%. The reports of M2b and M2c have not been regenerated with these seeds.

# Track M Tier 1 on val: GRU / hybrid vs LightGBM Q6 (seed 17, 1000 paired user-cluster replicates)

S4 = the 20% subset of users of tier S2. Same samples, labels, calendar and history slice as Track Q. r = AP_arm / AP_Q6 - 1, 95% CI.

| Outcome | positives | AP Q6 | GRU | GRU target only | GRU shuffled | LGBM Q6 + GRU repr. (cross-fitted) | LGBM Q6 + GRU repr. (in-sample control) | Late fusion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 2020 | 0.02667 | -4.7% [-15.7%, +12.1%] | -39.0% [-50.9%, -21.3%] | -15.6% [-25.2%, -3.2%] | +2.3% [-3.1%, +9.2%] | -0.1% [-8.4%, +11.5%] | +5.2% [-1.6%, +12.8%] |
| B1 | 3720 | 0.02027 | -0.3% [-7.0%, +4.9%] | -13.8% [-21.7%, -5.0%] | -6.5% [-13.0%, -0.5%] | n/a | n/a | n/a |
| B2 | 12001 | 0.05962 | -2.5% [-5.0%, -0.2%] | -12.7% [-15.8%, -9.4%] | -3.9% [-6.1%, -1.7%] | n/a | n/a | n/a |

## Cross-domain gain (E1.11) and order (E1.6b)

| Outcome | LightGBM Q2 -> Q5 | GRU target only -> all domains | GRU shuffled -> ordered |
| --- | --- | --- | --- |
| A1 | +8.9% [-1.1%, +19.6%] | +56.1% [+31.9%, +88.1%] | +12.9% [+1.1%, +27.7%] |
| B1 | +1.4% [-5.0%, +7.1%] | +15.7% [+5.6%, +25.1%] | +6.7% [-0.4%, +13.2%] |
| B2 | +1.5% [-0.6%, +3.5%] | +11.6% [+7.2%, +15.5%] | +1.4% [-0.8%, +3.7%] |

## Gate G2d (delta_min = 6.4%): **not passed**

* no outcome has r >= delta_min for the GRU or a hybrid, and no cross-domain gain with a different sign from LightGBM.

| Outcome | best arm | r | delta rule | sign rule |
| --- | --- | --- | --- | --- |
| A1 | fusion | +5.2% | False | False |
| B1 | gru | -0.3% | False | False |
| B2 | gru | -2.5% | False | False |

## GRU tuning (plan 27.3): 33 Optuna TPE trials per outcome, 3.1348 of 3.5 GPU-hours, NVIDIA GeForce RTX 5070 Ti, torch 2.11.0+cu128 / CUDA 12.8

| Outcome | inner-val AP default (probe) | inner-val AP tuned | trials done | GPU-h used / cap | cap hit | tuned parameters |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | 0.02307 | 0.02732 | 27 | 1.21 / 1.20 | True | lr 1.70e-03, hidden 256, d_cell 32, dropout 0.14, batch 1024 |
| B1 | 0.02317 | 0.02397 | 33 | 1.16 / 1.52 | False | lr 1.61e-03, hidden 256, d_cell 16, dropout 0.16, batch 1024 |
| B2 | 0.05111 | 0.05207 | 33 | 0.76 / 0.78 | False | lr 2.83e-03, hidden 64, d_cell 16, dropout 0.29, batch 512 |

Only the arm `gru` was tuned; `gru_tgt` (E1.11) and `gru_shuf` (E1.6b) reuse its parameters. The cross-domain gain of the GRU family and the effect of the order are therefore upper bounds (the target-only and shuffled arms were not tuned for their own inputs). The G2d decision is not affected.

## GRU AP by seed (val, S4)

| Outcome | variant | seed 17 | seed 23 | seed 42 | AP Q6 (seed 17) |
| --- | --- | --- | --- | --- | --- |
| A1 | gru | 0.02541 | 0.02413 | 0.02475 | 0.02667 |
| B1 | gru | 0.02020 | 0.02096 | 0.02053 | 0.02027 |
| B2 | gru | 0.05811 | 0.05853 | 0.05894 | 0.05962 |
| A1 | gru_shuf | 0.02251 | n/a | n/a | 0.02667 |
| B1 | gru_shuf | 0.01894 | n/a | n/a | 0.02027 |
| B2 | gru_shuf | 0.05728 | n/a | n/a | 0.05962 |
| A1 | gru_tgt | 0.01628 | 0.01384 | 0.01097 | 0.02667 |
| B1 | gru_tgt | 0.01747 | 0.01763 | 0.01784 | 0.02027 |
| B2 | gru_tgt | 0.05206 | 0.05258 | 0.05235 | 0.05962 |

## Cost

| Run | seed | epochs | GPU-hours | peak GPU GB | torch / CUDA |
| --- | --- | --- | --- | --- | --- |
| A1 gru | 17 | 12 | 0.0944 | 7.27 | 2.11.0+cu128 / 12.8 |
| B1 gru | 17 | 11 | 0.0875 | 7.27 | 2.11.0+cu128 / 12.8 |
| B2 gru | 17 | 6 | 0.0187 | 7.27 | 2.11.0+cu128 / 12.8 |
| A1 gru_shuf | 17 | 12 | 0.0944 | 7.27 | 2.11.0+cu128 / 12.8 |
| B1 gru_shuf | 17 | 3 | 0.0355 | 7.27 | 2.11.0+cu128 / 12.8 |
| B2 gru_shuf | 17 | 4 | 0.0137 | 7.27 | 2.11.0+cu128 / 12.8 |
| A1 gru_tgt | 17 | 2 | 0.0292 | 7.27 | 2.11.0+cu128 / 12.8 |
| B1 gru_tgt | 17 | 11 | 0.0875 | 7.27 | 2.11.0+cu128 / 12.8 |
| B2 gru_tgt | 17 | 4 | 0.0137 | 7.27 | 2.11.0+cu128 / 12.8 |
