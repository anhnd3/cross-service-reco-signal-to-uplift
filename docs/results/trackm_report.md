# Track M Tier 1 on val: GRU / hybrid vs LightGBM Q6 (seed 17, 1000 paired user-cluster replicates)

S4 = the 20% subset of users of tier S2. Same samples, labels, calendar and history slice as Track Q. r = AP_arm / AP_Q6 - 1, 95% CI.

| Outcome | positives | AP Q6 | GRU | GRU target only | GRU shuffled | LGBM Q6 + GRU repr. (cross-fitted) | LGBM Q6 + GRU repr. (in-sample control) | Late fusion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 2020 | 0.02667 | -9.2% [-17.6%, +3.2%] | -47.4% [-57.6%, -33.2%] | -11.5% [-21.4%, +0.6%] | +1.1% [-4.7%, +8.9%] | -8.9% [-15.7%, +1.0%] | +4.3% [-1.6%, +11.2%] |
| B1 | 3720 | 0.02027 | +0.2% [-7.4%, +6.6%] | -11.7% [-19.4%, -3.9%] | -4.0% [-10.5%, +2.7%] | n/a | n/a | n/a |
| B2 | 12001 | 0.05962 | -1.2% [-3.6%, +1.2%] | -12.4% [-15.6%, -9.2%] | -4.3% [-6.4%, -2.0%] | n/a | n/a | n/a |

## Cross-domain gain (E1.11) and order (E1.6b)

| Outcome | LightGBM Q2 -> Q5 | GRU target only -> all domains | GRU shuffled -> ordered |
| --- | --- | --- | --- |
| A1 | +8.9% [-1.1%, +19.6%] | +72.5% [+44.5%, +107.9%] | +2.6% [-7.1%, +14.9%] |
| B1 | +1.4% [-5.0%, +7.1%] | +13.4% [+3.7%, +22.9%] | +4.3% [-2.1%, +10.0%] |
| B2 | +1.5% [-0.6%, +3.5%] | +12.9% [+8.9%, +16.4%] | +3.2% [+1.5%, +5.2%] |

## Gate G2d (delta_min = 6.4%): **not passed**

* no outcome has r >= delta_min for the GRU or a hybrid, and no cross-domain gain with a different sign from LightGBM.

| Outcome | best arm | r | delta rule | sign rule |
| --- | --- | --- | --- | --- |
| A1 | fusion | +4.3% | False | False |
| B1 | gru | +0.2% | False | False |
| B2 | gru | -1.2% | False | False |

## GRU AP by seed (val, S4)

| Outcome | variant | seed 17 | seed 23 | seed 42 | AP Q6 (seed 17) |
| --- | --- | --- | --- | --- | --- |
| A1 | gru | 0.02422 | 0.02364 | 0.02455 | 0.02667 |
| B1 | gru | 0.02030 | 0.02032 | 0.02119 | 0.02027 |
| B2 | gru | 0.05892 | 0.05781 | 0.05837 | 0.05962 |
| A1 | gru_shuf | 0.02360 | n/a | n/a | 0.02667 |
| B1 | gru_shuf | 0.01946 | n/a | n/a | 0.02027 |
| B2 | gru_shuf | 0.05708 | n/a | n/a | 0.05962 |
| A1 | gru_tgt | 0.01404 | 0.01395 | 0.01353 | 0.02667 |
| B1 | gru_tgt | 0.01790 | 0.01797 | 0.01727 | 0.02027 |
| B2 | gru_tgt | 0.05221 | 0.05251 | 0.05259 | 0.05962 |

## Cost

| Run | seed | epochs | GPU-hours | peak GPU GB | torch / CUDA |
| --- | --- | --- | --- | --- | --- |
| A1 gru | 17 | 12 | 0.0657 | 4.74 | 2.11.0+cu128 / 12.8 |
| B1 gru | 17 | 4 | 0.0256 | 4.74 | 2.11.0+cu128 / 12.8 |
| B2 gru | 17 | 6 | 0.0343 | 4.74 | 2.11.0+cu128 / 12.8 |
| A1 gru_shuf | 17 | 5 | 0.0332 | 4.74 | 2.11.0+cu128 / 12.8 |
| B1 gru_shuf | 17 | 4 | 0.0272 | 4.74 | 2.11.0+cu128 / 12.8 |
| B2 gru_shuf | 17 | 5 | 0.0296 | 4.74 | 2.11.0+cu128 / 12.8 |
| A1 gru_tgt | 17 | 5 | 0.0336 | 4.74 | 2.11.0+cu128 / 12.8 |
| B1 gru_tgt | 17 | 3 | 0.0219 | 4.74 | 2.11.0+cu128 / 12.8 |
| B2 gru_tgt | 17 | 4 | 0.0245 | 4.74 | 2.11.0+cu128 / 12.8 |
