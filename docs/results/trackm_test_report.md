# Track M Tier 1 on the LOCKED TEST (descriptive, no gate): GRU / hybrid vs LightGBM Q6 (seed 17, 1000 paired user-cluster replicates)

Prereg section 5: Track M is scored once on the test with the parameters tuned on val; the result is descriptive. Gate G2d was decided on val and is not re-evaluated here.

S4 = the 20% subset of users of tier S2. Same samples, labels, calendar and history slice as Track Q. r = AP_arm / AP_Q6 - 1, 95% CI.

| Outcome | positives | AP Q6 | GRU | GRU target only | GRU shuffled | LGBM Q6 + GRU repr. (cross-fitted) | LGBM Q6 + GRU repr. (in-sample control) | Late fusion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 2684 | 0.02261 | -5.5% [-19.5%, +10.1%] | n/a | n/a | -0.6% [-8.3%, +8.3%] | +1.7% [-7.6%, +11.4%] | +7.9% [-2.1%, +17.1%] |
| B1 | 6699 | 0.02301 | -6.7% [-12.0%, -1.6%] | n/a | n/a | n/a | n/a | n/a |
| B2 | 13535 | 0.03948 | -1.7% [-3.8%, +0.7%] | n/a | n/a | n/a | n/a | n/a |

## Cross-domain gain (E1.11) and order (E1.6b)

| Outcome | LightGBM Q2 -> Q5 | GRU target only -> all domains | GRU shuffled -> ordered |
| --- | --- | --- | --- |
| A1 | +13.5% [+0.8%, +23.5%] | n/a | n/a |
| B1 | +2.0% [-1.7%, +5.7%] | n/a | n/a |
| B2 | +2.9% [+0.9%, +5.0%] | n/a | n/a |

## Cost

| Run | seed | epochs | GPU-hours | peak GPU GB | torch / CUDA |
| --- | --- | --- | --- | --- | --- |
| A1 gru | 17 | 10 | 0.0988 | 7.27 | 2.11.0+cu128 / 12.8 |
| B1 gru | 17 | 10 | 0.093 | 7.27 | 2.11.0+cu128 / 12.8 |
| B2 gru | 17 | 4 | 0.0153 | 7.27 | 2.11.0+cu128 / 12.8 |
