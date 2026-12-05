# X5 on val: payments as a source domain (XGBoost-GPU, seed 17 headline, GPU bootstrap)

Prereg: `docs/prereg/a1_x5_payments.md` (tag `a1-x5-prereg`) and amendment 1 (tag `a1-x5-amend1`). r = AP(Q5 + P) / AP(Q5) - 1, both arms XGBoost on `device=cuda`, same tuning protocol, same S3 rows (asserted), 1000 paired user-cluster replicates (torch GPU, seed 17), Holm over 3 outcomes of the primary block. "Payments add value" needs r >= +5% and a 95% CI lower bound > 0; equivalence needs the 90% CI inside +-5%; no claim is stated from a CI that contains 0.

**Primary block: P.** Decided before any feature was built by the registered rule of amendment 1 (`docs/prereg/a1_x5_amendment_1.md`, tag `a1-x5-amend1`): P_noretail (payments at retail-catalogue brands removed) becomes primary iff, for A1, the risk ratio of having a retail-brand payment in the last 24 h before origin - g (positives over negatives, train origins) is >= 3 with a 95% CI lower bound >= 2.
Diagnostic: 24.54% of the A1 positives against 15.99% of the negatives, RR 1.53 [1.46, 1.60] -> P is primary. Full report: `docs/results/x5_leak_diagnostic.md`.
The other block (P_noretail) is the registered **sensitivity arm**: same protocol, own CI and unadjusted p, outside the Holm family; no claim of "payments add value" is stated from it.

## Primary block P (A1 primary; B1, B2 secondary): Q5 -> Q5 + P

| Outcome | AP Q5 | AP P | r [95% CI] | p Holm | reading | adds value (r >= 5%, lb > 0) |
| --- | --- | --- | --- | --- | --- | --- |
| A1 (primary) | 0.02528 | 0.02583 | +2.2% [-2.3%, +6.4%] | 0.380 | inconclusive | no |
| B1 | 0.01939 | 0.01901 | -2.0% [-4.0%, +0.3%] | 0.192 | inconclusive; practically equivalent (90% CI inside +-MME) | no |
| B2 | 0.05822 | 0.05947 | +2.1% [+1.4%, +2.8%] | 0.003 | improvement below MME; practically equivalent (90% CI inside +-MME) | no |

p is floored at 1/1001 (1000 replicates) before Holm.

## Sensitivity arm P_noretail (registered, outside Holm, own CI): Q5 -> Q5 + P_noretail

| Outcome | AP Q5 | AP P_noretail | r [95% CI] | p (unadjusted) | reading | adds value (r >= 5%, lb > 0) |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | 0.02528 | 0.02669 | +5.5% [+1.2%, +9.5%] | 0.012 | improvement, point >= MME (lower bound < MME) | yes |
| B1 | 0.01939 | 0.01955 | +0.8% [-1.0%, +3.0%] | 0.420 | inconclusive; practically equivalent (90% CI inside +-MME) | no |
| B2 | 0.05822 | 0.05963 | +2.4% [+1.7%, +3.1%] | 0.001 | improvement below MME; practically equivalent (90% CI inside +-MME) | no |

## Subgroups of the primary block P (descriptive, outside Holm)

| Outcome | users-origins with payments in W | positives with payments | r naive cohort | r with payments | r without payments |
| --- | --- | --- | --- | --- | --- |
| A1 | 95.9% | 10050 of 10087 | +10.3% [+2.5%, +15.8%] | +2.2% [-2.0%, +6.5%] | -73.2% [-79.7%, +19.5%] |
| B1 | 96.0% | 17858 of 18203 | +3.1% [-2.8%, +17.9%] | -2.2% [-4.3%, +0.1%] | +23.0% [-2.0%, +68.8%] |
| B2 | 95.1% | 58411 of 59553 | +28.5% [+17.3%, +39.1%] | +2.1% [+1.4%, +2.8%] | +4.8% [-1.8%, +14.2%] |

## Subgroups of the sensitivity arm P_noretail (descriptive; each block uses its own payments flag)

| Outcome | users-origins with payments in W | positives with payments | r naive cohort | r with payments | r without payments |
| --- | --- | --- | --- | --- | --- |
| A1 | 95.9% | 10050 of 10087 | +18.6% [+10.2%, +24.4%] | +5.5% [+1.3%, +9.5%] | -58.3% [-67.8%, +34.5%] |
| B1 | 95.9% | 17853 of 18203 | +2.0% [-4.2%, +9.0%] | +0.7% [-1.2%, +3.0%] | +3.8% [-7.8%, +28.9%] |
| B2 | 95.1% | 58399 of 59553 | +24.0% [+13.5%, +33.6%] | +2.4% [+1.8%, +3.2%] | +0.4% [-9.2%, +10.5%] |

## Descriptive: Q2 -> Q5 and Q2 -> Q5 + block (XGBoost, X4 tuned Q2 configuration, no new tuning)

| Outcome | Q2 -> Q5 | Q2 -> Q5 + P | Q2 -> Q5 + P_noretail |
| --- | --- | --- | --- |
| A1 | +10.2% [+5.8%, +14.5%] | +12.5% [+7.0%, +18.1%] | +16.3% [+10.8%, +22.0%] |
| B1 | +0.5% [-1.5%, +2.4%] | -1.5% [-4.2%, +1.4%] | +1.3% [-1.2%, +4.0%] |
| B2 | +3.0% [+2.0%, +4.0%] | +5.2% [+4.0%, +6.4%] | +5.5% [+4.3%, +6.7%] |

## AP by seed (seeds 23 and 42 are robustness only)

| Block | Outcome | seed | AP Q5 | AP Q5+block | r |
| --- | --- | --- | --- | --- | --- |
| P | A1 | 17 | 0.02528 | 0.02583 | +2.2% |
| P | A1 | 23 | 0.02471 | 0.02507 | +1.5% |
| P | A1 | 42 | 0.02504 | 0.02598 | +3.7% |
| P | B1 | 17 | 0.01939 | 0.01901 | -2.0% |
| P | B1 | 23 | 0.01962 | 0.01906 | -2.9% |
| P | B1 | 42 | 0.01964 | 0.01876 | -4.5% |
| P | B2 | 17 | 0.05822 | 0.05947 | +2.1% |
| P | B2 | 23 | 0.05804 | 0.05986 | +3.1% |
| P | B2 | 42 | 0.05849 | 0.05969 | +2.1% |
| P_noretail | A1 | 17 | 0.02528 | 0.02669 | +5.5% |
| P_noretail | A1 | 23 | 0.02471 | 0.02599 | +5.2% |
| P_noretail | A1 | 42 | 0.02504 | 0.02664 | +6.4% |
| P_noretail | B1 | 17 | 0.01939 | 0.01955 | +0.8% |
| P_noretail | B1 | 23 | 0.01962 | 0.01973 | +0.6% |
| P_noretail | B1 | 42 | 0.01964 | 0.01971 | +0.3% |
| P_noretail | B2 | 17 | 0.05822 | 0.05963 | +2.4% |
| P_noretail | B2 | 23 | 0.05804 | 0.05974 | +2.9% |
| P_noretail | B2 | 42 | 0.05849 | 0.05917 | +1.2% |

## Share of the total gain of the Q5 + block model (seed 17) on the payments columns (descriptive)

- A1: P 37.2%, P_noretail 35.3%
- B1: P 25.3%, P_noretail 13.9%
- B2: P 22.8%, P_noretail 22.0%

## Cost

| cell | GPU-h (fit + refit) | best round | columns | device |
| --- | --- | --- | --- | --- |
| q2 A1 s17 | 0.0006 | 100 | 67 | NVIDIA GeForce RTX 5070 Ti |
| q2 A1 s23 | 0.0005 | 100 | 67 | NVIDIA GeForce RTX 5070 Ti |
| q2 A1 s42 | 0.0005 | 50 | 67 | NVIDIA GeForce RTX 5070 Ti |
| q2 B1 s17 | 0.0008 | 650 | 79 | NVIDIA GeForce RTX 5070 Ti |
| q2 B1 s23 | 0.0009 | 675 | 79 | NVIDIA GeForce RTX 5070 Ti |
| q2 B1 s42 | 0.0005 | 300 | 79 | NVIDIA GeForce RTX 5070 Ti |
| q2 B2 s17 | 0.0004 | 400 | 31 | NVIDIA GeForce RTX 5070 Ti |
| q2 B2 s23 | 0.0003 | 225 | 31 | NVIDIA GeForce RTX 5070 Ti |
| q2 B2 s42 | 0.0004 | 400 | 31 | NVIDIA GeForce RTX 5070 Ti |
| q5 A1 s17 | 0.0012 | 150 | 165 | NVIDIA GeForce RTX 5070 Ti |
| q5 A1 s23 | 0.001 | 175 | 165 | NVIDIA GeForce RTX 5070 Ti |
| q5 A1 s42 | 0.0009 | 125 | 165 | NVIDIA GeForce RTX 5070 Ti |
| q5 B1 s17 | 0.0009 | 200 | 164 | NVIDIA GeForce RTX 5070 Ti |
| q5 B1 s23 | 0.0009 | 175 | 164 | NVIDIA GeForce RTX 5070 Ti |
| q5 B1 s42 | 0.0009 | 200 | 164 | NVIDIA GeForce RTX 5070 Ti |
| q5 B2 s17 | 0.0008 | 225 | 164 | NVIDIA GeForce RTX 5070 Ti |
| q5 B2 s23 | 0.0009 | 425 | 164 | NVIDIA GeForce RTX 5070 Ti |
| q5 B2 s42 | 0.0007 | 175 | 164 | NVIDIA GeForce RTX 5070 Ti |
| q5p A1 s17 | 0.0021 | 425 | 224 | NVIDIA GeForce RTX 5070 Ti |
| q5p A1 s23 | 0.0022 | 450 | 224 | NVIDIA GeForce RTX 5070 Ti |
| q5p A1 s42 | 0.002 | 325 | 224 | NVIDIA GeForce RTX 5070 Ti |
| q5p B1 s17 | 0.0013 | 75 | 223 | NVIDIA GeForce RTX 5070 Ti |
| q5p B1 s23 | 0.0014 | 75 | 223 | NVIDIA GeForce RTX 5070 Ti |
| q5p B1 s42 | 0.0016 | 150 | 223 | NVIDIA GeForce RTX 5070 Ti |
| q5p B2 s17 | 0.0011 | 250 | 223 | NVIDIA GeForce RTX 5070 Ti |
| q5p B2 s23 | 0.0011 | 250 | 223 | NVIDIA GeForce RTX 5070 Ti |
| q5p B2 s42 | 0.0011 | 375 | 223 | NVIDIA GeForce RTX 5070 Ti |
| q5pn A1 s17 | 0.0019 | 325 | 224 | NVIDIA GeForce RTX 5070 Ti |
| q5pn A1 s23 | 0.0016 | 200 | 224 | NVIDIA GeForce RTX 5070 Ti |
| q5pn A1 s42 | 0.0018 | 275 | 224 | NVIDIA GeForce RTX 5070 Ti |
| q5pn B1 s17 | 0.0011 | 75 | 223 | NVIDIA GeForce RTX 5070 Ti |
| q5pn B1 s23 | 0.0011 | 75 | 223 | NVIDIA GeForce RTX 5070 Ti |
| q5pn B1 s42 | 0.0011 | 100 | 223 | NVIDIA GeForce RTX 5070 Ti |
| q5pn B2 s17 | 0.0011 | 250 | 223 | NVIDIA GeForce RTX 5070 Ti |
| q5pn B2 s23 | 0.001 | 250 | 223 | NVIDIA GeForce RTX 5070 Ti |
| q5pn B2 s42 | 0.0013 | 575 | 223 | NVIDIA GeForce RTX 5070 Ti |

| study | trials done (of 50) | cap 0.5 GPU-h hit | GPU-h | best inner-val AP | best trial |
| --- | --- | --- | --- | --- | --- |
| A1/q5 | 50 | False | 0.0318 | 0.02478 | 33 |
| A1/q5p | 50 | False | 0.0487 | 0.02894 | 32 |
| A1/q5pn | 50 | False | 0.0468 | 0.02717 | 35 |
| B1/q5 | 50 | False | 0.0262 | 0.02334 | 49 |
| B1/q5p | 50 | False | 0.0434 | 0.02206 | 42 |
| B1/q5pn | 50 | False | 0.0375 | 0.02365 | 40 |
| B2/q5 | 50 | False | 0.0278 | 0.05131 | 38 |
| B2/q5p | 50 | False | 0.0377 | 0.05269 | 33 |
| B2/q5pn | 50 | False | 0.0403 | 0.05271 | 31 |

## Notes

- Seeds 23 and 42 are descriptive; seed 17 is the headline (as in the core).
- The test (if this is the test report) scored the boosters that scored val: no retraining, no tuning on the test origins.
