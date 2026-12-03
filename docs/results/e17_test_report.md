# E1.7 sensitivities on the locked test: Q2 -> Q5, tuned parameters of the main calendar

Robustness of the sign and size of the primary effect, not new tests (prereg section 3 item 5). r = AP_Q5 / AP_Q2 - 1, 95% CI from the paired user-cluster bootstrap (1,000 replicates), seed 17. Sensitivity calendars use tier S2 (the tuned parameters were found on S2); rows of `main` are the main calendar on the same tier S2 and on S3. The H28 and g48 calendars have other evaluation origins, so their AP levels are not comparable to the main calendar's; the sign and the size of r are.

| Variant | tier | Outcome | rows | positives | r [95% CI] | p | direction | reading | E-retro r [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| main | S2 | A1 | 1,450,964 | 2,684 | +7.9% [-3.1%, +17.9%] | 0.164 | undetermined | inconclusive | +7.9% [-3.3%, +17.9%] |
| main | S2 | B1 | 1,401,132 | 6,699 | +2.3% [-1.6%, +5.6%] | 0.236 | undetermined | inconclusive | +2.1% [-1.9%, +5.6%] |
| main | S2 | B2 | 1,082,732 | 13,535 | +3.3% [+1.4%, +5.3%] | 0.001 | positive | improvement below MME; practically equivalent (90% CI inside +-MME) | +3.3% [+1.4%, +5.3%] |
| main | S3 | A1 | 7,275,364 | 13,501 | +10.5% [+6.4%, +15.2%] | 0.001 | positive | effect >= MME established | +10.4% [+6.2%, +15.1%] |
| main | S3 | B1 | 7,030,319 | 33,700 | +2.6% [+1.3%, +3.9%] | 0.001 | positive | improvement below MME; practically equivalent (90% CI inside +-MME) | +2.6% [+1.3%, +3.9%] |
| main | S3 | B2 | 5,427,907 | 68,068 | +2.0% [+1.2%, +2.8%] | 0.001 | positive | improvement below MME; practically equivalent (90% CI inside +-MME) | +2.0% [+1.1%, +2.8%] |
| main + refit with val | S3 | A1 | 7,275,364 | 13,501 | +9.6% [+5.9%, +13.4%] | 0.001 | positive | effect >= MME established | +9.4% [+5.6%, +13.3%] |
| main + refit with val | S3 | B1 | 7,030,319 | 33,700 | +1.3% [-0.1%, +2.7%] | 0.072 | undetermined | inconclusive; practically equivalent (90% CI inside +-MME) | +1.2% [-0.2%, +2.7%] |
| main + refit with val | S3 | B2 | 5,427,907 | 68,068 | +2.4% [+1.6%, +3.1%] | 0.001 | positive | improvement below MME; practically equivalent (90% CI inside +-MME) | +2.4% [+1.6%, +3.1%] |
| main_v1 | S2 | A1 | 1,450,964 | 2,684 | +8.3% [-1.7%, +18.3%] | 0.132 | undetermined | inconclusive | +8.1% [-1.9%, +18.0%] |
| main_v1 | S2 | B1 | 1,401,132 | 6,699 | -2.2% [-6.6%, +1.2%] | 0.180 | undetermined | inconclusive | -2.3% [-6.7%, +1.1%] |
| main_v1 | S2 | B2 | 1,082,732 | 13,535 | +3.0% [+1.2%, +5.1%] | 0.001 | positive | improvement below MME; practically equivalent (90% CI inside +-MME) | +3.0% [+1.1%, +5.1%] |
| B30 | S2 | A1 | 1,574,114 | 2,742 | +6.0% [-4.4%, +17.5%] | 0.282 | undetermined | inconclusive | +5.9% [-4.4%, +17.4%] |
| B30 | S2 | B1 | 1,522,084 | 7,069 | -0.1% [-3.7%, +3.9%] | 0.956 | undetermined | inconclusive; practically equivalent (90% CI inside +-MME) | -0.1% [-3.6%, +4.1%] |
| B30 | S2 | B2 | 1,198,285 | 14,492 | +3.0% [+1.1%, +5.2%] | 0.002 | positive | improvement below MME; practically equivalent (90% CI inside +-MME) | +3.0% [+1.1%, +5.2%] |
| B90 | S2 | A1 | 1,358,705 | 2,602 | +5.0% [-5.4%, +14.3%] | 0.402 | undetermined | inconclusive | +4.8% [-5.5%, +14.2%] |
| B90 | S2 | B1 | 1,311,636 | 6,353 | -0.4% [-5.4%, +3.9%] | 0.788 | undetermined | inconclusive; practically equivalent (90% CI inside +-MME) | -0.6% [-5.5%, +3.7%] |
| B90 | S2 | B2 | 1,001,360 | 12,850 | +4.3% [+2.3%, +6.4%] | 0.001 | positive | improvement below MME | +4.3% [+2.3%, +6.4%] |
| W90 | S2 | A1 | 1,653,131 | 2,721 | +6.0% [-7.3%, +19.1%] | 0.414 | undetermined | inconclusive | +5.9% [-7.4%, +18.9%] |
| W90 | S2 | B1 | 1,598,560 | 6,858 | +0.2% [-3.1%, +4.3%] | 0.790 | undetermined | inconclusive; practically equivalent (90% CI inside +-MME) | +0.2% [-3.2%, +4.2%] |
| W90 | S2 | B2 | 1,269,643 | 13,987 | +3.2% [+1.3%, +5.4%] | 0.002 | positive | improvement below MME | +3.1% [+1.2%, +5.4%] |
| H28 | S2 | A1 | 867,462 | 3,276 | +14.2% [+6.0%, +22.4%] | 0.001 | positive | effect >= MME established | +14.2% [+6.0%, +22.4%] |
| H28 | S2 | B1 | 838,973 | 8,044 | +3.5% [-0.0%, +6.9%] | 0.054 | undetermined | inconclusive | +3.4% [-0.0%, +6.9%] |
| H28 | S2 | B2 | 649,881 | 15,853 | +2.9% [+1.3%, +4.5%] | 0.001 | positive | improvement below MME; practically equivalent (90% CI inside +-MME) | +2.9% [+1.3%, +4.5%] |
| g48 | S2 | A1 | 1,444,417 | 2,677 | +7.8% [-3.0%, +19.8%] | 0.164 | undetermined | inconclusive | +6.5% [-4.6%, +18.6%] |
| g48 | S2 | B1 | 1,395,137 | 6,650 | +2.8% [-1.2%, +6.5%] | 0.204 | undetermined | inconclusive | +2.9% [-1.1%, +6.8%] |
| g48 | S2 | B2 | 1,078,110 | 13,427 | +2.4% [+0.7%, +4.2%] | 0.002 | positive | improvement below MME; practically equivalent (90% CI inside +-MME) | +2.4% [+0.8%, +4.2%] |

## Sign agreement with the main calendar on S2

| Variant | A1 | B1 | B2 |
| --- | --- | --- | --- |
| B30 | same sign | OPPOSITE SIGN | same sign |
| W90 | same sign | same sign | same sign |
| main_v1 | same sign | OPPOSITE SIGN | same sign |
| B90 | same sign | OPPOSITE SIGN | same sign |
| g48 | same sign | same sign | same sign |
| H28 | same sign | same sign | same sign |
