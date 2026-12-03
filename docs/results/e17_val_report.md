# E1.7 sensitivities on the val (dry run, not the test): Q2 -> Q5, tuned parameters of the main calendar

Robustness of the sign and size of the primary effect, not new tests (prereg section 3 item 5). r = AP_Q5 / AP_Q2 - 1, 95% CI from the paired user-cluster bootstrap (1,000 replicates), seed 17. Sensitivity calendars use tier S2 (the tuned parameters were found on S2); rows of `main` are the main calendar on the same tier S2 and on S3. The H28 and g48 calendars have other evaluation origins, so their AP levels are not comparable to the main calendar's; the sign and the size of r are.

| Variant | tier | Outcome | rows | positives | r [95% CI] | p | direction | reading | E-retro r [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| main | S2 | A1 | 845,126 | 2,020 | +8.6% [-0.1%, +19.2%] | 0.056 | undetermined | inconclusive | +8.6% [-0.3%, +19.0%] |
| main | S2 | B1 | 820,291 | 3,720 | +2.1% [-4.1%, +7.6%] | 0.544 | undetermined | inconclusive | +2.1% [-4.1%, +7.6%] |
| main | S2 | B2 | 649,576 | 12,001 | +0.8% [-1.2%, +2.6%] | 0.486 | undetermined | inconclusive; practically equivalent (90% CI inside +-MME) | +0.8% [-1.2%, +2.6%] |
| main | S3 | A1 | 4,235,198 | 10,087 | +7.7% [+3.9%, +10.9%] | 0.001 | positive | improvement, point >= MME (lower bound < MME) | +7.6% [+3.8%, +11.0%] |
| main | S3 | B1 | 4,114,533 | 18,203 | +2.3% [+0.7%, +3.8%] | 0.002 | positive | improvement below MME; practically equivalent (90% CI inside +-MME) | +2.3% [+0.6%, +3.8%] |
| main | S3 | B2 | 3,254,563 | 59,553 | +1.7% [+1.0%, +2.4%] | 0.001 | positive | improvement below MME; practically equivalent (90% CI inside +-MME) | +1.7% [+1.0%, +2.4%] |
| main_v1 | S2 | A1 | 831,094 | 1,797 | +9.2% [-3.0%, +20.7%] | 0.122 | undetermined | inconclusive | +8.9% [-3.5%, +21.0%] |
| main_v1 | S2 | B1 | 808,442 | 3,810 | +7.3% [+2.1%, +13.0%] | 0.002 | positive | improvement, point >= MME (lower bound < MME) | +7.4% [+2.1%, +13.1%] |
| main_v1 | S2 | B2 | 645,317 | 9,799 | +0.6% [-1.6%, +2.5%] | 0.608 | undetermined | inconclusive; practically equivalent (90% CI inside +-MME) | +0.5% [-1.6%, +2.5%] |
| B30 | S2 | A1 | 936,900 | 2,087 | +18.7% [+9.8%, +30.2%] | 0.001 | positive | effect >= MME established | +18.8% [+9.8%, +30.3%] |
| B30 | S2 | B1 | 910,590 | 3,963 | +5.4% [-0.4%, +10.6%] | 0.062 | undetermined | inconclusive | +5.3% [-0.4%, +10.6%] |
| B30 | S2 | B2 | 735,443 | 12,849 | +1.8% [-0.3%, +3.8%] | 0.096 | undetermined | inconclusive; practically equivalent (90% CI inside +-MME) | +1.8% [-0.3%, +3.7%] |
| B90 | S2 | A1 | 774,521 | 1,951 | +11.0% [+2.1%, +21.4%] | 0.012 | positive | improvement, point >= MME (lower bound < MME) | +11.0% [+2.1%, +21.4%] |
| B90 | S2 | B1 | 751,721 | 3,499 | +2.3% [-3.5%, +8.4%] | 0.424 | undetermined | inconclusive | +2.3% [-3.5%, +8.4%] |
| B90 | S2 | B2 | 586,838 | 11,291 | +2.4% [+0.4%, +3.9%] | 0.020 | positive | improvement below MME; practically equivalent (90% CI inside +-MME) | +2.4% [+0.4%, +3.9%] |
| W90 | S2 | A1 | 962,891 | 2,044 | +14.3% [+3.9%, +26.9%] | 0.010 | positive | improvement, point >= MME (lower bound < MME) | +14.2% [+3.8%, +26.8%] |
| W90 | S2 | B1 | 935,755 | 3,824 | +1.9% [-3.3%, +7.7%] | 0.416 | undetermined | inconclusive | +1.9% [-3.4%, +7.7%] |
| W90 | S2 | B2 | 760,513 | 12,352 | +1.3% [-0.6%, +3.2%] | 0.180 | undetermined | inconclusive; practically equivalent (90% CI inside +-MME) | +1.3% [-0.6%, +3.3%] |
| H28 | S2 | A1 | 831,094 | 3,781 | +13.2% [+5.0%, +20.8%] | 0.002 | positive | improvement, point >= MME (lower bound < MME) | +13.2% [+4.8%, +20.6%] |
| H28 | S2 | B1 | 808,442 | 7,418 | +1.8% [-2.1%, +5.8%] | 0.372 | undetermined | inconclusive | +1.8% [-2.0%, +5.8%] |
| H28 | S2 | B2 | 645,317 | 21,382 | +2.0% [+0.7%, +3.3%] | 0.006 | positive | improvement below MME; practically equivalent (90% CI inside +-MME) | +2.0% [+0.7%, +3.3%] |
| g48 | S2 | A1 | 558,906 | 1,288 | +15.7% [+4.7%, +27.9%] | 0.002 | positive | improvement, point >= MME (lower bound < MME) | +15.9% [+4.4%, +27.1%] |
| g48 | S2 | B1 | 542,880 | 2,581 | +0.9% [-4.4%, +6.2%] | 0.732 | undetermined | inconclusive | +0.8% [-4.4%, +6.2%] |
| g48 | S2 | B2 | 430,931 | 7,629 | +2.0% [+0.1%, +4.0%] | 0.042 | positive | improvement below MME; practically equivalent (90% CI inside +-MME) | +2.0% [+0.1%, +4.0%] |

## Sign agreement with the main calendar on S2

| Variant | A1 | B1 | B2 |
| --- | --- | --- | --- |
| W90 | same sign | same sign | same sign |
| g48 | same sign | same sign | same sign |
| B90 | same sign | same sign | same sign |
| B30 | same sign | same sign | same sign |
| main_v1 | same sign | same sign | same sign |
| H28 | same sign | same sign | same sign |
