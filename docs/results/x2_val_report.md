# X2 on the val: where the gain of Q5 comes from (descriptive)

Q5 is retrained identically to the ladder (tier S2, tuned parameters, CPU) and scored on a fixed 25% of the users of tier S3 (`user_id % 4 == 0`). These analyses explain the model and not behaviour. The Q5 features hold no category of the source items, so a *family* is surface x action of the source events (marketplace/offers); categories would need a new event-derived block and are not part of this report. LightGBM has no SHAP interaction values: the naive vs non-naive contrast of the mean source SHAP stands in for the interaction.

## A1: 1,058,677 rows, 2,638 positives, 100 rounds

### Grouped permutation importance (relative AP change when the group is shuffled; 95% CI, paired user-cluster bootstrap)

| group | all | naive | aware | highintent |
| --- | --- | --- | --- | --- |
| ref/tgt | -60.3% [-66.1%, -53.5%] | -22.2% [-36.2%, -14.6%] | -30.8% [-52.8%, -6.0%] | -37.0% [-48.3%, -23.7%] |
| domain/offers | -37.2% [-44.0%, -29.4%] | -70.1% [-76.1%, -61.0%] | -0.8% [-25.6%, +23.1%] | -25.5% [-37.8%, -9.5%] |
| window/60d | -21.5% [-29.9%, -13.2%] | -56.2% [-64.9%, -46.1%] | +5.1% [-26.1%, +33.8%] | -14.1% [-29.7%, +2.6%] |
| domain/marketplace | -8.0% [-12.5%, -3.1%] | -12.4% [-25.5%, -3.2%] | -7.8% [-25.0%, +8.7%] | -5.5% [-13.5%, +3.4%] |
| family/marketplace/other/view | -6.9% [-10.3%, -3.5%] | -5.0% [-7.9%, -0.4%] | -4.9% [-16.7%, +5.5%] | -5.8% [-10.8%, +1.0%] |
| family/offers/volume | -6.2% [-10.6%, -0.0%] | -18.1% [-32.6%, -7.8%] | +11.0% [-9.3%, +25.6%] | -8.1% [-14.5%, +3.4%] |
| ref/act | -5.7% [-12.2%, -0.0%] | -12.3% [-25.9%, -2.9%] | +10.3% [-11.8%, +27.6%] | -8.6% [-18.7%, +2.4%] |
| window/30d | -5.1% [-8.7%, -1.6%] | -10.4% [-25.6%, +0.8%] | +7.7% [-5.3%, +16.7%] | -7.3% [-13.0%, -0.9%] |
| family/offers/-/click | -4.6% [-10.1%, +2.2%] | -20.4% [-35.2%, -10.0%] | +14.8% [-11.7%, +34.3%] | -5.3% [-14.3%, +8.0%] |
| window/7d | -3.0% [-6.4%, +0.3%] | -3.0% [-10.1%, +4.4%] | +10.8% [-4.4%, +26.2%] | -5.5% [-12.0%, +0.5%] |
| family/offers/n_items | -1.9% [-3.6%, -0.6%] | +3.1% [-3.1%, +8.3%] | +3.3% [-3.0%, +8.4%] | -3.5% [-6.6%, -0.7%] |
| window/1d | -1.0% [-2.0%, -0.1%] | -1.6% [-7.4%, +1.1%] | +0.5% [-7.5%, +6.8%] | -2.0% [-4.1%, -0.3%] |
| family/offers/-/view | -0.9% [-4.2%, +2.3%] | -10.4% [-23.0%, -3.4%] | +1.2% [-9.2%, +10.5%] | -0.3% [-5.5%, +5.4%] |
| family/marketplace/search/view | -0.4% [-1.1%, +0.5%] | +2.0% [-1.6%, +10.0%] | -1.4% [-4.2%, +0.7%] | -0.3% [-1.6%, +1.4%] |
| family/marketplace/u2i/click | -0.3% [-1.5%, +0.8%] | +1.5% [+0.4%, +4.4%] | -2.1% [-6.1%, +0.4%] | -0.7% [-2.6%, +1.6%] |
| family/offers/clickout_per_click | -0.3% [-1.3%, +0.4%] | +0.9% [-4.7%, +10.7%] | +0.3% [-5.5%, +5.6%] | -1.0% [-2.7%, +0.4%] |
| family/marketplace/search/clickout | -0.3% [-1.3%, +0.6%] | -0.7% [-1.9%, -0.0%] | +0.4% [-1.1%, +2.5%] | -0.4% [-2.3%, +1.6%] |
| family/marketplace/search/click | -0.3% [-1.3%, +0.6%] | -0.3% [-0.8%, +0.2%] | -0.4% [-2.1%, +1.3%] | -0.3% [-2.4%, +1.4%] |
| family/marketplace/u2i/view | -0.2% [-2.9%, +2.0%] | -3.8% [-14.9%, +2.7%] | +4.5% [-5.1%, +16.0%] | +0.2% [-5.0%, +4.8%] |
| family/marketplace/click_per_view | -0.1% [-0.5%, +0.3%] | -0.7% [-4.7%, +1.0%] | -1.8% [-6.7%, -0.0%] | -0.1% [-0.9%, +0.6%] |
| family/marketplace/catalog/click | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] |
| family/marketplace/catalog/clickout | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] |
| family/marketplace/i2i/click | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] |
| family/marketplace/i2i/clickout | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] |
| family/marketplace/other/click | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] |
| ... 11 more groups in the JSON | | | | |

### TreeSHAP by group (mean |sum of the SHAP values of the group| per row, log-odds)

| group | all | naive | aware | highintent |
| --- | --- | --- | --- | --- |
| domain/marketplace | 0.1492 | 0.1478 | 0.2172 | 0.1965 |
| domain/offers | 0.6266 | 0.6242 | 0.7224 | 0.7659 |
| ref/act | 0.1878 | 0.1862 | 0.2431 | 0.3153 |
| ref/tgt | 0.0640 | 0.0312 | 1.4110 | 2.0079 |

Mean source SHAP, naive minus non-naive: -0.8358 [-0.8629, -0.8092] (mean sum of the SHAP values of all source features, naive minus non-naive cohort; stands in for the SHAP interaction (not available in LightGBM)).

Top families by mean |SHAP| among naive users:

| family | mean |SHAP| naive | mean SHAP naive |
| --- | --- | --- |
| offers/-/view | 0.2053 | -0.0384 |
| offers/-/click | 0.1503 | -0.0300 |
| marketplace/other/view | 0.1017 | -0.0077 |
| marketplace/u2i/view | 0.0840 | -0.0045 |
| offers/-/clickout | 0.0714 | -0.0219 |
| offers/n_items | 0.0584 | -0.0023 |
| marketplace/n_items | 0.0360 | -0.0003 |
| offers/click_per_view | 0.0276 | -0.0017 |
| marketplace/u2i/click | 0.0106 | +0.0008 |
| offers/clickout_per_click | 0.0078 | -0.0028 |
| marketplace/search/view | 0.0031 | -0.0003 |
| marketplace/search/clickout | 0.0016 | +0.0001 |

### Bridge table (model-free): naive users who touched the family in the last 60 days vs not

| family | touched n | not touched n | rate touched | rate not | lift [95% CI] | mean |SHAP| naive |
| --- | --- | --- | --- | --- | --- | --- |
| offers/n_items | 902,676 | 134,167 | 0.0022 | 0.0003 | 8.50 [6.00, 13.58] | 0.0584 |
| offers/-/view | 901,884 | 134,959 | 0.0022 | 0.0003 | 8.09 [5.76, 12.32] | 0.2053 |
| offers/-/clickout | 121,687 | 915,156 | 0.0066 | 0.0013 | 4.89 [4.35, 5.54] | 0.0714 |
| offers/-/click | 386,211 | 650,632 | 0.0038 | 0.0009 | 4.30 [3.85, 4.83] | 0.1503 |
| marketplace/search/clickout | 7,193 | 1,029,650 | 0.0072 | 0.0019 | 3.75 [2.61, 5.04] | 0.0016 |
| offers/-/like | 14,540 | 1,022,303 | 0.0067 | 0.0019 | 3.55 [2.66, 4.39] | 0.0000 |
| marketplace/catalog/clickout | 5,069 | 1,031,774 | 0.0059 | 0.0019 | 3.04 [1.68, 4.83] | 0.0000 |
| marketplace/search/click | 16,776 | 1,020,067 | 0.0053 | 0.0019 | 2.78 [2.15, 3.60] | 0.0010 |
| marketplace/other/clickout | 8,310 | 1,028,533 | 0.0052 | 0.0019 | 2.67 [1.49, 3.75] | 0.0000 |
| marketplace/search/view | 22,772 | 1,014,071 | 0.0049 | 0.0019 | 2.59 [2.03, 3.24] | 0.0031 |
| marketplace/catalog/view | 56,842 | 980,001 | 0.0046 | 0.0018 | 2.54 [2.13, 2.97] | 0.0008 |
| marketplace/catalog/click | 23,034 | 1,013,809 | 0.0045 | 0.0019 | 2.37 [1.77, 2.96] | 0.0000 |
| marketplace/other/click | 11,847 | 1,024,996 | 0.0041 | 0.0019 | 2.13 [1.53, 2.89] | 0.0000 |
| marketplace/other/view | 312,980 | 723,863 | 0.0030 | 0.0015 | 1.93 [1.73, 2.21] | 0.1017 |
| marketplace/i2i/clickout | 2,691 | 1,034,152 | 0.0033 | 0.0020 | 1.71 [0.39, 3.22] | 0.0000 |

Spearman correlation between the lift ranking and the SHAP ranking over 21 families: +0.31 (p = 0.167).

### Recency: naive users by the shortest window with a source event (reference: last source event within 60 days, i.e. 30 to 60 days before the origin)

| last source event within | n | rate | rate of the reference | lift vs reference [95% CI] |
| --- | --- | --- | --- | --- |
| 60 d (reference) | 188,099 | 0.0004 | 0.0004 | 1.00 |
| 1 d | 167,119 | 0.0042 | 0.0004 | 10.85 [7.97, 15.48] |
| 7 d | 318,313 | 0.0025 | 0.0004 | 6.48 [4.94, 9.39] |
| 30 d | 363,312 | 0.0013 | 0.0004 | 3.26 [2.46, 4.72] |

Naive users with no source event in 60 days: 0 users, 0 adopters (not used as a reference: a lift against zero adopters is undefined).

### Re-ranking: users in the top p% by Q5 and not by Q2 (moved in) vs in the top by Q2 and not by Q5 (moved out), tier S3

| top | cohort | overlap of the two top sets | moved in n | rate moved in | moved out n | rate moved out | ratio [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | all | 0.70 | 3,181 | 0.0233 | 3,181 | 0.0179 | 1.30 [0.85, 1.93] |
| 1% | naive | 0.28 | 2,070 | 0.0222 | 1,085 | 0.0120 | 1.85 [1.03, 3.99] |
| 5% | all | 0.71 | 15,409 | 0.0108 | 15,409 | 0.0050 | 2.17 [1.60, 2.92] |
| 5% | naive | 0.58 | 15,068 | 0.0110 | 13,462 | 0.0048 | 2.30 [1.65, 3.11] |

## B1: 1,028,510 rows, 4,529 positives, 90 rounds

### Grouped permutation importance (relative AP change when the group is shuffled; 95% CI, paired user-cluster bootstrap)

| group | all | naive | aware | highintent |
| --- | --- | --- | --- | --- |
| ref/tgt | -57.3% [-61.4%, -54.1%] | -40.6% [-52.6%, -22.9%] | -48.5% [-54.5%, -45.1%] | -15.8% [-36.7%, +15.9%] |
| ref/act | -16.4% [-20.4%, -12.1%] | -35.7% [-47.2%, -21.7%] | -16.4% [-22.4%, -10.3%] | -7.2% [-20.9%, +16.1%] |
| domain/retail | -2.2% [-4.6%, +0.3%] | -7.1% [-16.1%, +0.7%] | -1.4% [-5.7%, +3.1%] | -1.8% [-14.0%, +5.8%] |
| family/offers/n_items | -0.9% [-2.3%, +0.4%] | -1.5% [-6.3%, +3.7%] | -2.2% [-4.3%, -0.7%] | +5.3% [-3.0%, +15.5%] |
| domain/offers | -0.6% [-3.2%, +2.3%] | -30.7% [-40.0%, -16.0%] | -2.1% [-5.6%, +1.1%] | +15.5% [+2.4%, +30.5%] |
| family/retail/n_items | -0.3% [-1.1%, +0.2%] | -0.4% [-5.7%, +14.7%] | +0.1% [-0.8%, +1.0%] | +0.1% [-1.1%, +2.1%] |
| family/offers/-/view | -0.3% [-0.8%, +0.2%] | -0.6% [-3.2%, +1.1%] | -0.4% [-1.3%, +0.3%] | +0.0% [-1.9%, +1.8%] |
| family/offers/volume | -0.3% [-1.0%, +0.2%] | +2.8% [-4.1%, +24.9%] | -0.4% [-1.8%, +0.2%] | +0.3% [-2.3%, +2.4%] |
| family/retail/other/order | -0.3% [-1.2%, +0.5%] | -0.7% [-3.9%, +1.4%] | -0.1% [-2.2%, +1.5%] | +0.2% [-1.0%, +2.7%] |
| window/30d | -0.2% [-2.2%, +1.8%] | -3.8% [-11.4%, +1.6%] | +0.6% [-3.4%, +4.2%] | +4.7% [-5.5%, +15.4%] |
| family/retail/volume | -0.2% [-1.1%, +0.6%] | -2.0% [-4.4%, +2.2%] | +0.7% [-1.1%, +2.6%] | -1.5% [-7.4%, +2.5%] |
| family/retail/click_per_view | -0.2% [-0.3%, -0.0%] | +0.2% [-0.2%, +1.6%] | -0.0% [-0.3%, +0.4%] | -0.1% [-0.6%, +0.1%] |
| family/retail/catalog/click | -0.1% [-0.4%, +0.1%] | +0.1% [-0.1%, +0.8%] | -0.1% [-1.5%, +0.4%] | -0.0% [-0.2%, +0.1%] |
| family/retail/main/added_to_cart | -0.1% [-0.2%, +0.0%] | +0.2% [-0.5%, +2.0%] | -0.1% [-0.4%, +0.1%] | -0.0% [-0.2%, +0.2%] |
| family/offers/clickout_per_click | -0.0% [-0.6%, +0.3%] | +0.1% [-0.4%, +0.7%] | -0.1% [-1.6%, +0.6%] | +0.5% [-0.2%, +1.3%] |
| family/retail/catalog/view | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] |
| family/retail/catalog/added_to_cart | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] |
| family/retail/i2i/view | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] |
| family/retail/i2i/click | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] |
| family/retail/i2i/added_to_cart | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] |
| family/retail/main/click | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] |
| family/retail/search/view | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] |
| family/retail/search/added_to_cart | +0.0% [-0.2%, +0.2%] | +0.1% [-0.2%, +1.3%] | +0.1% [-0.2%, +0.6%] | -0.2% [-0.9%, +0.1%] |
| family/retail/main/view | +0.0% [-0.1%, +0.1%] | +0.0% [+0.0%, +0.0%] | +0.0% [-0.1%, +0.1%] | +0.1% [+0.0%, +0.1%] |
| family/retail/search/click | +0.1% [-1.0%, +0.9%] | +0.5% [-0.5%, +3.2%] | +0.5% [-1.6%, +1.9%] | +0.4% [-1.1%, +2.7%] |
| ... 7 more groups in the JSON | | | | |

### TreeSHAP by group (mean |sum of the SHAP values of the group| per row, log-odds)

| group | all | naive | aware | highintent |
| --- | --- | --- | --- | --- |
| domain/retail | 0.0177 | 0.0113 | 0.0226 | 0.0366 |
| domain/offers | 0.1488 | 0.1788 | 0.1248 | 0.1420 |
| ref/act | 0.2783 | 0.2682 | 0.2855 | 0.3987 |
| ref/tgt | 0.5374 | 0.5365 | 0.5280 | 1.9552 |

Mean source SHAP, naive minus non-naive: -0.0628 [-0.0654, -0.0605] (mean sum of the SHAP values of all source features, naive minus non-naive cohort; stands in for the SHAP interaction (not available in LightGBM)).

Top families by mean |SHAP| among naive users:

| family | mean |SHAP| naive | mean SHAP naive |
| --- | --- | --- |
| offers/-/click | 0.0669 | -0.0134 |
| offers/-/clickout | 0.0606 | -0.0153 |
| offers/n_items | 0.0319 | -0.0054 |
| offers/click_per_view | 0.0142 | -0.0017 |
| offers/-/view | 0.0137 | -0.0046 |
| offers/clickout_per_click | 0.0050 | -0.0008 |
| offers/-/like | 0.0044 | -0.0002 |
| retail/n_items | 0.0030 | -0.0007 |
| retail/other/order | 0.0015 | -0.0004 |
| retail/search/click | 0.0009 | -0.0008 |
| retail/click_per_view | 0.0001 | -0.0001 |
| retail/main/added_to_cart | 0.0001 | -0.0001 |

### Bridge table (model-free): naive users who touched the family in the last 60 days vs not

| family | touched n | not touched n | rate touched | rate not | lift [95% CI] | mean |SHAP| naive |
| --- | --- | --- | --- | --- | --- | --- |
| retail/search/view | 373 | 455,737 | 0.0161 | 0.0017 | 9.62 [1.66, 19.27] | 0.0000 |
| retail/main/added_to_cart | 455 | 455,655 | 0.0154 | 0.0017 | 9.21 [2.55, 16.99] | 0.0001 |
| retail/search/added_to_cart | 624 | 455,486 | 0.0128 | 0.0017 | 7.68 [2.87, 13.85] | 0.0001 |
| retail/i2i/added_to_cart | 588 | 455,522 | 0.0119 | 0.0017 | 7.13 [1.98, 13.67] | 0.0000 |
| retail/other/order | 5,627 | 450,483 | 0.0107 | 0.0016 | 6.78 [4.65, 8.89] | 0.0015 |
| retail/catalog/click | 575 | 455,535 | 0.0104 | 0.0017 | 6.24 [1.03, 11.49] | 0.0001 |
| retail/catalog/added_to_cart | 597 | 455,513 | 0.0101 | 0.0017 | 6.01 [1.02, 11.33] | 0.0000 |
| retail/n_items | 6,811 | 449,299 | 0.0094 | 0.0016 | 6.00 [4.18, 7.84] | 0.0030 |
| retail/search/click | 594 | 455,516 | 0.0084 | 0.0017 | 5.03 [1.13, 8.80] | 0.0009 |
| offers/-/clickout | 45,226 | 410,884 | 0.0044 | 0.0014 | 3.16 [2.62, 3.87] | 0.0606 |
| offers/-/click | 162,508 | 293,602 | 0.0028 | 0.0011 | 2.60 [2.19, 3.10] | 0.0669 |
| offers/-/like | 6,584 | 449,526 | 0.0038 | 0.0017 | 2.30 [1.29, 3.59] | 0.0044 |
| offers/-/view | 455,382 | 728 | 0.0017 | 0.0014 | 1.23 [0.39, 1.35] | 0.0137 |
| offers/n_items | 455,903 | 207 | 0.0017 | 0.0048 | 0.35 [0.11, 0.41] | 0.0319 |

Spearman correlation between the lift ranking and the SHAP ranking over 14 families: -0.78 (p = 0.001).

### Recency: naive users by the shortest window with a source event (reference: last source event within 60 days, i.e. 30 to 60 days before the origin)

| last source event within | n | rate | rate of the reference | lift vs reference [95% CI] |
| --- | --- | --- | --- | --- |
| 60 d (reference) | 101,039 | 0.0009 | 0.0009 | 1.00 |
| 1 d | 61,530 | 0.0033 | 0.0009 | 3.47 [2.52, 4.52] |
| 7 d | 126,788 | 0.0020 | 0.0009 | 2.11 [1.59, 2.66] |
| 30 d | 166,753 | 0.0013 | 0.0009 | 1.40 [1.09, 1.88] |

Naive users with no source event in 60 days: 0 users, 0 adopters (not used as a reference: a lift against zero adopters is undefined).

### Re-ranking: users in the top p% by Q5 and not by Q2 (moved in) vs in the top by Q2 and not by Q5 (moved out), tier S3

| top | cohort | overlap of the two top sets | moved in n | rate moved in | moved out n | rate moved out | ratio [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | all | 0.78 | 2,289 | 0.0306 | 2,289 | 0.0258 | 1.19 [0.85, 1.72] |
| 1% | naive | 0.00 | 0 | 0.0000 | 0 | 0.0000 | nan [nan, nan] |
| 5% | all | 0.84 | 8,016 | 0.0157 | 8,016 | 0.0132 | 1.19 [0.89, 1.59] |
| 5% | naive | 0.00 | 8 | 0.0000 | 0 | 0.0000 | nan [nan, nan] |

## B2: 814,440 rows, 14,879 positives, 170 rounds

### Grouped permutation importance (relative AP change when the group is shuffled; 95% CI, paired user-cluster bootstrap)

| group | all | naive | aware | highintent |
| --- | --- | --- | --- | --- |
| ref/tgt | -41.7% [-43.8%, -39.3%] | -26.0% [-48.6%, -10.2%] | -35.8% [-38.0%, -33.1%] | -19.7% [-28.9%, -8.7%] |
| ref/act | -18.8% [-21.1%, -16.7%] | -4.7% [-33.8%, +49.9%] | -18.1% [-20.3%, -15.9%] | -15.7% [-24.0%, -6.0%] |
| domain/marketplace | -4.2% [-5.8%, -2.6%] | -2.4% [-26.6%, +16.6%] | -3.1% [-4.6%, -1.3%] | -15.5% [-24.4%, -6.2%] |
| window/60d | -3.2% [-4.5%, -2.0%] | -20.6% [-45.3%, -4.2%] | -4.0% [-5.5%, -2.8%] | -2.0% [-7.8%, +3.7%] |
| domain/retail | -3.2% [-4.9%, -1.9%] | -14.7% [-40.6%, +3.0%] | -4.4% [-5.8%, -3.1%] | +4.4% [-2.2%, +11.9%] |
| family/marketplace/other/view | -1.8% [-2.5%, -1.1%] | -12.7% [-24.6%, +2.7%] | -1.5% [-2.2%, -0.8%] | -5.0% [-8.7%, -1.4%] |
| family/retail/volume | -1.3% [-2.3%, -0.5%] | -8.1% [-24.9%, +4.8%] | -1.9% [-2.9%, -1.1%] | +2.1% [-2.1%, +6.9%] |
| window/30d | -0.6% [-1.4%, +0.3%] | -0.7% [-10.6%, +19.6%] | -0.6% [-1.4%, +0.2%] | -2.3% [-7.7%, +3.3%] |
| family/retail/n_items | -0.5% [-1.1%, -0.1%] | +1.3% [-6.6%, +17.7%] | -0.9% [-1.4%, -0.4%] | +0.9% [-1.1%, +3.1%] |
| family/marketplace/volume | -0.4% [-0.8%, +0.0%] | -4.6% [-19.0%, +0.4%] | -0.2% [-0.5%, +0.1%] | -3.0% [-5.3%, -0.4%] |
| family/marketplace/other/click | -0.1% [-0.3%, +0.1%] | +4.5% [-0.5%, +16.0%] | -0.0% [-0.2%, +0.1%] | -0.9% [-2.5%, +0.4%] |
| family/retail/other/order | -0.1% [-0.2%, -0.0%] | +0.0% [-0.3%, +0.4%] | -0.2% [-0.3%, -0.0%] | +0.0% [-0.6%, +0.6%] |
| window/7d | -0.1% [-0.4%, +0.2%] | -0.7% [-14.9%, +8.6%] | -0.1% [-0.4%, +0.2%] | -1.2% [-2.7%, +0.6%] |
| family/marketplace/u2i/view | -0.1% [-0.4%, +0.2%] | -0.5% [-11.8%, +17.2%] | +0.0% [-0.2%, +0.4%] | -0.5% [-1.7%, +1.5%] |
| window/1d | -0.1% [-0.3%, +0.1%] | -3.8% [-19.9%, +0.7%] | -0.1% [-0.3%, +0.1%] | -0.3% [-1.3%, +1.4%] |
| family/retail/main/added_to_cart | -0.1% [-0.3%, +0.1%] | -0.5% [-1.9%, +0.4%] | -0.1% [-0.3%, +0.1%] | +0.1% [-0.7%, +1.0%] |
| family/marketplace/u2i/clickout | -0.0% [-0.1%, +0.0%] | +0.0% [-0.2%, +0.2%] | -0.0% [-0.1%, +0.0%] | -0.2% [-0.5%, +0.0%] |
| family/retail/catalog/click | -0.0% [-0.1%, +0.0%] | +0.0% [+0.0%, +0.0%] | -0.0% [-0.1%, -0.0%] | +0.0% [-0.3%, +0.3%] |
| family/retail/catalog/added_to_cart | -0.0% [-0.1%, +0.0%] | +0.0% [-0.0%, +0.1%] | -0.0% [-0.1%, +0.0%] | +0.1% [+0.0%, +0.6%] |
| family/retail/catalog/view | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] |
| family/retail/i2i/view | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] |
| family/retail/i2i/click | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] |
| family/retail/main/view | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] |
| family/marketplace/catalog/clickout | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] |
| family/marketplace/i2i/clickout | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] |
| ... 19 more groups in the JSON | | | | |

### TreeSHAP by group (mean |sum of the SHAP values of the group| per row, log-odds)

| group | all | naive | aware | highintent |
| --- | --- | --- | --- | --- |
| domain/retail | 0.0238 | 0.0170 | 0.0248 | 0.0480 |
| domain/marketplace | 0.1044 | 0.1340 | 0.0986 | 0.1327 |
| ref/act | 0.2567 | 0.2876 | 0.2488 | 0.4703 |
| ref/tgt | 0.4316 | 1.0087 | 0.3179 | 0.9954 |

Mean source SHAP, naive minus non-naive: +0.0106 [+0.0076, +0.0133] (mean sum of the SHAP values of all source features, naive minus non-naive cohort; stands in for the SHAP interaction (not available in LightGBM)).

Top families by mean |SHAP| among naive users:

| family | mean |SHAP| naive | mean SHAP naive |
| --- | --- | --- |
| marketplace/other/view | 0.1087 | +0.0062 |
| marketplace/u2i/view | 0.0195 | -0.0140 |
| marketplace/catalog/view | 0.0155 | +0.0001 |
| marketplace/n_items | 0.0129 | +0.0041 |
| marketplace/u2i/click | 0.0083 | +0.0018 |
| marketplace/click_per_view | 0.0075 | +0.0024 |
| retail/n_items | 0.0053 | -0.0025 |
| marketplace/catalog/click | 0.0042 | +0.0003 |
| marketplace/clickout_per_click | 0.0040 | +0.0003 |
| marketplace/other/click | 0.0027 | -0.0000 |
| marketplace/i2i/click | 0.0014 | +0.0004 |
| marketplace/i2i/view | 0.0013 | -0.0003 |

### Bridge table (model-free): naive users who touched the family in the last 60 days vs not

| family | touched n | not touched n | rate touched | rate not | lift [95% CI] | mean |SHAP| naive |
| --- | --- | --- | --- | --- | --- | --- |
| retail/n_items | 660 | 127,242 | 0.0152 | 0.0047 | 3.25 [1.19, 5.86] | 0.0053 |
| marketplace/other/view | 45,887 | 82,015 | 0.0064 | 0.0038 | 1.71 [1.39, 2.07] | 0.1087 |
| marketplace/catalog/view | 6,708 | 121,194 | 0.0076 | 0.0046 | 1.67 [1.12, 2.31] | 0.0155 |
| marketplace/u2i/clickout | 1,023 | 126,879 | 0.0078 | 0.0047 | 1.67 [0.37, 3.32] | 0.0003 |
| marketplace/other/click | 1,125 | 126,777 | 0.0062 | 0.0047 | 1.32 [0.19, 2.92] | 0.0027 |
| marketplace/i2i/click | 3,423 | 124,479 | 0.0058 | 0.0047 | 1.25 [0.63, 2.01] | 0.0014 |
| marketplace/u2i/click | 17,954 | 109,948 | 0.0053 | 0.0046 | 1.16 [0.87, 1.43] | 0.0083 |
| marketplace/i2i/view | 10,335 | 117,567 | 0.0052 | 0.0047 | 1.12 [0.78, 1.46] | 0.0013 |
| marketplace/catalog/click | 2,892 | 125,010 | 0.0052 | 0.0047 | 1.10 [0.50, 1.84] | 0.0042 |
| marketplace/u2i/view | 106,530 | 21,372 | 0.0044 | 0.0062 | 0.72 [0.58, 0.93] | 0.0195 |
| marketplace/search/view | 5,500 | 122,402 | 0.0033 | 0.0048 | 0.68 [0.38, 1.15] | 0.0007 |
| marketplace/search/click | 3,604 | 124,298 | 0.0031 | 0.0048 | 0.64 [0.29, 1.19] | 0.0012 |
| marketplace/n_items | 127,719 | 183 | 0.0047 | 0.0109 | 0.43 [0.13, 0.54] | 0.0129 |

Spearman correlation between the lift ranking and the SHAP ranking over 13 families: +0.22 (p = 0.471).

### Recency: naive users by the shortest window with a source event (reference: last source event within 60 days, i.e. 30 to 60 days before the origin)

| last source event within | n | rate | rate of the reference | lift vs reference [95% CI] |
| --- | --- | --- | --- | --- |
| 60 d (reference) | 48,187 | 0.0038 | 0.0038 | 1.00 |
| 1 d | 7,632 | 0.0052 | 0.0038 | 1.39 [0.96, 1.90] |
| 7 d | 21,912 | 0.0060 | 0.0038 | 1.58 [1.29, 2.03] |
| 30 d | 50,171 | 0.0050 | 0.0038 | 1.32 [1.05, 1.66] |

Naive users with no source event in 60 days: 0 users, 0 adopters (not used as a reference: a lift against zero adopters is undefined).

### Re-ranking: users in the top p% by Q5 and not by Q2 (moved in) vs in the top by Q2 and not by Q5 (moved out), tier S3

| top | cohort | overlap of the two top sets | moved in n | rate moved in | moved out n | rate moved out | ratio [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | all | 0.76 | 1,969 | 0.0950 | 1,969 | 0.0813 | 1.17 [0.94, 1.46] |
| 1% | naive | 0.00 | 0 | 0.0000 | 0 | 0.0000 | nan [nan, nan] |
| 5% | all | 0.87 | 5,146 | 0.0618 | 5,146 | 0.0480 | 1.29 [1.10, 1.51] |
| 5% | naive | 0.00 | 0 | 0.0000 | 0 | 0.0000 | nan [nan, nan] |

