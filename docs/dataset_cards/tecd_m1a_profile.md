# T-ECD Small: M1a profile (train + val only)

Outcome tables use days < 1264 only; origins are the train and val origins of the main calendar (W=60, B=60, H=14, g=12h). Reviews are excluded from `first_ts` and from `active`.

## G1a (data only)

```json
{
 "A1": {
  "val_pos_per_origin": [
   3391,
   2861,
   3069
  ],
  "val_prevalence": [
   0.002466,
   0.002061,
   0.00219
  ],
  "val_pos_rows_total": 9321,
  "min_pos_per_origin_ge_300": true,
  "val_rows_ge_1000": true,
  "val_embargo_over_pos": [
   0.0145,
   0.0115,
   0.0147
  ],
  "val_src_history_pos_share": 1.0,
  "trainval_src_history_pos_share": 0.9999,
  "val_naive_pos_share": 0.7694,
  "val_review_pos_share": 0.0344,
  "trainval_review_pos_share": 0.041,
  "val_has_marketplace_pos": 0.6787,
  "val_has_offers_pos": 0.9896,
  "src_history_ge_20pct": true,
  "reviews_ge_5pct_of_pos": false
 },
 "B1": {
  "val_pos_per_origin": [
   6274,
   6291,
   6243
  ],
  "val_prevalence": [
   0.004682,
   0.004654,
   0.00458
  ],
  "val_pos_rows_total": 18808,
  "min_pos_per_origin_ge_300": true,
  "val_rows_ge_1000": true,
  "val_embargo_over_pos": [
   0.0296,
   0.0304,
   0.0231
  ],
  "val_src_history_pos_share": 0.8996,
  "trainval_src_history_pos_share": 0.9046,
  "val_naive_pos_share": 0.1624,
  "val_review_pos_share": 0.0368,
  "trainval_review_pos_share": 0.0484,
  "val_has_retail_pos": 0.1258,
  "val_has_offers_pos": 0.8982,
  "src_history_ge_20pct": true,
  "reviews_ge_5pct_of_pos": false
 },
 "B2": {
  "val_pos_per_origin": [
   17567,
   15180,
   16611
  ],
  "val_prevalence": [
   0.016363,
   0.014092,
   0.015347
  ],
  "val_pos_rows_total": 49358,
  "min_pos_per_origin_ge_300": true,
  "val_rows_ge_1000": true,
  "val_embargo_over_pos": [
   0.0276,
   0.0285,
   0.0187
  ],
  "val_src_history_pos_share": 0.6271,
  "trainval_src_history_pos_share": 0.5659,
  "val_naive_pos_share": 0.0403,
  "val_review_pos_share": 0.0287,
  "trainval_review_pos_share": 0.0378,
  "val_has_retail_pos": 0.0641,
  "val_has_marketplace_pos": 0.6173,
  "src_history_ge_20pct": true,
  "reviews_ge_5pct_of_pos": false
 }
}
```

## Eligible population per origin (A1) and burn-in

| origin | split | active_burn_users | eligible | share_of_last_train |
|---|---|---|---|---|
| 1143 | train | 157524 | 152293 | 0.114 |
| 1150 | train | 741393 | 724182 | 0.543 |
| 1157 | train | 943948 | 922876 | 0.692 |
| 1164 | train | 1074296 | 1050339 | 0.788 |
| 1171 | train | 1162666 | 1136654 | 0.852 |
| 1178 | train | 1217639 | 1190058 | 0.892 |
| 1185 | train | 1261504 | 1232430 | 0.924 |
| 1192 | train | 1305398 | 1273833 | 0.955 |
| 1199 | train | 1339668 | 1306007 | 0.979 |
| 1206 | train | 1368689 | 1333408 | 1.0 |
| 1221 | val | 1414872 | 1375256 | 1.031 |
| 1228 | val | 1429894 | 1388162 | 1.041 |
| 1235 | val | 1444897 | 1401601 | 1.051 |

## Per origin x target

| target | origin | split | active_burn_users | eligible | pos | prevalence | embargo_outcome | pos_confirmed | pos_outcome_rows | pos_dist_outcome_events | pos_repeated_from_prev | src_any_pos | src_any_elig | target_dom_pos | naive_elig | naive_pos | review_pos | n_w_p50_elig | n_w_p90_elig | hist_days_p50_elig | has_marketplace_pos | has_marketplace_elig | has_offers_pos | has_offers_elig | atc30_elig | atc30_pos | has_retail_pos | has_retail_elig |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 1143 | train | 157524 | 152293 | 770 | 0.005056 | 10 | 500 | 21939 | 21939 |  | 1.0 | 1.0 | 0.1948 | 0.9691 | 0.8052 | 0.074 | 127.0 | 615.0 | 60.34 | 0.5883 | 0.5249 | 0.9987 | 0.9499 | 0.0097 | 0.0961 |  |  |
| B1 | 1143 | train | 157524 | 150344 | 1121 | 0.007456 | 27 | 287 | 2804 | 2804 |  | 0.9206 | 0.9549 | 0.9054 | 0.4969 | 0.0946 | 0.0812 | 126.0 | 635.0 | 60.34 |  |  | 0.9197 | 0.9544 |  |  | 0.1552 | 0.0588 |
| B2 | 1143 | train | 157524 | 118426 | 4309 | 0.036386 | 104 | 1538 | 11222 | 11222 |  | 0.5897 | 0.514 | 0.9898 | 0.0648 | 0.0102 | 0.0689 | 96.0 | 388.0 | 60.34 | 0.5686 | 0.5044 |  |  |  |  | 0.0884 | 0.0327 |
| A1 | 1150 | train | 741393 | 724182 | 3098 | 0.004278 | 37 | 2023 | 95354 | 95354 | 421 | 1.0 | 1.0 | 0.1472 | 0.979 | 0.8528 | 0.0568 | 92.0 | 388.0 | 65.13 | 0.5171 | 0.4782 | 0.9971 | 0.9381 | 0.0071 | 0.0762 |  |  |
| B1 | 1150 | train | 741393 | 714306 | 4778 | 0.006689 | 81 | 1207 | 12295 | 12295 | 645 | 0.9221 | 0.9426 | 0.8748 | 0.5401 | 0.1252 | 0.0724 | 92.0 | 392.0 | 65.12 |  |  | 0.9205 | 0.9422 |  |  | 0.1254 | 0.0396 |
| B2 | 1150 | train | 741393 | 591558 | 18710 | 0.031628 | 314 | 5978 | 48414 | 48414 | 2120 | 0.5369 | 0.468 | 0.9843 | 0.0754 | 0.0157 | 0.0553 | 74.0 | 280.0 | 64.95 | 0.5181 | 0.4612 |  |  |  |  | 0.0692 | 0.0226 |
| A1 | 1157 | train | 943948 | 922876 | 3234 | 0.003504 | 54 | 2132 | 114398 | 114398 | 1584 | 1.0 | 1.0 | 0.1571 | 0.9803 | 0.8429 | 0.0532 | 79.0 | 346.0 | 71.19 | 0.5238 | 0.4775 | 0.9951 | 0.9308 | 0.0072 | 0.0887 |  |  |
| B1 | 1157 | train | 943948 | 909120 | 5040 | 0.005544 | 144 | 1262 | 12666 | 12666 | 2273 | 0.9081 | 0.9354 | 0.8714 | 0.5406 | 0.1286 | 0.0663 | 78.0 | 349.0 | 71.19 |  |  | 0.9063 | 0.935 |  |  | 0.1187 | 0.0361 |
| B2 | 1157 | train | 943948 | 757098 | 20291 | 0.026801 | 525 | 6345 | 52240 | 52240 | 9316 | 0.5286 | 0.4664 | 0.9827 | 0.0836 | 0.0173 | 0.0477 | 63.0 | 250.0 | 70.92 | 0.5113 | 0.4604 |  |  |  |  | 0.0671 | 0.0205 |
| A1 | 1164 | train | 1074296 | 1050339 | 2651 | 0.002524 | 49 | 1777 | 91723 | 91723 | 1374 | 0.9996 | 1.0 | 0.1833 | 0.9811 | 0.8167 | 0.0456 | 71.0 | 327.0 | 77.21 | 0.5338 | 0.4783 | 0.9951 | 0.9249 | 0.0067 | 0.1086 |  |  |
| B1 | 1164 | train | 1074296 | 1033385 | 4742 | 0.004589 | 130 | 1194 | 11666 | 11666 | 2301 | 0.8895 | 0.9297 | 0.8661 | 0.54 | 0.1339 | 0.0571 | 71.0 | 329.0 | 77.21 |  |  | 0.8884 | 0.9292 |  |  | 0.1124 | 0.0349 |
| B2 | 1164 | train | 1074296 | 859983 | 18652 | 0.021689 | 456 | 6025 | 47615 | 47615 | 8805 | 0.5355 | 0.4669 | 0.9795 | 0.0907 | 0.0205 | 0.0433 | 56.0 | 235.0 | 76.58 | 0.517 | 0.4612 |  |  |  |  | 0.0666 | 0.0193 |
| A1 | 1171 | train | 1162666 | 1136654 | 2393 | 0.002105 | 28 | 1552 | 75545 | 75545 | 1172 | 0.9996 | 1.0 | 0.1801 | 0.9817 | 0.8199 | 0.0418 | 66.0 | 315.0 | 83.37 | 0.5395 | 0.4801 | 0.9937 | 0.9189 | 0.0065 | 0.1091 |  |  |
| B1 | 1171 | train | 1162666 | 1116859 | 4848 | 0.004341 | 149 | 1215 | 11905 | 11905 | 2195 | 0.8911 | 0.924 | 0.8606 | 0.5384 | 0.1394 | 0.0505 | 66.0 | 316.0 | 83.37 |  |  | 0.8901 | 0.9235 |  |  | 0.1091 | 0.0339 |
| B2 | 1171 | train | 1162666 | 927991 | 20699 | 0.022305 | 456 | 6616 | 52731 | 52731 | 8716 | 0.543 | 0.4684 | 0.979 | 0.0978 | 0.021 | 0.041 | 52.0 | 226.0 | 82.93 | 0.5254 | 0.4631 |  |  |  |  | 0.0665 | 0.0182 |
| A1 | 1178 | train | 1217639 | 1190058 | 3353 | 0.002818 | 35 | 2201 | 105777 | 105777 | 1178 | 1.0 | 1.0 | 0.1467 | 0.9819 | 0.8533 | 0.0426 | 64.0 | 310.0 | 89.99 | 0.5082 | 0.4851 | 0.9943 | 0.9125 | 0.0062 | 0.0844 |  |  |
| B1 | 1178 | train | 1217639 | 1167963 | 5430 | 0.004649 | 126 | 1356 | 13191 | 13191 | 2482 | 0.905 | 0.9178 | 0.8556 | 0.5337 | 0.1444 | 0.0486 | 63.0 | 311.0 | 90.0 |  |  | 0.9039 | 0.9172 |  |  | 0.1129 | 0.0335 |
| B2 | 1178 | train | 1217639 | 967235 | 24581 | 0.025414 | 379 | 7526 | 63164 | 63164 | 11378 | 0.5434 | 0.4731 | 0.9793 | 0.1054 | 0.0207 | 0.0385 | 49.0 | 221.0 | 89.22 | 0.5263 | 0.4681 |  |  |  |  | 0.0658 | 0.0176 |
| A1 | 1185 | train | 1261504 | 1232430 | 3983 | 0.003232 | 43 | 2643 | 144887 | 144887 | 2145 | 1.0 | 1.0 | 0.1406 | 0.982 | 0.8594 | 0.0367 | 62.0 | 313.0 | 96.37 | 0.5152 | 0.4944 | 0.9915 | 0.9056 | 0.006 | 0.0806 |  |  |
| B1 | 1185 | train | 1261504 | 1207960 | 5613 | 0.004647 | 113 | 1295 | 13215 | 13215 | 2811 | 0.8952 | 0.911 | 0.8552 | 0.5246 | 0.1448 | 0.0479 | 61.0 | 314.0 | 96.37 |  |  | 0.8944 | 0.9105 |  |  | 0.1203 | 0.0331 |
| B2 | 1185 | train | 1261504 | 994245 | 23481 | 0.023617 | 505 | 6938 | 60223 | 60223 | 12629 | 0.5458 | 0.482 | 0.9746 | 0.1141 | 0.0254 | 0.0345 | 48.0 | 221.0 | 95.45 | 0.53 | 0.4773 |  |  |  |  | 0.0612 | 0.0168 |
| A1 | 1192 | train | 1305398 | 1273833 | 3196 | 0.002509 | 64 | 1970 | 109878 | 109878 | 1797 | 1.0 | 1.0 | 0.1815 | 0.9822 | 0.8185 | 0.0372 | 60.0 | 316.0 | 102.96 | 0.5548 | 0.5036 | 0.9903 | 0.9008 | 0.0059 | 0.1108 |  |  |
| B1 | 1192 | train | 1305398 | 1247741 | 5958 | 0.004775 | 161 | 1285 | 12977 | 12977 | 2662 | 0.9065 | 0.9064 | 0.7482 | 0.5157 | 0.2518 | 0.0483 | 59.0 | 318.0 | 102.98 |  |  | 0.906 | 0.9058 |  |  | 0.1047 | 0.0334 |
| B2 | 1192 | train | 1305398 | 1020200 | 19933 | 0.019538 | 538 | 5902 | 49792 | 49792 | 10368 | 0.5508 | 0.4908 | 0.9686 | 0.1204 | 0.0314 | 0.0355 | 45.0 | 219.0 | 102.04 | 0.5351 | 0.4863 |  |  |  |  | 0.0569 | 0.0163 |
| A1 | 1199 | train | 1339668 | 1306007 | 2561 | 0.001961 | 61 | 1442 | 83110 | 83110 | 1354 | 1.0 | 1.0 | 0.1995 | 0.9823 | 0.8005 | 0.0348 | 59.0 | 311.0 | 109.39 | 0.5623 | 0.5113 | 0.9918 | 0.8955 | 0.0062 | 0.1238 |  |  |
| B1 | 1199 | train | 1339668 | 1278189 | 6400 | 0.005007 | 130 | 1479 | 14009 | 14009 | 3167 | 0.9158 | 0.9013 | 0.6736 | 0.5082 | 0.3264 | 0.0445 | 58.0 | 314.0 | 109.39 |  |  | 0.9152 | 0.9006 |  |  | 0.103 | 0.0336 |
| B2 | 1199 | train | 1339668 | 1039927 | 18967 | 0.018239 | 468 | 5827 | 47554 | 47554 | 9063 | 0.5478 | 0.4984 | 0.9672 | 0.1272 | 0.0328 | 0.0325 | 44.0 | 215.0 | 108.35 | 0.5329 | 0.494 |  |  |  |  | 0.0585 | 0.0161 |
| A1 | 1206 | train | 1368689 | 1333408 | 3628 | 0.002721 | 25 | 2153 | 113366 | 113366 | 1185 | 0.9997 | 0.9999 | 0.1748 | 0.9823 | 0.8252 | 0.0334 | 57.0 | 304.0 | 116.15 | 0.613 | 0.5398 | 0.9893 | 0.8887 | 0.0063 | 0.1009 |  |  |
| B1 | 1206 | train | 1368689 | 1303085 | 7288 | 0.005593 | 179 | 2019 | 18370 | 18370 | 3117 | 0.9153 | 0.8946 | 0.7751 | 0.4781 | 0.2249 | 0.0423 | 56.0 | 306.0 | 116.16 |  |  | 0.9142 | 0.894 |  |  | 0.1358 | 0.0336 |
| B2 | 1206 | train | 1368689 | 1056062 | 21412 | 0.020275 | 366 | 6408 | 54686 | 54686 | 9514 | 0.6067 | 0.5239 | 0.963 | 0.1354 | 0.037 | 0.0301 | 42.0 | 209.0 | 114.94 | 0.5941 | 0.5201 |  |  |  |  | 0.061 | 0.0159 |
| A1 | 1221 | val | 1414872 | 1375256 | 3391 | 0.002466 | 49 | 2090 | 126296 | 126296 |  | 1.0 | 0.9999 | 0.2221 | 0.9812 | 0.7779 | 0.0348 | 54.0 | 300.0 | 130.32 | 0.6594 | 0.555 | 0.9909 | 0.8833 | 0.0066 | 0.1233 |  |  |
| B1 | 1221 | val | 1414872 | 1340095 | 6274 | 0.004682 | 186 | 1607 | 16458 | 16458 |  | 0.9079 | 0.8895 | 0.8248 | 0.4626 | 0.1752 | 0.0373 | 53.0 | 303.0 | 130.32 |  |  | 0.9071 | 0.8888 |  |  | 0.1331 | 0.0349 |
| B2 | 1221 | val | 1414872 | 1073550 | 17567 | 0.016363 | 484 | 5075 | 43603 | 43603 |  | 0.6194 | 0.5364 | 0.9592 | 0.1434 | 0.0408 | 0.0285 | 40.0 | 203.0 | 128.59 | 0.6094 | 0.5332 |  |  |  |  | 0.0624 | 0.0159 |
| A1 | 1228 | val | 1429894 | 1388162 | 2861 | 0.002061 | 33 | 1739 | 99621 | 99621 | 1443 | 1.0 | 1.0 | 0.2356 | 0.9804 | 0.7644 | 0.0384 | 53.0 | 300.0 | 137.12 | 0.6844 | 0.5622 | 0.9899 | 0.8802 | 0.0067 | 0.1349 |  |  |
| B1 | 1228 | val | 1429894 | 1351862 | 6291 | 0.004654 | 191 | 1483 | 15841 | 15841 | 3351 | 0.8935 | 0.8864 | 0.8519 | 0.4552 | 0.1481 | 0.038 | 52.0 | 304.0 | 137.13 |  |  | 0.8919 | 0.8857 |  |  | 0.121 | 0.0361 |
| B2 | 1228 | val | 1429894 | 1077197 | 15180 | 0.014092 | 433 | 4563 | 37225 | 37224 | 7810 | 0.6315 | 0.5432 | 0.9584 | 0.1478 | 0.0416 | 0.0274 | 38.0 | 201.0 | 135.24 | 0.6217 | 0.54 |  |  |  |  | 0.0656 | 0.0163 |
| A1 | 1235 | val | 1444897 | 1401601 | 3069 | 0.00219 | 45 | 1804 | 97839 | 97839 | 1398 | 1.0 | 1.0 | 0.2353 | 0.9801 | 0.7647 | 0.0303 | 52.0 | 301.0 | 143.66 | 0.6947 | 0.5693 | 0.9879 | 0.8764 | 0.0066 | 0.1329 |  |  |
| B1 | 1235 | val | 1444897 | 1363087 | 6243 | 0.00458 | 144 | 1582 | 16103 | 16103 | 2837 | 0.8973 | 0.8827 | 0.836 | 0.4484 | 0.164 | 0.0351 | 51.0 | 304.0 | 143.65 |  |  | 0.8957 | 0.8819 |  |  | 0.1232 | 0.0365 |
| B2 | 1235 | val | 1444897 | 1082349 | 16611 | 0.015347 | 311 | 5095 | 40941 | 40940 | 7086 | 0.6313 | 0.5497 | 0.9613 | 0.1527 | 0.0387 | 0.03 | 37.0 | 200.0 | 141.65 | 0.6216 | 0.5466 |  |  |  |  | 0.0645 | 0.0163 |

## Unique positive users and repeated positives

| target | split | positive_rows | unique_positive_users | repeat_rate |
|---|---|---|---|---|
| A1 | train | 28867 | 16657 | 0.423 |
| A1 | val | 9321 | 6480 | 0.3048 |
| A1 | train+val | 38188 | 23137 | 0.3941 |
| B1 | train | 51218 | 29565 | 0.4228 |
| B1 | val | 18808 | 12620 | 0.329 |
| B1 | train+val | 70026 | 42185 | 0.3976 |
| B2 | train | 191035 | 109126 | 0.4288 |
| B2 | val | 49358 | 34462 | 0.3018 |
| B2 | train+val | 240393 | 143588 | 0.4027 |

## Retail `order` semantics

| subdomain | rows | users |
|---|---|---|
| other | 5530131 | 52201 |

```json
{
 "rows": 5530131,
 "users": 52201,
 "groups_user_ts": 5530131,
 "dup_user_ts_item": 0,
 "per_user_day_p50": 11.0,
 "per_user_day_p90": 37.0,
 "per_user_day_max": 275,
 "sample_orders": 529265,
 "prior_share": {
  "added_to_cart": 0.3013,
  "click": 0.0837,
  "view": 0.1764,
  "any_prior": 0.363
 }
}
```

## A2 coverage (first order per category / subcategory / brand, train + val)

```json
{
 "orders_with_category": 0.9856,
 "category": {
  "n_values_with_pos": 20,
  "n_ge_200_users": 17,
  "n_ge_100_users": 20,
  "top5": [
   [
    "Foodstuffs and Beverages",
    38155,
    23112
   ],
   [
    "Home Improvement and Countryside Retreat Essentials",
    29162,
    17736
   ],
   [
    "Cosmetics, Personal Care, and Health Maintenance Products",
    24184,
    14557
   ],
   [
    "Cleaning Supplies and Everyday Household Items",
    18107,
    10838
   ],
   [
    "Children's Products and Childcare Items",
    14217,
    8485
   ]
  ]
 },
 "subcategory": {
  "n_values_with_pos": 152,
  "n_ge_200_users": 62,
  "n_ge_100_users": 72,
  "top5": [
   [
    "Dairy Products and Eggs",
    33765,
    20376
   ],
   [
    "Fresh Vegetables, Fruits, and Greens",
    33391,
    20159
   ],
   [
    "Sweet Desserts and Confectionery",
    30075,
    18044
   ],
   [
    "Bakery Products",
    27192,
    16295
   ],
   [
    "Meat, Poultry, and Semi-Finished Products",
    26736,
    16002
   ]
  ]
 },
 "brand_id": {
  "n_values_with_pos": 7,
  "n_ge_200_users": 7,
  "n_ge_100_users": 7,
  "top5": [
   [
    37799,
    36809,
    22580
   ],
   [
    60434,
    32129,
    19197
   ],
   [
    146468,
    31462,
    18846
   ],
   [
    240838,
    31750,
    18829
   ],
   [
    65693,
    23871,
    14263
   ]
  ]
 }
}
```

## Catalog join

| domain | items_rows | items_unique | brand_null | category_null | n_categories | n_subcategories | event_items | event_items_unmatched | event_rows_unmatched_share |
|---|---|---|---|---|---|---|---|---|---|
| retail | 250856 | 250856 | 0 | 9615 | 21 | 175 | 236833 | 5770 | 4.9e-05 |
| marketplace | 2325409 | 2325409 | 0 | 966395 | 23 | 193 | 1829675 | 0 | 0.0 |
| offers | 22368 | 22368 | 542 |  |  |  | 18668 | 0 | 0.0 |

## action x domain x subdomain (days < 1264)

| domain | subdomain | action | rows | users |
|---|---|---|---|---|
| marketplace | u2i | view | 63698169 | 1279771 |
| marketplace | other | view | 12520803 | 930255 |
| marketplace | catalog | view | 11647681 | 232805 |
| marketplace | search | view | 6799742 | 100405 |
| marketplace | i2i | view | 4155349 | 190047 |
| marketplace | u2i | click | 1721321 | 396540 |
| marketplace | catalog | click | 495104 | 110046 |
| marketplace | search | click | 420753 | 74814 |
| marketplace | i2i | click | 299515 | 81535 |
| marketplace | search | clickout | 124244 | 33790 |
| marketplace | other | click | 104093 | 52348 |
| marketplace | catalog | clickout | 81143 | 29543 |
| marketplace | other | clickout | 67721 | 37850 |
| marketplace | u2i | clickout | 63602 | 25683 |
| marketplace | i2i | clickout | 36076 | 15342 |
| marketplace |  | like | 32657 | 10219 |
| offers | - | view | 484162101 | 2072926 |
| offers | - | click | 12785571 | 1109156 |
| offers | - | clickout | 2714688 | 451270 |
| offers | - | like | 237893 | 68128 |
| retail | catalog | view | 161251642 | 45350 |
| retail | search | view | 12793684 | 30891 |
| retail | other | order | 5530131 | 52201 |
| retail | main | view | 2314780 | 31655 |
| retail | i2i | view | 1205452 | 28379 |
| retail | search | added_to_cart | 1086498 | 46295 |
| retail | catalog | added_to_cart | 908052 | 43970 |
| retail | search | click | 747309 | 44686 |
| retail | catalog | click | 623665 | 45385 |
| retail | i2i | added_to_cart | 450498 | 46651 |
| retail | main | added_to_cart | 351608 | 35303 |
| retail | i2i | click | 207652 | 30602 |
| retail | main | click | 98548 | 28655 |
| reviews | - | review | 334147 | 96506 |

## Retail drift: mean rows/day per action, 14-day blocks (days < 1264)

| from_day | order | view | click | added_to_cart |
|---|---|---|---|---|
| 1082 | 11996.0 | 454473.0 | 5369.0 | 8404.0 |
| 1096 | 7912.0 | 494190.0 | 3728.0 | 5801.0 |
| 1110 | 13921.0 | 641716.0 | 4468.0 | 7461.0 |
| 1124 | 25836.0 | 749351.0 | 6491.0 | 10327.0 |
| 1138 | 27937.0 | 566782.0 | 6693.0 | 11221.0 |
| 1152 | 31211.0 | 394620.0 | 7871.0 | 13124.0 |
| 1166 | 32480.0 | 346514.0 | 7913.0 | 13489.0 |
| 1180 | 34973.0 | 440636.0 | 9272.0 | 15706.0 |
| 1194 | 36088.0 | 956227.0 | 10151.0 | 17228.0 |
| 1208 | 39808.0 | 2266013.0 | 13939.0 | 22865.0 |
| 1222 | 45639.0 | 1922318.0 | 15541.0 | 24997.0 |
| 1236 | 44140.0 | 1522125.0 | 14467.0 | 24994.0 |
| 1250 | 43067.0 | 1928290.0 | 13896.0 | 24144.0 |

## Directed overlap P(column | row), days < 1264

| from \ to | users | retail | marketplace | offers | reviews |
|---|---|---|---|---|---|
| retail | 117670 | 1.0 | 0.8885 | 0.9898 | 0.1024 |
| marketplace | 1454851 | 0.0719 | 1.0 | 0.8339 | 0.0481 |
| offers | 2074382 | 0.0561 | 0.5848 | 1.0 | 0.0423 |
| reviews | 96506 | 0.1249 | 0.7251 | 0.9101 | 1.0 |

## Integrity, all 227 days

| domain | files | rows | GB | users/day | schemas | day_ok | d_min | d_max |
|---|---|---|---|---|---|---|---|---|
| marketplace | 227 | 130447117 | 1.11 | 67785.0 | 1 | True | 1082 | 1308 |
| offers | 227 | 633207032 | 4.47 | 177566.0 | 1 | True | 1082 | 1308 |
| retail | 227 | 267043972 | 1.84 | 3927.0 | 1 | True | 1082 | 1308 |
| reviews | 227 | 363970 | 0.08 | 629.0 | 1 | True | 1082 | 1308 |

## Volume per 30-day block (all days, integrity only)

| domain | from_day | rows/day | users/day |
|---|---|---|---|
| marketplace | 1082 | 469445.0 | 57412.0 |
| marketplace | 1112 | 477601.0 | 57956.0 |
| marketplace | 1142 | 546075.0 | 66608.0 |
| marketplace | 1172 | 539434.0 | 68641.0 |
| marketplace | 1202 | 668102.0 | 80933.0 |
| marketplace | 1232 | 662338.0 | 77024.0 |
| marketplace | 1262 | 699400.0 | 73962.0 |
| marketplace | 1292 | 504428.0 | 53589.0 |
| offers | 1082 | 2666564.0 | 173640.0 |
| offers | 1112 | 2513676.0 | 175586.0 |
| offers | 1142 | 2758003.0 | 179850.0 |
| offers | 1172 | 2838080.0 | 180061.0 |
| offers | 1202 | 2775198.0 | 176534.0 |
| offers | 1232 | 2937309.0 | 178321.0 |
| offers | 1262 | 3037723.0 | 183067.0 |
| offers | 1292 | 2788848.0 | 170337.0 |
| retail | 1082 | 497610.0 | 2277.0 |
| retail | 1112 | 753354.0 | 2892.0 |
| retail | 1142 | 473313.0 | 3339.0 |
| retail | 1172 | 609795.0 | 3666.0 |
| retail | 1202 | 2009555.0 | 4856.0 |
| retail | 1232 | 1800200.0 | 5083.0 |
| retail | 1262 | 1731411.0 | 4930.0 |
| retail | 1292 | 1810990.0 | 4720.0 |
| reviews | 1082 | 2339.0 | 928.0 |
| reviews | 1112 | 2406.0 | 1015.0 |
| reviews | 1142 | 1762.0 | 710.0 |
| reviews | 1172 | 2004.0 | 753.0 |
| reviews | 1202 | 1707.0 | 607.0 |
| reviews | 1232 | 877.0 | 325.0 |
| reviews | 1262 | 689.0 | 282.0 |
| reviews | 1292 | 616.0 | 253.0 |

## Provenance of static metadata and dataset limits (dataset card, sha `79bcf78c...`)

- `users.pq` carries `region` and `socdem_cluster` with no timestamp; the card calls them 'anonymized user attributes' and gives no snapshot date.
- Item catalogs list 'category information (if available)'; the card does not say whether the taxonomy is a static snapshot. Category/subcategory/brand_id of `items.pq` therefore have **uncertain availability**: per the plan they are kept out of the main F_src_semantic and tested as sensitivity (F_static).
- Data collection: event chains were sampled from real logs, ids pseudonymized, then 'controlled perturbation' was applied: timestamp jitter, perturbation of numerical attributes, generalization of rare values, and a small amount of event deletion paired with synthetic event injection.
- The card asks for a minimum 12-hour gap between the last event used and the prediction timestamp (temporal noise); the plan's g = 12 h follows it. A 48 h embargo stays as a diagnostic.
- Card-reported fidelity cost: Recall@200 drops 20-35% versus the original logs, with model ranking preserved. Conclusions are claims about T-ECD, not about the source ecosystem.

## G1a-P: Small vs Full identity and 7-day payments probe

```json
{
 "step1_identity": {
  "small_users": 3500000,
  "full_users": 43997878,
  "shared_users": 3500000,
  "shared_share_of_small": 1.0,
  "attr_agreement": {
   "region": 1.0,
   "socdem_cluster": 1.0
  },
  "retail_1082": {
   "small_rows": 387302,
   "full_rows": 5813337,
   "small_users": 2208,
   "small_users_in_full_events": 2208,
   "full_rows_of_small_users": 387302,
   "small_rows_matched_in_full": 387302,
   "match_share": 1.0,
   "distinct_key_match_share": 1.0,
   "small_rows_without_identical_full_row": 0
  }
 },
 "step1_pass": true,
 "step2_probe": {
  "days": [
   1082,
   1088
  ],
  "per_day": [
   {
    "day": 1082,
    "full_rows": 68857371,
    "full_users": 14457437,
    "small_user_rows": 5476162,
    "small_users": 1149998,
    "neg_price_share": 0.8544
   },
   {
    "day": 1083,
    "full_rows": 69961665,
    "full_users": 14573452,
    "small_user_rows": 5564970,
    "small_users": 1159056,
    "neg_price_share": 0.8522
   },
   {
    "day": 1084,
    "full_rows": 77406875,
    "full_users": 15015407,
    "small_user_rows": 6158570,
    "small_users": 1194066,
    "neg_price_share": 0.8287
   },
   {
    "day": 1085,
    "full_rows": 69371218,
    "full_users": 14164379,
    "small_user_rows": 5514903,
    "small_users": 1127609,
    "neg_price_share": 0.8584
   },
   {
    "day": 1086,
    "full_rows": 62697564,
    "full_users": 13637849,
    "small_user_rows": 4984134,
    "small_users": 1084431,
    "neg_price_share": 0.8631
   },
   {
    "day": 1087,
    "full_rows": 70689076,
    "full_users": 14572109,
    "small_user_rows": 5620064,
    "small_users": 1158917,
    "neg_price_share": 0.8485
   },
   {
    "day": 1088,
    "full_rows": 71647353,
    "full_users": 14627695,
    "small_user_rows": 5699100,
    "small_users": 1162938,
    "neg_price_share": 0.8469
   }
  ],
  "small_users_with_payment_in_probe": 1810228,
  "share_of_small_users": 0.5172,
  "new_payment_users_by_first_day": [
   [
    1082,
    1149998
   ],
   [
    1083,
    243896
   ],
   [
    1084,
    150188
   ],
   [
    1085,
    88629
   ],
   [
    1086,
    64244
   ],
   [
    1087,
    61838
   ],
   [
    1088,
    51435
   ]
  ],
  "small_active_users_in_probe": 754563,
  "payment_users_active_in_small_domains": 684119,
  "share_of_payment_users_with_small_history": 0.3779,
  "share_of_small_active_with_payment": 0.9066,
  "payment_users_with_domain": {
   "retail": 7935,
   "marketplace": 196063,
   "offers": 600801
  }
 }
}
```

## Resources per stage (`/usr/bin/time -v`, whole process)

| stage | wall | peak_rss_GB |
|---|---|---|
| halfday | 0:17.10 | 1.03 |
| halfday_s1 | 0:05.74 | 0.37 |
| integrity | 0:14.59 | 0.45 |
| m1a | 0:28.48 | 4.35 |
| m1a_s1 | 0:09.34 | 3.96 |
| payments | 0:05.79 | 2.8 |
