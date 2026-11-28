# T-ECD Small: profile of the local probe

## P1. Schemas and timestamp

`users.pq`: `{'user_id': UInt64, 'socdem_cluster': UInt8, 'region': UInt8}`

`brands.pq`: `{'brand_id': UInt64, 'embedding': Array(Float32, shape=(300,))}`

`retail/items.pq`: `{'item_id': String, 'brand_id': UInt64, 'category': String, 'subcategory': String, 'price': Float64, 'embedding': Array(Float32, shape=(300,))}`

`marketplace/items.pq`: `{'item_id': String, 'brand_id': UInt64, 'category': String, 'subcategory': String, 'price': Float64, 'embedding': Array(Float32, shape=(300,))}`

`offers/items.pq`: `{'item_id': String, 'brand_id': UInt64, 'embedding': Array(Float32, shape=(312,))}`

| domain | columns | first_file | ts_min | ts_max | day_matches_file |
|---|---|---|---|---|---|
| retail | timestamp:Duration(time_unit='us'), user_id:UInt64, item_id:String, subdomain:String, action_type:String, os:String | 01082.pq | 1082 days, 0:00:00.188968 | 1082 days, 23:59:59.900747 | True |
| marketplace | timestamp:Duration(time_unit='us'), user_id:UInt64, item_id:String, subdomain:String, action_type:String, os:String | 01082.pq | 1082 days, 0:00:00.089901 | 1082 days, 23:59:59.916492 | True |
| offers | timestamp:Duration(time_unit='us'), user_id:UInt64, item_id:String, action_type:String | 01082.pq | 1082 days, 0:00:00.126754 | 1082 days, 23:59:59.995603 | True |
| reviews | timestamp:Duration(time_unit='us'), user_id:UInt64, brand_id:UInt64, rating:UInt8, text:String | 01082.pq | 1082 days, 0:01:05.711723 | 1082 days, 23:59:51.753663 | True |

Timestamp: column `timestamp`, dtype `Duration[us]` (days since an undisclosed origin). Whole days equal the file-name day, resolution is microseconds, so intra-day order and a 12h embargo are well defined (Q1). No wall-clock date exists: only relative time is used.

## P2. action_type x domain x subdomain (rows, users)

| domain | subdomain | action_type | rows | users |
|---|---|---|---|---|
| marketplace | u2i | view | 4323552 | 262331 |
| marketplace | other | view | 934654 | 171537 |
| marketplace | catalog | view | 846845 | 27760 |
| marketplace | search | view | 479549 | 12260 |
| marketplace | u2i | click | 97623 | 36850 |
| marketplace | i2i | view | 51027 | 2708 |
| marketplace | catalog | click | 39359 | 10400 |
| marketplace | search | click | 33315 | 7552 |
| marketplace | i2i | click | 20408 | 8089 |
| marketplace | search | clickout | 10543 | 3381 |
| marketplace | catalog | clickout | 7677 | 2960 |
| marketplace | other | click | 6945 | 3776 |
| marketplace | other | clickout | 5387 | 3418 |
| marketplace | u2i | clickout | 4447 | 1902 |
| marketplace | i2i | clickout | 3710 | 1817 |
| marketplace | None | like | 2913 | 1187 |
| offers | - | view | 38190533 | 886683 |
| offers | - | click | 1060199 | 241786 |
| offers | - | clickout | 176249 | 57593 |
| offers | - | like | 21756 | 8223 |
| retail | catalog | view | 5845458 | 2583 |
| retail | search | view | 430033 | 1879 |
| retail | other | order | 167951 | 8155 |
| retail | main | view | 65363 | 1461 |
| retail | search | added_to_cart | 49116 | 4075 |
| retail | catalog | added_to_cart | 37422 | 3416 |
| retail | search | click | 35227 | 4007 |
| retail | catalog | click | 27383 | 3518 |
| retail | i2i | view | 21764 | 1153 |
| retail | i2i | added_to_cart | 18899 | 3769 |
| retail | main | added_to_cart | 12218 | 2467 |
| retail | i2i | click | 8757 | 2131 |
| retail | main | click | 3805 | 1758 |

reviews (no action_type): {'rows': 27654, 'users': 10196, 'brands': 4659}

## Per-day volume (probe days)

| domain | days | rows/day | users/day | MB/day |
|---|---|---|---|---|
| marketplace | 14 | 490568.0 | 58549.0 | 4.1 |
| offers | 14 | 2817767.0 | 175264.0 | 19.7 |
| retail | 14 | 480243.0 | 2485.0 | 3.2 |
| reviews | 14 | 1975.0 | 809.0 | 0.4 |

<details><summary>per day</summary>

| domain | day | rows | users | MB |
|---|---|---|---|---|
| marketplace | 1082 | 500002 | 58321 | 4.1 |
| marketplace | 1083 | 511972 | 59857 | 4.2 |
| marketplace | 1084 | 534733 | 63260 | 4.5 |
| marketplace | 1085 | 494873 | 58721 | 4.1 |
| marketplace | 1086 | 519995 | 58989 | 4.4 |
| marketplace | 1087 | 494059 | 59691 | 4.2 |
| marketplace | 1088 | 459628 | 56500 | 3.9 |
| marketplace | 1089 | 516794 | 60715 | 4.3 |
| marketplace | 1090 | 520180 | 61562 | 4.4 |
| marketplace | 1091 | 529684 | 62979 | 4.4 |
| marketplace | 1092 | 503549 | 60641 | 4.2 |
| marketplace | 1093 | 490054 | 57489 | 4.1 |
| marketplace | 1094 | 472500 | 55983 | 4.0 |
| marketplace | 1095 | 319931 | 44982 | 2.7 |
| offers | 1082 | 2572392 | 163364 | 17.9 |
| offers | 1083 | 2597281 | 166164 | 18.1 |
| offers | 1084 | 2724994 | 188705 | 19.2 |
| offers | 1085 | 4424197 | 222172 | 31.2 |
| offers | 1086 | 2495662 | 155735 | 17.2 |
| offers | 1087 | 2536797 | 164358 | 17.8 |
| offers | 1088 | 2740943 | 156940 | 18.8 |
| offers | 1089 | 3060455 | 172924 | 21.1 |
| offers | 1090 | 3405678 | 200742 | 23.8 |
| offers | 1091 | 3917042 | 237021 | 27.9 |
| offers | 1092 | 2648152 | 184880 | 18.8 |
| offers | 1093 | 2607496 | 164907 | 18.2 |
| offers | 1094 | 2238963 | 150980 | 15.6 |
| offers | 1095 | 1478685 | 124808 | 10.2 |
| retail | 1082 | 387302 | 2208 | 2.6 |
| retail | 1083 | 467207 | 2354 | 3.1 |
| retail | 1084 | 243102 | 2305 | 1.7 |
| retail | 1085 | 626253 | 2411 | 4.2 |
| retail | 1086 | 409978 | 2302 | 2.8 |
| retail | 1087 | 508790 | 2253 | 3.4 |
| retail | 1088 | 605566 | 2273 | 4.1 |
| retail | 1089 | 491737 | 2246 | 3.3 |
| retail | 1090 | 436139 | 2534 | 3.0 |
| retail | 1091 | 471708 | 2745 | 3.2 |
| retail | 1092 | 634589 | 2975 | 4.2 |
| retail | 1093 | 462304 | 3134 | 3.2 |
| retail | 1094 | 595636 | 3012 | 4.1 |
| retail | 1095 | 383085 | 2038 | 2.6 |
| reviews | 1082 | 2439 | 1016 | 0.5 |
| reviews | 1083 | 2131 | 926 | 0.4 |
| reviews | 1084 | 2028 | 838 | 0.4 |
| reviews | 1085 | 2908 | 928 | 0.5 |
| reviews | 1086 | 2039 | 828 | 0.4 |
| reviews | 1087 | 1827 | 829 | 0.4 |
| reviews | 1088 | 1639 | 694 | 0.3 |
| reviews | 1089 | 1792 | 762 | 0.4 |
| reviews | 1090 | 1962 | 796 | 0.4 |
| reviews | 1091 | 1743 | 767 | 0.4 |
| reviews | 1092 | 1652 | 734 | 0.3 |
| reviews | 1093 | 1938 | 776 | 0.4 |
| reviews | 1094 | 1976 | 805 | 0.4 |
| reviews | 1095 | 1580 | 628 | 0.3 |

</details>

## Preliminary user overlap (probe window, any action)

users.pq rows: 3500000

| domain | users | in_retail | in_marketplace | in_offers | in_reviews |
|---|---|---|---|---|---|
| retail | 13589 | 13589 | 7787 | 12129 | 219 |
| marketplace | 343266 | 7787 | 343266 | 210166 | 3658 |
| offers | 887475 | 12129 | 210166 | 887475 | 7576 |
| reviews | 10196 | 219 | 3658 | 7576 | 10196 |
