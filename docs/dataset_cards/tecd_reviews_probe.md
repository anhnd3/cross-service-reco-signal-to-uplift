# T-ECD Small reviews domain and local history/receipts schema probe (2026-12-10)

Scope: facts only. No label, outcome, cohort, model, score, sample table or feature table was read; no val, gap or test origin. The only origin-anchored numbers are window coverage counts at the two **train** origins 1150 and 1220 (users and rows in a time window, no label). Script `scripts/tecd_reviews_probe.py` (untracked), raw numbers `docs/dataset_cards/tecd_reviews_probe.json`. Run with `POLARS_MAX_THREADS=6 OMP_NUM_THREADS=6 nice -n 19 python scripts/run_guarded.py --limit-gb 8 -- .venv/bin/python scripts/tecd_reviews_probe.py` (peak summed RSS 2.3 GB, about 10 s). Nothing under `artifacts/` or `data/` was written. Only local files were read (no download).

## 1. Reviews: files, columns, dtypes

| | `data/interim/history_small/reviews/` | `data/raw/tecd/dataset/small/reviews/` |
| --- | --- | --- |
| Days | 0 to 1081, 1,082 files `<day:05d>.parquet`, no missing day | 1082 to 1308, 227 files `<day:05d>.pq`, no missing day |
| Rows | 3,296,721 (manifest: all 1,082 days `ok`, Small = 7.945% of the 41,493,556 Full rows, revision `79bcf78c...`) | 363,970 |
| Size | 0.79 GB | 0.081 GB |
| Schema | identical in all 1,309 files | identical to history |

Columns (history and Small identical): `timestamp` duration[us], `user_id` uint64, `brand_id` uint64, `rating` uint8, `text` large_string, `embedding` fixed_size_list<float>[312]. There is **no `item_id`, no `action_type`, no `subdomain`, no `os`**; one row is one review. `timestamp` is the same relative duration as in the other domains; the whole-day part equals the file day in every row (0 rows outside their own day). `ts` range: day 0 to day 1308 (the last day 1308 is partial: 73 rows, outside the range any X6 feature can use, last window end is c of origin 1292 = day 1291.5).

All reviews together (days 0 to 1308): **3,660,691 rows, 478,174 distinct users (13.7% of the 3,500,000 Small users; every reviewing user is in `users.pq`), 51,119 distinct brands**. Nulls: `user_id`, `brand_id`, `rating`, `timestamp` 0. Exact duplicate rows (user, ts, brand, rating): 0.

## 2. What an event refers to

A review is **a user rating a brand**, not an item. `brand_id` is never null. Match of the 51,119 review brands to the catalogues (brand sets as in `configs/x5/brand_domains.json`, defined as the brands that carry at least one item of the Small `items.pq` of the domain; the sets are not exclusive):

| Brand set | Review brands in it | Share of review rows at those brands |
| --- | --- | --- |
| retail items (8 brands in the set) | 8 of 8 | **15.8%** |
| marketplace items (231) | 134 | 7.1% |
| offers items (5,683) | 1,096 | **65.2%** |
| any of the three | 1,167 (2.3% of review brands) | 65.8% |
| Full `brands.pq` (251,439 rows, 251,392 ids) | 51,119 (100%) | 100% |
| Full `brands.pq` with an embedding | 16,991 | 55.9% |
| Small `brands.pq` (29,485 rows) | 24,777 | 98.1% |
| Small `brands.pq` with an embedding | 6,565 | 55.5% |

So reviews live in the **same brand id space as payments, receipts and the item catalogues** (the catalogue brands are the only link to the interaction domains; there is no item link). Concentration: the top brand has 6.0% of the rows, the top 10 27.5%, the top 100 61.0%, the top 1,000 86.2%; 2,248 brands have at least 100 reviews. The 6 brand ids duplicated in the Full `brands.pq` (37799, 60434, 65693, 146468, 185133, 240838; 53 rows, embeddings differ between the copies and some are null) are 6 of the 8 retail-catalogue brands.

## 3. Rating, text, embedding

- `rating` is an integer 1 to 5: 5 stars 80.4% (2,943,697), 4 stars 11.4%, 3 stars 4.6%, 2 stars 1.3%, 1 star 2.3%; mean 4.66.
- `text` is non-null in only **19.0%** of the rows (history 631,585 of 3,296,721; Small 63,969 of 363,970); length of the non-null texts (characters): p5 38, p25 65, median 97, p75 138, p95 240.
- `embedding` (312-d) is null exactly where the text is (history 2,658,694 null rows against 2,665,136 null texts; Small 299,020 against 300,001); so about 19% of the rows carry a text embedding. No category, sector or other field exists. Not used by block V.

## 4. Volume and users

- Rows per day (days 0 to 1308): min 5, p5 273, median 2,553, p95 5,778, max 10,763; users per day: min 4, median 952, max 3,804. Early history is sparse (days 0 to 119: about 400 rows per day; day 0: 83 rows). Mean rows per day by 270-day block: 1,483 (days 0 to 269), 3,059, 3,636, 4,014 (days 810 to 1079); mean over the Small days 1082 to 1308: **1,603**. Days 730 to 1081: median 4,004; days 1082 to 1308: median 1,629 (min 73 on the partial day 1308, next 453, p5 538). No break at the 1081/1082 boundary (day 1081: 2,250 rows, day 1082: 2,439), so the lower level after 1082 is a gradual decline, not an artefact of the two sources.
- Reviews per reviewing user (all days): median 4, p75 8, p95 26, p99 57, max 1,128; 25.0% of reviewing users have exactly 1 review; median 4 distinct brands, median 2 active days (p95: 19 brands, 7 days); 30.5% of reviewing users reviewed some brand more than once.
- **Coverage at the train origins** (users with at least one review; c = origin - 12 h): origin 1150: window [c-60d, c) 141,675 rows, 48,206 users (**1.38% of Small users**); [c-180d, c-60d) 435,905 rows, 123,921 users (3.54%); [c-365d, c-180d) 780,298 rows, 163,826 users (4.68%); any in [c-365d, c) 270,831 users (7.74%). Origin 1220: 34,734 users in W (0.99%), 93,860 in [c-180d, c-60d) (2.68%), 182,515 in [c-365d, c-180d) (5.22%), 258,571 any in 365 d (7.39%). The block V of the 60-day window is therefore zero for about 98.6% of the users; the long windows are 2 to 4 times denser in users.

## 5. History files of the other three domains: same schema as the Small daily files?

**Yes, identical column names and dtypes, one schema in every file** (checked on all files of history and of the Small daily files):

| Domain | History files | Columns (history = Small daily) | Rows in history | Mean rows per day | Cells (subdomain, action_type) |
| --- | --- | --- | --- | --- | --- |
| retail | days 730 to 1081 (352, no gap) | `timestamp` duration[us], `user_id` u64, `item_id` str, `subdomain` str, `action_type` str, `os` str | 40,002,342 | see ramp below | 13, all in the core vocabulary (catalog/i2i/main/search x view/click/added_to_cart, other x order) |
| marketplace | days 516 to 1081 (566, no gap) | same 6 columns | 45,972,263 | see ramp below | 16 (the 15 subdomain x action cells plus `like` with null subdomain), all in the core vocabulary |
| offers | days 1022 to 1081 (60, no gap) | `timestamp`, `user_id`, `item_id`, `action_type` | 180,752,971 | 2.8 M median per day | 4 (view, click, clickout, like), no subdomain |

No cell outside the vocabulary; all manifest days `ok`; no file has a timestamp outside its own day; Small share of Full rows 7.98% (retail), 7.97% (marketplace), 7.97% (offers), same as reviews.

**Volume ramp in the history (mean rows per day per 60-day bucket).** Retail: 5.0 k (days 720 to 779), 6.7 k, 7.6 k, 50.5 k (900 to 959), **381.7 k (960 to 1019)**, 202.0 k (1020 to 1079). Marketplace: 0.9 k (480 to 539) rising to 3.6 k (720 to 779), 24.4 k, 47.5 k, 90.0 k, 179.7 k, 399.2 k (1020 to 1079). Offers: 2.98 M (1020 to 1079). (Means are over history days only; days 1080 and 1081 are in the last bucket and are not shown.) The Small daily files of days 1082 and later are the continuation (e.g. retail 1,007 rows on day 730, 412,588 on day 1081, 387,302 on day 1082). So the long windows of retail and marketplace sit in a period of strong growth of the event volume (retail is not monotonic: it peaks in 960 to 1019): rows and users per window are not stationary between train and test origins.

**Window coverage of the long-lookback block at the train origins** (history for days < 1082, Small daily files for days >= 1082):

| Origin 1150 (c = 1149.5) | Window | First day | Covered by history? | Rows | Users (share of Small users) |
| --- | --- | --- | --- | --- | --- |
| retail | [c-180d, c-60d) | 969 | yes (history from 730) | 34,526,766 | 53,489 (1.5%) |
| retail | [c-365d, c-180d) | 784 | yes | 8,668,642 | 32,266 (0.9%) |
| marketplace | [c-180d, c-60d) | 969 | yes (from 516) | 38,306,679 | 800,257 (22.9%) |
| marketplace | [c-365d, c-180d) | 784 | yes | 10,843,151 | 291,483 (8.3%) |
| offers | [c-120d, c-60d) | 1029 | yes (from 1022) | 185,421,261 | 1,480,360 (42.3%) |
| reviews | [c-180d, c-60d) / [c-365d, c-180d) | 969 / 784 | yes (from 0) | 435,905 / 780,298 | 123,921 (3.5%) / 163,826 (4.7%) |

At origin 1220 the same windows are also fully covered (retail 66,926 and 49,188 users, marketplace 1,027,008 and 587,415, offers 1,511,774, reviews 93,860 and 182,515). The first day needed by the registered windows is 784.5 (retail and marketplace 365-day window, origin 1150) against the first history day 730 / 516, and 1029.5 for offers against 1022: **no coverage problem at the first train origin**. The offers window [c-365d, c-180d) does not exist in the data (offers history starts at 1022), as in the design.

Offers day 1081 has 5.0 M rows against 2.97 M on 1080 (and the raw Small day 1085 has 4.4 M), isolated spikes of the offers volume, not an ingestion gap.

## 6. receipts_small

`data/interim/receipts_small/`: 227 files `<day>.parquet`, days 1082 to 1308, no gap, manifest 227 lines all `ok`, 1,098,104,692 Small rows (7.77% of the 14,135,271,746 Full rows), 27.9 GB. One schema in all files: `timestamp` duration[us], `user_id` u64, `brand_id` u64 (nullable), `approximate_item_id` str (`fmcg_<n>` retail or `nfmcg_<n>` marketplace), `count` f64, `price` f64 (nullable), `transaction_hash` str (kept), `uhash` u8. Rows per day: min 49,599, p5 339,099, median 5,082,297, max 6,295,816. **All 203 days 1089 to 1291 are present.** 13 of them are thin (below 25% of the median): **1140, 1145, 1154, 1155, 1164, 1165, 1170, 1174, 1175, 1179, 1185, 1188, 1190** (all of them in the train region; no thin day after 1190). Day 1150: 4,482,952 rows, 778,740 users, 51.4% sentinel hash `55cc577396e77d0e`, 1,707,712 `fmcg` and 2,775,240 `nfmcg` rows.

## 7. How the existing feature blocks name columns (for blocks V, L, R, S)

From `src/csr/modules/adoption/features/blocks.py` and `registry.py` (windows `feature_days = (1, 7, 30, 60)`, W = 60; vocabulary of 33 cells; the core registry storage hash `649ba0f353a1` is asserted by the X5 tests):

- `act__n_{k}d`, `act__active_days`, `act__recency_h`, `act__n_domains` (shared, all domains including the target).
- `tgt__{subdomain}__{action}__{k}d` per vocabulary cell of the target domain and k in (1, 7, 30, 60); `tgt__n_{k}d`, `tgt__recency_h`, `tgt__n_items_{k}d` for k in (7, 30, 60).
- `srcvol__{domain}__n_{k}d` (domains other than the target).
- `src__{domain}__{subdomain}__{action}__{k}d`, `src__{domain}__n_items_{k}d`, `src__{domain}__click_per_view_30d` and `clickout_per_click_30d` (ratios). Subdomain `-` is the placeholder where the source has none.
- `trn__*` only in Q6, not in Q5.
- Missing rule: all count columns zero-filled, recency and ratios NaN; every output `float32`; all blocks go through `features.base.window_events` (the guard that enforces `ts < c`).
- X5 block P: `pay__{stat}_{k}d`, `pay__recency_h`, `pay__has_pay`, `pay__top{NN}_30d`; stored outside the core registry under `data/processed/a1/<tier>/features/649ba0f353a1/shared/pay_v1/` with its own `spec.json`.
- The source-domain part of Q5 can be separated by column name: `srcvol__<d>__*` and `src__<d>__*` (`features.registry.column_keep` already parses `col.split("__")[1]` as the domain). The shared `act__*` block counts events of all domains, so it cannot be split by domain.
- Reviews were never a source: `INTERIM_DOMAINS = ("retail", "marketplace", "offers")`, the vocabulary has no reviews cell, `first_event` and the cohort inputs exclude reviews.

## 8. Other facts used by the X6 draft

- Receipt/catalogue categories: retail `category` has 20 levels (3.8% null items), marketplace 22 levels (41.6% null), union 23 levels (19 shared).
- Full `brands.pq` has 6 duplicated ids (53 rows), see section 2.
- Core action vocabulary of the outcomes: A1 retail `order`, B1 marketplace `clickout`, B2 offers `clickout`.
- Local XGBoost 3.4.1.
