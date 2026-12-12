# T-ECD Full: brands, receipts and pre-1082 history probe (2026-12-07)

Scope: facts only. No label, outcome, cohort, model or score. Dataset `t-tech/T-ECD`, pinned revision `79bcf78cd4699267f561ad3fd51fe7b52af53083`, anonymous access, no personal data sent. Local reads capped (`POLARS_MAX_THREADS=6 OMP_NUM_THREADS=6 nice -n 19`, `scripts/run_guarded.py --limit-gb 8`, peak 3.4 GB). `payments_small` read only. Script `scripts/tecd_receipts_brands_probe.py`, raw numbers `tecd_receipts_brands_probe.json`.

Downloaded (under `data/raw/tecd_full/dataset/full/`, not committed): `brands.pq` 0.113 GB, `payments/receipts/{01150,01185,01220}.pq` 1.401 + 0.103 + 1.566 GB. Disk after: 173 GB used, 784 GB free.

Commands:
```
python scripts/tecd_receipts_brands_probe.py list       # HfApi.list_repo_tree(dataset/full, recursive, revision pinned, token=False)
python scripts/tecd_receipts_brands_probe.py download   # hf_hub_download(..., token=False) for brands.pq and the 3 receipt days
python scripts/run_guarded.py --limit-gb 8 -- python scripts/tecd_receipts_brands_probe.py analyze
```
(env: `PROBE_LISTING`, `PROBE_DL` point to scratch files for the listing and download timings; run with `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`.)

## 1. brands.pq

251,439 rows, 2 columns: `brand_id` UInt64 (0 to 251,392; 251,392 distinct, so 6 duplicated ids; 0% null) and `embedding` Array(Float32, 300) (59.5% null; 101,776 brands have one; the vectors are unit norm). **No category, sector, MCC, name or any other categorical field**; the only content is the 300-d embedding. Small's own `small/brands.pq` (already local) is a subset: 29,485 rows, 7,048 with an embedding.

Payments_small spending against it (Small users, rows of `payments_small`):

| Day | Rows | Users | Distinct brands | Rows whose brand is in brands.pq | Rows with an embedded brand | Users with >=1 such row | Share of |price| on embedded brands |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1150 | 5,314,222 | 1,148,745 | 40,112 | 100% | 38.6% | 50.7% | 19.2% |
| 1185 | 5,623,336 | 1,134,248 | 42,731 | 100% | 39.1% | 53.9% | 20.5% |
| 1220 | 6,049,692 | 1,182,738 | 47,077 | 100% | 38.9% | 53.2% | 19.9% |

So brands.pq gives no sector. It gives a text-like brand embedding for about 39% of Small payment rows (about 20% of the absolute price mass). Whether the embedding encodes sector is untested (no labels were used).

## 2. Receipts (days 1150, 1185, 1220)

Schema (all days): `timestamp` duration[us], `user_id` u64, `brand_id` u64, `approximate_item_id` string, `count` f64, `price` f64, `transaction_hash` string (16 hex). Item fields: only the item id (`fmcg_<n>` or `nfmcg_<n>`), count and price. No category column in the receipt itself.

| | 1150 | 1185 | 1220 |
| --- | --- | --- | --- |
| file size | 1.401 GB | 0.103 GB | 1.566 GB |
| Full rows / users | 57,967,687 / 9,818,513 | 4,368,184 / 2,173,215 | 64,168,619 / 10,624,605 |
| Small rows / users | 4,482,952 / 778,740 | 339,099 / 173,254 | 5,015,717 / 843,814 |
| Small share of Full rows | 7.73% | 7.76% | 7.82% |
| payments_small rows / users that day | 5.31 M / 1.149 M | 5.62 M / 1.134 M | 6.05 M / 1.183 M |
| Share of Small payment users with >=1 receipt row | 51.2% | 12.0% | 54.3% |
| Share of Small receipt users with a payment row that day | 75.5% | 78.6% | 76.1% |
| Receipt rows per Small receipt user (p25 / p50 / p75 / p99) | 1 / 3 / 7 / 38 | 1 / 1 / 2 / 11 | 1 / 3 / 7 / 37 |

Day 1185 is thin (4.4 M rows against 58 to 64 M). 16 of the 227 files for days >= 1082 are below 0.8 GB (15 of them 0.02 to 0.12 GB, e.g. 1140, 1145, 1154, 1155, 1164, 1165, 1170, 1174, 1175, 1179, 1185, 1188, 1190), so some days are sparse or partly missing.

**Join key and coverage of payment rows.** The receipt `timestamp` and `price` do not equal the event's (exact `(user_id, ts)` match with payments_small: 0.0%; same-user same-price: 0.006%), so the only usable key is `transaction_hash`. The local `payments_small` has no hash (dropped at ingestion), and the local raw events with hashes are days 1082 to 1088 only, so **the share of Small payment rows that have a receipt could not be measured** without one more download (the events file of one of the three days, 1.7 GB, or a receipts day in 1082 to 1088). Bounds: the number of distinct non-sentinel hashes in the Small receipts is 20.5% (1150), 1.9% (1185), 20.3% (1220) of the payment rows of that day; receipts have on average 2.0 rows per hash.

**Sentinel hash.** One hash, `55cc577396e77d0e`, carries 51.4% (1150), 55.6% (1185), 50.8% (1220) of the Small receipt rows (2.30 M rows, 559,750 users on 1150; the next largest hash has 110 rows). It is a placeholder for receipts that have no transaction (cannot be linked to an event). Without it: 2.18 M rows, 570,226 users (1150); 41.6%, 7.4%, 44.0% of Small payment users have a non-sentinel receipt. About 19% of receipt-holding payment users appear only under the sentinel (51.2% with any receipt vs 41.6% with a linkable one, day 1150).

Other fields: `brand_id` is 82 to 85% null (the non-null ones are all in brands.pq); `price` 1.3 to 1.5% null; prices are on the same anonymised scale as the catalogues (97.8 to 98.0% negative, median -3.93); `count` median 1, 4.4 to 5.6% non-integer.

**Items and catalogues.** Item ids are in the same namespace as the catalogues: prefix `fmcg_` (retail items; 22.3 M of 58.0 M Full rows on 1150) and `nfmcg_` (marketplace; 35.6 M). No other prefix exists on the three days (Full and Small). Match of `approximate_item_id` to Small `retail/items.pq` (250,856 items) and `marketplace/items.pq` (2,325,409 items), exact `item_id`:

| | 1150 | 1185 | 1220 |
| --- | --- | --- | --- |
| `fmcg_` rows matched to retail items | 31.2% (533,512 of 1,707,712) | 30.8% | 32.5% |
| `nfmcg_` rows matched to marketplace items | 11.6% (321,030 of 2,775,240) | 10.4% | 14.6% |
| all rows matched | 19.1% | 17.2% | 20.6% |
| rows with a category after matching | 15.7% | 14.0% | 17.2% |
| distinct items / matched | 528,483 / 89,291 | 117,687 / 21,975 | 526,169 / 93,462 |

The Small catalogues only contain items seen in Small interactions, so most receipt items (81%) are not in them; the Full catalogues (retail items 1.31 GB, marketplace items 31.95 GB incl. embeddings) were not downloaded, and the "approximate" id suggests the match to either would stay below 100%.

**Category fields.** Only through the catalogues: `category` (retail 20 levels, 3.8% null; marketplace 22 levels, 41.6% null) and `subcategory` (174 and 192 levels). Matched receipt rows hit 22 to 23 top-level categories. Distribution of matched rows with a category (day 1150 / 1220, rows): Foodstuffs and Beverages 481,924 / 525,867 (about 3/4 of categorised rows, of which retail 452,821 / 472,666); Miscellaneous Goods (Uncategorized) 64,244 / 82,500; Cosmetics, Personal Care, Health 33,185 / 41,789; Home Improvement 22,804 / 33,612; Electronic Devices 17,101 / 28,787; Children's Products 16,609 / 47,108; Pharmaceuticals 9,691 / 13,972; Construction and Renovation 7,810 / 35,234; Pet Supplies 7,686 / 8,359; Cleaning 7,172 / 8,669; Automotive 6,251 / 3,996; Outerwear 4,769 / 5,185; Household Appliances 4,759 / 5,079; Fashion Accessories 4,656 / 5,250; Sports 4,359 / 5,593; Hobby 3,252 / 3,222; Other 2,658 / 2,397; Furniture 1,557 / 1,569; Office Supplies 1,540 / 1,406; Footwear 455 / 1,437; Printed Media 335 / 512; Professional Tools 36 / 89. Full lists for all three days are in the JSON.

**Do receipts add sectors beyond the 4 domains? No.** Every receipt row is a retail (`fmcg_`) or marketplace (`nfmcg_`) item id; there are no offers items, no services, no other sector. They re-describe retail and marketplace purchases at item level (what was in the basket of a payment, possibly in a store outside the retail domain's own events). The only genuinely new information is what a payment user bought as items, plus quantities and price.

**Leakage concerns for the retail-adoption target A1.** (a) A `fmcg_` receipt item is a retail item bought, by a user whose payment may be a first retail purchase; if the receipt of an embargo or outcome window enters features, it describes the outcome (a purchase of a retail item) almost directly, and the item id namespace is the same as the target's. (b) Receipts are filed at the transaction time, so receipts after the cutoff must never be used; a receipt-based feature needs strict `timestamp < cutoff` and the same embargo as payments. (c) Receipt presence is selective (about half of payment users, 50% sentinel rows, sparse days), so missingness may itself carry information about when and where users paid, and the sparse days (e.g. 1185) create calendar artefacts. (d) For B1/B2 (marketplace and other targets) the same applies to `nfmcg_` items.

## 3. History before day 1082 (listing only, sizes in GB, Full)

Estimated Small size = Full size x 3,500,000 / 43,997,878 = 0.0795 (uniform user sample, ignoring per-file overhead; parquet filtering usually gives a somewhat smaller ratio because dropped columns and hash are not counted).

| Domain (`events`) | Days < 1082: files, Full GB, est. Small GB | Days 1022 to 1081 (60 days): Full GB, est. Small GB | Days >= 1082 Full GB (for reference) |
| --- | --- | --- | --- |
| marketplace (from day 516) | 566, 5.20, 0.41 | 2.81, 0.22 | 15.40 |
| offers (from 365) | 717, 159.88, 12.72 | 17.87, 1.42 | 62.80 |
| retail (from 730) | 352, 3.37, 0.27 | 1.06, 0.09 | 23.26 |
| reviews (from 0) | 1,082, 9.97, 0.79 | 0.72, 0.06 | 1.03 |
| payments events (from 0) | 1,082, 1,196.45, 95.18 | 98.94, 7.87 | 392.61 |
| payments receipts (from 0, 790 files) | 790, 556.62, 44.28 | 82.74, 6.58 | 338.41 |

The retail and marketplace history is cheap (0.27 and 0.41 GB filtered for the whole pre-window); offers history is the large part (160 GB raw). The 60 days 1022 to 1081 of the four interaction domains together are 22.5 GB raw (marketplace + offers + retail + reviews), about 1.8 GB for Small users; adding payments events and receipts, 182 GB raw, about 14.5 GB filtered.

## 4. Estimate: receipts for days 1082 to 1308

- Raw: 227 files, 338.41 GB (median file 1.58 GB; 16 files below 0.8 GB).
- Filtered to Small users, `transaction_hash` dropped, zstd: measured 0.068 GB (1150, 4.9% of raw), 0.077 GB (1220, 4.9%), 0.005 GB (1185, 5.3%), so about **16.6 GB** (about 20 to 25 GB if the hash is kept). The raw files cannot be kept for all days at once only if disk is short: 338 GB fits (784 GB free) but download-filter-delete one file at a time needs about 2 GB.
- Time (download only): measured 6.8 MB/s for a clean single-file transfer (1220, 232 s), about 9.8 MB/s pooled over the three days (including a resumed and a stalled transfer; one stall of over 2 minutes needed a restart, resume works), versus 17 to 28 MB/s in the M1a events probe. That gives **13.8 h at 6.8 MB/s, 9.6 h at 9.8 MB/s, 3.4 to 5.5 h at 17 to 28 MB/s**; plan 10 to 14 h and a download loop with retry/resume. Filtering adds about 1 to 2 minutes per file.
- Also needed before any use: one events day with `transaction_hash` (1.7 GB) or keeping the hash in `payments_small`, to measure the row-level receipt coverage.
