# T-ECD Full payments events: schema probe (2026-12-05)

Scope: facts only, read-only, no outcome or label touched. Data: the 7 local days 1082 to 1088 of `payments/events/` (`data/raw/tecd_full/dataset/full/`, from the M1a probe), restricted to the Small user ids (`data/raw/tecd/dataset/small/users.pq`, 3,500,000 users). Script `scripts/x5_schema_probe.py`, raw numbers `tecd_payments_schema.json`. Run with `POLARS_MAX_THREADS=4 OMP_NUM_THREADS=4 nice -n 19` under `scripts/run_guarded.py --limit-gb 8` (peak 4.0 GB, 23 s), while the X1 queue was in its first tuning stage. The only remote reads were the dataset README (`README.md` of `t-tech/T-ECD` at the pinned revision `79bcf78c...`, anonymous, no personal data) and the file listing already recorded in `docs/results/tecd_full_probe.md`; no receipts file was downloaded.

## Columns of `payments/events/<day>.pq` (5 columns, row groups of about 262k rows)

| Column | Type | Content | Use in X5 |
| --- | --- | --- | --- |
| `timestamp` | Duration[us] | time since the undisclosed origin, whole-day part = file day | window guard; the same convention as the other domains |
| `user_id` | UInt64 | same id space as Small (100% of Small users are in Full) | join key |
| `brand_id` | UInt64, nullable | the store or partner of the transaction; **48.7% null** | brand features |
| `price` | Float64 | anonymised monetary value, **clipped to [-10, 10]** | amount features |
| `transaction_hash` | String (16 hex) | transaction id | **dropped** (see below) |

There is **no transaction type, MCC, category, currency or channel column**. The README describes `price` as "the monetary value of the interaction" and `brand_id` as "the seller, store, or partner associated with ... a transaction"; it states that numerical attributes were perturbed and timestamps jittered, with a minimum 12-hour gap required between the last event and the prediction time (the core already uses g = 12 h).

## Measured on Small users, days 1082 to 1088

| Quantity | Value |
| --- | --- |
| Rows per day (Small users) | 4.98 M to 6.16 M (mean 5.57 M); 39.0 M rows in 7 days |
| Small users with at least one payment in a day | 31.0% to 34.1% (1.08 M to 1.19 M users); in the 7 days **51.7%** (1,810,228 of 3.5 M). M1a: 90.7% of the Small users who are *active* in the three domains have a payment in the 7 days, so the payments block has coverage where the Q5 population is |
| Rows per user per active day | mean 4.85, median 3, p25 2, p75 6, p95 14, p99 22, p99.9 41, minimum 1 |
| `price` sign | 85.0% negative, 15.0% positive, 0 zeros (0.0002% null; no NaN, no inf). The sign convention is not documented (negative is presumably spending, positive a refund or income). X5 treats the two signs symmetrically and makes no claim about their meaning |
| `price` scale | mean -2.48, std 2.64; quantiles 1% / 25% / 50% / 75% / 99% = -7.95 / -4.37 / -2.58 / -0.95 / +5.14; absolute value median 2.79, p99 8.04. Clipped: 0.61% of rows sit at -10 and 0.001% at +10. About 2.78 M distinct values in a 2.8 M-row sample, so the amount is a continuous perturbed number, not a price list |
| `brand_id` | 96,541 distinct non-null brands in 7 days (Small `brands.pq` lists only 29,485 brands, 21,840 of them seen here, so it is not a usable catalogue). Concentration of the non-null rows: top 1 brand 10.0%, top 10 41.7%, top 100 73.1%, top 1000 91.7%. Distinct brands per user and day: mean 2.83, median 2, p99 9 |
| Overlap of payment brands with the brands of the Small item catalogues | share of non-null-brand payment rows whose brand also has items in: retail 12.3%, marketplace 4.3%, offers 43.7%. Payments are therefore partly linked to target-domain brands (a legitimate cross-domain signal, and the reason the top-brand block is not tied to any target domain) |
| `transaction_hash` | 0.986 rows per hash (98.6% of hashes have one row, 1.4% two, 0.04% three or more; day 1082 counts); 1.4% of hashes occur for more than one user; 0.35% mix a negative and a positive row. The hash adds no information beyond the row, so it is dropped at ingestion |
| Timestamps | microsecond resolution, 98.3% of rows have a distinct timestamp, 0% fall on a whole second (jittered), all inside their file day. A 12-hour embargo is representable exactly |
| Duplicates | 0 exact duplicate rows in the 7 days |

## What the schema allows

The signal in this domain is **how much, how often, how recently, in what sign, with how many distinct brands and with which popular brands**. Because there is no type field, "transaction-type shares" do not exist; the closest are brand shares, and the registered block uses the 20 most frequent brands (chosen on payments before the first train cutoff only) plus brand counts. Every quantity is cut by the same point-in-time guard as the other blocks: events strictly before the cutoff c = origin - 12 h, window [c - W, c), W = 60 days.

## Receipts (not downloaded)

`payments/receipts/<day>.pq` (1,017 daily files, days 0 to 1308; 338.4 GB for days >= 1082, `docs/results/tecd_full_probe.md`) hold, per the README, "detailed receipts with purchased items, their quantities, and prices" for **some** transactions, with items aligned to the Marketplace and Retail catalogues. They would add item and category semantics (and item-level links to the target domains) for the subset of payments that have a receipt, at 338 GB of extra download. Two cautions: (a) coverage is partial and unknown until a file is read, (b) item-level links to Retail items are close to the A1 outcome (a first retail order), so a receipts block needs its own leakage check (the receipts of the embargo interval and of the outcome window must never enter). **Receipts are not in the X5 main block**; at most an optional, separately registered sensitivity later.

## Cost of the Small-user payments table

Days 1089 to 1291 (203 daily files; the first window starts at day 1089.5 and the last cutoff is day 1291.5): about 351 GB to download one file at a time (392.6 GB for days >= 1082 over 227 files, 1.73 GB per file; the 7 local files are 1.70 GB each) and, after filtering to 3.5 M of 44 M users (7.95%) and dropping `transaction_hash`, about 5.5 M rows per day, about 1.1 B rows and an estimated 15 to 25 GB on disk. The measured download rate of the M1a probe was 17 to 28 MB/s per file (about 1 to 1.7 minutes per file), so about 4 to 7 hours in total.
