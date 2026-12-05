# SBOL probe for X3 (05/12/2026)

> **Status:** Withdrawn from Article 1 X3 on 05/12/2026; kept for Articles 2/3 (show/no-show, uplift).

Read-only probe of `data/raw/sbol/sbolpro_merged_final.pqt` (Kaggle `alexxl/sbol-dataset`, CC BY 4.0 per `DATA_LICENSES.md`, personal non-commercial use). No model and no metric: only counts of rows, users, labels and timestamps. Script `scripts/sbol_probe.py`, raw output `artifacts/x3/sbol_probe.json` (not committed). Lazy polars scans; the 1,345 feature columns are never loaded together (the four key columns whole; about 50 random feature columns for 2,000 users). Peak memory of the probe: **0.48 GB** resident (`/usr/bin/time`: 478,956 KB; `run_guarded` limit 28 GB, polled peak 0.42 GB); wall time 2.6 s.

## 1. What a row is

- File: 1,056,889 rows, 1,349 columns = `timestamp`, `user_id`, `product_id`, `is_sold` + 1,345 `feature_*` (all double); 190,439 users, 19 products (ids 0 to 18). Matches the dataset card.
- **A row is a (user, day, product) record.** The triple (`user_id`, `timestamp`, `product_id`) is unique (0 duplicates). A (user, day) has 1 to 9 product rows (median 3): 353,679 distinct (user, day) pairs. A (user, product) pair has 1 row in the median (95th percentile 2, maximum 31): 792,696 pairs.
- Users are thin: median 6 rows, 2 distinct days and 4 products per user; 17,260 users (9.1%) have one row; 112,038 users have at least 2 days.
- The columns alone cannot say that a row is an "offer"; the dataset card says "offers and purchases of banking products". The data are consistent with an offer log with an outcome label: several products share a (user, day), most (user, product) pairs are seen once, and `is_sold` is the outcome of that record (section 3).

## 2. Time span and granularity

- 2023-01-15 to 2023-05-15: **121 consecutive days**, one timestamp per day (all at 00:00:00, 121 distinct timestamps, every gap between dates is 1 day). Daily granularity only.
- Volume is very uneven: rows per day median 7,625, 25th percentile 612, 5th percentile 16, minimum 4 (the first and last days are nearly empty). By month: Jan (from the 15th) 229,119, Feb 345,970, Mar 292,327, Apr 184,141, May (1st to 15th) 5,332. Almost no Sundays (6,392 rows) and few Saturdays (80,031); Monday to Friday carry 180,000 to 206,000 rows each.

## 3. What `is_sold` means

- Values 0 and 1: 72,919 ones in 1,056,889 rows (**6.90%**). The rate differs strongly by product (table below): 30.3% and 30.8% for products 6 and 10, 23.3% for product 7, 5.2% for product 0, 0.015% (19 sales) for product 3.
- 72,379 of 792,696 (user, product) pairs have at least one sale; 59,478 users have at least one sale of any product.
- **A sale is mostly observed on the first day a pair appears:** 60,360 of 72,379 sold pairs (83.4%) have their first sale on the first day the pair appears; 12,019 (16.6%) have an unsold row before the sale. 6,481 sold pairs (9.0%) have further rows after the first sale (7,638 rows): a sold product can appear again.
- **First adoption is definable and nearly unique.** A pair has exactly one sale row in 71,862 of 72,379 sold pairs; 517 pairs (0.71%) have two or more sale rows, always on different days. First adoption = the first `is_sold = 1` row of a (user, product); how to treat the repeat sale (0.7% of sold pairs: ignore after the first) is a design choice for the addendum.
- Users with a sale in two or more products: 11,128 of 59,478 (18.7%); in 3 products 1,381 users, in 4: 175, in 5: 14.

Per product (landmarking columns for the 14-day horizon and weekly origins, see section 6; the two "other product" columns count first sales of the product that were preceded by a sale, or by any record, of another product on a **strictly earlier day**):

| product | rows | users | sale rows | rate | users with a sale | first sales after an earlier sale of another product | first sales after an earlier record of another product | median positives per weekly origin (H = 14 d) | origins with 100 or more positives |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 170,181 | 127,903 | 8,871 | 5.2% | 8,587 | 984 (11%) | 3,706 (43%) | 422 | 12/15 |
| 1 | 148,071 | 106,007 | 2,804 | 1.9% | 2,702 | 244 (9%) | 951 (35%) | 98 | 7/15 |
| 2 | 145,970 | 97,766 | 4,217 | 2.9% | 4,108 | 274 (7%) | 1,381 (34%) | 141 | 10/15 |
| 3 | 131,014 | 100,618 | 19 | 0.0% | 19 | 2 (11%) | 10 (53%) | 1 | 0/15 |
| 4 | 85,558 | 67,435 | 2,438 | 2.8% | 2,419 | 296 (12%) | 1,088 (45%) | 121 | 8/15 |
| 5 | 88,477 | 63,510 | 5,859 | 6.6% | 5,859 | 465 (8%) | 1,884 (32%) | 174 | 13/15 |
| 6 | 80,358 | 67,292 | 24,354 | 30.3% | 24,351 | 1,169 (5%) | 7,753 (32%) | 874 | 14/15 |
| 7 | 53,772 | 39,954 | 12,510 | 23.3% | 12,510 | 497 (4%) | 3,529 (28%) | 398 | 14/15 |
| 8 | 47,273 | 38,586 | 176 | 0.4% | 174 | 30 (17%) | 91 (52%) | 10 | 0/15 |
| 9 | 21,583 | 16,280 | 946 | 4.4% | 946 | 38 (4%) | 234 (25%) | 10 | 0/15 |
| 10 | 25,974 | 21,788 | 7,993 | 30.8% | 7,978 | 907 (11%) | 3,855 (48%) | 411 | 15/15 |
| 11 | 12,338 | 9,659 | 772 | 6.3% | 767 | 47 (6%) | 256 (33%) | 24 | 0/15 |
| 12 | 8,664 | 6,982 | 110 | 1.3% | 110 | 6 (5%) | 46 (42%) | 2 | 0/15 |
| 13 | 8,877 | 7,319 | 1,054 | 11.9% | 1,053 | 24 (2%) | 198 (19%) | 18 | 0/15 |
| 14 | 7,440 | 6,006 | 53 | 0.7% | 53 | 9 (17%) | 24 (45%) | 2 | 0/15 |
| 15 | 6,393 | 4,474 | 212 | 3.3% | 212 | 6 (3%) | 48 (23%) | 5 | 0/15 |
| 16 | 4,951 | 4,300 | 270 | 5.5% | 270 | 33 (12%) | 153 (57%) | 12 | 0/15 |
| 17 | 5,350 | 3,918 | 226 | 4.2% | 226 | 21 (9%) | 65 (29%) | 6 | 0/15 |
| 18 | 4,645 | 2,899 | 35 | 0.8% | 35 | 4 (11%) | 6 (17%) | 0 | 0/15 |

## 4. Do the 1,345 features move with the timestamp?

Sample: 2,000 users drawn (seed 17) among the 112,038 users with at least 2 days, 50 random feature columns, 14,445 rows.

- **Within a (user, day) the features are identical across the product rows** (4,180 (user, day) groups with 2 or more rows: 0.0% of (group, column) pairs differ). The features describe the user on that day, not the offered product.
- **Between days they do change, slowly and sparsely:** 14.8% of (user, column) pairs vary across the days of the user (19.5% for the 1,256 sampled users whose days span 14 days or more). 98% of the columns vary for at least one sampled user, 36% for at least 10% of the users, 8% for at least 50%; 2% never vary. 87% of the 2,951 consecutive-day transitions change at least one of the 50 columns (median gap 12 days).
- So the features are **time-stamped snapshots of the user (refreshed on active days), not a single static snapshot and not behaviour with its own event time.** Column mix of the sample: 42% binary, 10% integer-valued, the rest continuous; up to 26% missing in some columns.
- **Open caveat:** neither the data nor the two sources say whether the snapshot of day t uses only information up to day t, or already reflects a purchase made that day. A weak timing check (sampled users, 50 columns): the share of transitions with at least one changed column is 94% when the later day has a sale row (n = 441) against 87% otherwise, and 90% after a sale day (n = 464) against 88%. There is no clear jump at the sale day, but this cannot exclude that some of the 1,345 columns encode the purchase.

## 5. Can other products serve as source domains?

Yes, but the histories are thin.
- 11,128 users have sales in two or more products. Among the first sales of the eight products with enough positives (0, 1, 2, 4, 5, 6, 7, 10), 4% to 12% were preceded by a sale of another product on an earlier day (product 0: 984 of 8,587 = 11%; product 6: 1,169 of 24,351 = 5%; product 10: 907 of 7,978 = 11%), and 28% to 48% by any record of another product on an earlier day (product 0: 43%; product 6: 32%; product 10: 48%; product 7: 28%). Same-day records of other products are far more common (product 0: 7,850 of 8,587 first sales have another product's record on the same or an earlier day), but a same-day record is contemporaneous exposure, not history.
- A source domain would be defined by "product p" (its records and its sales before the origin) plus the user snapshot features, in the way T-ECD retail and marketplace are source domains of the offers target. The subgroup with a non-empty source history is a minority at every origin.

## 6. Positives per weekly landmarking origin

Weekly origins every 7 days from 2023-01-22; a positive is a first sale of the product in (origin, origin + H days] by a user who was observed (any row) at or before the origin and had no sale of that product at or before it; eligible = observed users without a prior sale of the product. Observed users grow from about 31,000 at the first origin to about 189,000 at the last, because a user enters the data at the first record.

- H = 14 days (15 origins): products 0, 2, 4, 5, 6, 7 and 10 have a median of 121 to 874 positives per origin (product 6: 874, product 0: 422, product 10: 411, product 7: 398, product 5: 174, product 2: 141, product 4: 121; product 1: 98). Products 3, 8, 9 and 11 to 18 have a median of 0 to 24 and are unusable as targets.
- H = 7 days (16 origins): the same products have a median of 52 (product 1) to 480 (product 6) per origin; products 6, 7, 10 and 0 reach 100 or more in 11 to 16 of 16 origins.
- H = 28 days (13 origins): products 0, 1, 2, 4, 5, 6, 7 and 10 have 100 or more positives in 11 to 13 of 13 origins; totals over the origins: product 6: 18,582; product 0: 9,770; product 10: 9,020; product 7: 8,481.
- Positives per origin are not stable: they grow several-fold from late January to March for products 0 and 6, there is a hole at the sixth origin (about 26 February: product 5 has 0 positives at H = 7 days, product 6 has 2), and product 9 collapses from that origin on; the calendar has to be cut by time with the volume profile in view.

## Gate verdict: feasible with caveats, for a first-adoption landmarking design on 7 to 8 of the 19 products

Feasible because: first adoption is definable (first `is_sold = 1`, a repeat in 0.7% of sold pairs); timestamps are daily over 121 days, enough for about 15 weekly origins; seven products (0, 2, 4, 5, 6, 7, 10; product 1 at the margin) have about 100 or more positives in most weekly origins at a 14-day horizon, product 6 about 870; the features are user-by-day snapshots that vary over time, not a pure static snapshot; other products' sales and records give a cross-product history; the licence (CC BY 4.0) allows the personal non-commercial use.

Caveats a design must carry (none is a blocker; all must be written in the X3 addendum before any test is read):
1. **A row is an offer record and a sale only exists inside one.** The bank decides who is offered which product; a user never offered a product cannot be positive. A landmarking design over all observed users mixes adoption with the targeting policy. The offer-conditional alternative (unit = a (user, day) record of the target product, label = `is_sold`) removes that but answers a different question (conversion given an offer, not adoption).
2. **83% of sales are on the first day a (user, product) pair appears:** all features and source history must come strictly before the origin, and an origin cannot be placed after the offer day.
3. **Thin histories:** median 2 active days per user; only 4% to 12% of first sales follow a sale of another product, so a cross-product gain would be estimated on a small, selected subgroup (the analogue of the naive cohort).
4. **Feature timing is unverified** for the 1,345 anonymous columns (section 4). They would be a sensitivity arm, with the last snapshot strictly before the origin, never in the primary comparison.
5. **Calendar:** a growing observed population (31k to 189k users), very uneven daily volume (some days with fewer than 100 rows) and a nearly empty Sunday; the split into train, val and test origins has to respect that and the horizon.
6. **No join with MegaMarket or Zvuk** (the user-id space is shared with MegaMarket, but a join would carry CC BY-NC-SA 4.0 share-alike): X3 on SBOL stays inside SBOL.

## Sketch of a possible X3 design (not registered; no model fitted, no metric computed)

Target products 6, 7, 10, 0 and 5 (2 and 4 as secondary), outcome = first sale of the product within H = 14 days of a weekly origin, unit = (observed user, origin) with no sale of the product at or before the origin; the origin cutoff is the end of the origin day and every input must have a timestamp at or before it. Learner XGBoost-GPU (the route of X4), seeds 17, 23 and 42, the A1 reading rule (paired user-cluster bootstrap on AP; delta_min to be re-derived for SBOL from the noise of the target-only arm rather than copied from A1). Feature ladder in the image of A1: Q2 = the target product's own records and sale history; Q5 = Q2 plus the records and sales of the other 18 products as source domains (counts and recency in 7, 30 and 60 days before the origin, as for T-ECD); a Q6-like sensitivity = the last user snapshot (grouped feature blocks) at or before the origin. The first comparison is Q5 against Q2 per target product (the cross-product gain r), reported for the cohort with an empty target history and for the others, and an offer-conditional variant (unit = the target-product record) as the second view for caveat 1. Calendar: about 15 weekly origins between 2023-01-22 and 2023-05-01 cut by time (about 8 train, 3 val, 3 test, one gap week for the horizon); the test origins are read once, after an addendum is written, as in A1. If the cross-product gain on the small cohort cannot be separated from zero because of the thin histories, X3 reports that as its result rather than widening the cohort definition.
