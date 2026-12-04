# T-ECD Full: read-only probe (2026-12-04)

Scope: facts only. No model was fitted, no missing domain was downloaded, no outcome table was built. The remote part is a metadata listing of the public Hugging Face repository (anonymous requests, no token, no personal data sent). The local part reads `users.pq` and parquet footers (row counts) with capped threads (`POLARS_MAX_THREADS=6 OMP_NUM_THREADS=6 nice -n 19`).

## 1. How the local copy was made

- Dataset: Hugging Face `t-tech/T-ECD`, pinned revision `79bcf78cd4699267f561ad3fd51fe7b52af53083` (`configs/datasets/manifests/tecd_downloader.json`; last modified on the hub 2026-10-05, so the pin is still the head). Downloader: the authors' `tecd_downloader.py` (sha256 `86255ac0...b9b806d` in the manifest).
- Small: `data/raw/tecd/dataset/small/` (9.8 GB, complete, days 1082 to 1308).
- Full, partial, from the M1a payments probe: `data/raw/tecd_full/dataset/full/` holds `users.pq` (0.11 GB), `payments/events/` days 1082 to 1088 (7 files, 11.9 GB, 490.6 M rows) and `retail/events/01082.pq` (0.04 GB, 5.81 M rows). Nothing else of Full is local. Main checkout: `/home/aiden/Workspace/cross-service-reco-signal-to-uplift`.

## 2. What the FULL release contains (remote listing, revision above)

6,872 files in the repository. `dataset/full/`:

| Domain | Daily files | Day range | Total size | Of which days >= 1082 (the Small window) | Non-daily files |
| --- | --- | --- | --- | --- | --- |
| marketplace | 793 | 516 to 1308 | 52.55 GB | 15.40 GB (227 files) | `items.pq` 31.95 GB (embeddings) |
| offers | 944 | 365 to 1308 | 222.76 GB | 62.80 GB | `items.pq` 0.08 GB |
| retail | 579 | 730 to 1308 | 27.93 GB | 23.26 GB | `items.pq` 1.31 GB |
| reviews | 1,309 | 0 to 1308 | 10.99 GB | 1.02 GB | none |
| payments `events/` | 1,309 | 0 to 1308 | 1,196.45 + 392.61 = 1,589.1 GB | 392.61 GB | none |
| payments `receipts/` | 1,017 | 0 to 1308 | 556.62 + 338.41 = 895.0 GB | 338.41 GB | none |
| brands, users | | | 0.11 GB + 0.11 GB | | |
| **Full total** | 5,956 files | | **2,798.5 GB** (payments 2,484.1; marketplace, offers, retail, reviews with items 314.2; brands and users 0.2) | | |

(The 393 GB quoted in M1a for payments is the `events` part for days >= 1082 only.)

`dataset/small/`, for comparison: marketplace 3.71 GB, offers 4.49 GB, retail 2.13 GB, reviews 0.08 GB, 227 daily files each (days 1082 to 1308), no payments. The hub README: Small ~3.5 M users, ~1 B interactions; Full ~44 M users, ~135 B interactions, 1,300+ days, 5 domains.

## 3. Local statistics

| Quantity | Small | Full | Note |
| --- | --- | --- | --- |
| users in `users.pq` | 3,500,000 | 43,997,878 | all `user_id` unique |
| `user_id` range | 3 to 89,918,711 | 0 to 89,918,711 | |
| Small users found in Full by exact `user_id` join | **3,500,000 = 100.00%** | | same id space, no hashing needed |
| `region` and `socdem_cluster` agreement on the join | 100.00% / 100.00% | | |
| Full users not in Small | | **40,497,878 (92.05%)** | = 11.57 times the Small users |

- **The id spaces are the same.** `uhash_v1` (splitmix64 mod 100, `core/hashing.py`) is our own sub-sampling hash, not an id mapping; it is applied to the raw `user_id` in both files and is balanced in both (bucket share 0.9964% to 1.0030% in Full, 0.9849% to 1.0110% in Small), so the S1/S2/S3 tiers of the core are defined the same way on Full.
- **Small looks like a uniform random user sample of Full.** Marginals of `region` (91 levels) and `socdem_cluster` (22 levels) differ by at most 0.031 and 0.022 percentage points; in the M1a payments probe, day 1082 had 1,149,998 Small users out of 14,457,437 Full payment users (7.95%), the same as 3.5 M of 44.0 M users (7.95%). The retail rows of Small users in Full equal Small row for row on day 1082 (387,302 of 5,813,337 Full rows, match 100%, M1a).
- **Time window.** Full is not later than Small: both end at day 1308, and Small starts at 1082. Full extends backwards (retail from day 730, marketplace from 516, offers from 365, reviews and payments from 0). A later time window does not exist.
- **Rows.** Small, days 1082 to 1308: marketplace 130.4 M, offers 633.2 M, retail 267.0 M, reviews 0.36 M. Full for the same days is not local; from the file-size ratio to Small (marketplace 13.9, offers 14.0, retail 12.6) it is about 1.8 B, 8.9 B and 3.4 B rows. Full payments events: 62.7 M to 77.4 M rows per day (7 local days, 490.6 M rows), so about 16 B rows for the 227 days.

## 4. Feasibility of a Full run with our pipeline

**Disk.** To run the core pipeline (retail, marketplace, offers, reviews, brands, users) on the Small window, days 1082 to 1308: marketplace 15.40 + items 31.95, offers 62.80 + 0.08, retail 23.26 + 1.31, reviews 1.02, brands 0.11 = **about 136 GB** to download (payments are not used by the ladder). Free space is 750 GB of 1,007 GB. Processed data of the Small pipeline is 7.23 GB (interim) + 1.68 + 1.54 (half-day) + 2.28 (S3 features) = about 13 GB; scaled by the volume ratio (14 times) about 180 GB if all users are kept, much less if users are filtered early. Both fit. Optional: payments events days >= 1082 would be 393 GB more (receipts 338 GB), which also fits but the ladder does not use it.

**RAM.** Measured on Small: the S3 test ladder (100% of Small users, 5 origins) peaked at **28.7 GB** (this is the "27.9 GB" of plan 34; the manifest of the run says 28.681 GB); the val ladder (3 origins) at 18.3 GB. The two peaks give about 5.2 GB per origin (S3 scale) on top of about 2.7 GB. Feature building runs in slices of 5 `uhash_v1` buckets and stays near 3.3 GB at any tier (`m1c_resources.md`); `index_dev` peaked at 3.1 GB for 2.48 M users with events, which scales to about 36 GB if it is built for all 28.7 M users with events outside Small.

Model: `peak = 2.7 GB + 5.2 GB x (origins resident at once) x (users / Small users)`. The current `run` keeps every origin of a split (and all seven arms) in memory, which is why the S3 test peak is 28.7 GB; per-origin processing means scoring one origin at a time (a change of the run stage, not of the features).

| Option | Users of Full not in Small scored | Times Small | Est. peak | Fits in 28 GB? |
| --- | --- | --- | --- | --- |
| Existing `run`, no sampling | 40.5 M | 11.57 | about 2.7 + 5.2 x 5 x 11.57 = 300 GB (test) | no |
| Existing `run`, all origins resident, sample fraction f | f = 0.08 (3.2 M users) at test, f = 0.14 (5.7 M) at val | 0.9 / 1.6 | 28 GB | only as large as Small itself: no power gain |
| **Per-origin scoring, sample f = 0.10** | 4.0 M | 1.16 | about 8.7 GB | yes |
| **Per-origin scoring, f = 0.25** | 10.1 M | 2.89 | about 17.8 GB | yes |
| **Per-origin scoring, f = 0.40** | 16.2 M | 4.63 | about 26.8 GB | yes, at the margin |
| Per-origin scoring, f = 0.42 | 17.0 M | 4.86 | about 28 GB | the limit |
| Slice-wise scoring (score each 5-bucket slice as its features are written; keep only `user_id`, `origin`, scores, label) | 40.5 M (f = 1) | 11.57 | about 3.3 GB features + models + predictions, estimated under 10 GB | yes |

These are linear extrapolations from two measured points (S3 val with 3 origins, S3 test with 5) and one scaling observation (S2 to S3: 3.95 to 15.4 GB for 5 times the users). They are **not measured on Full** and carry at least a 30% uncertainty. **With per-origin processing a user sample of f <= 0.40 of the users outside Small (16 M users, 4.6 times Small) keeps the estimated peak under 28 GB; f = 0.25 leaves a safe margin. Without any change of the code only f of about 0.08 fits, which is the size of Small. Full minus Small in its entirety (f = 1) needs slice-wise scoring and then fits easily in RAM; disk and time (feature building about 100 minutes at the Small rate of 507 s per 3.5 M users) become the limits.** The models are not stored in the run directories, so scoring Full users also requires retraining the same models (LightGBM on the CPU for the locked arms, bit-identical by A3), which costs the same as before.

## 5. Can Full serve as an independent holdout?

The requirement was disjoint users or a later time window, and exclusion of Small users.

- **Later time window: no.** Full ends at the same day as Small (1308).
- **Disjoint users: yes, 40.5 M users.** Because the id space is identical (100% of Small is inside Full), the holdout is **Full minus Small** (anti-join on `user_id` against `data/raw/tecd/.../users.pq`), and no Small user may enter it, in features, labels or the item statistics.
- It is an **independent-user replication in the same calendar**, not an out-of-time one. It removes the winner's-curse and sampling-noise limits of the 3.5 M users but shares items, promotions and seasonality with Small. Earlier days exist (retail from 730, marketplace from 516, offers from 365), so a backwards out-of-time replication is a separate option; it needs a shifted calendar and a different design, and would add download volume (offers days < 1082 alone are 160 GB).
- Statistical independence from the models: the models are trained on Small users at origins 1150 to 1220, so Full minus Small users are never seen by them. Before use, check that no feature is an aggregate over other users that includes later events (the registry features are per user at the origin; this should be asserted by test, not assumed).
- Any use must be **registered before the first Full-minus-Small score is computed** (own addendum and tag, as for X4): the models, origins, outcomes, the sample fraction and the sampling buckets.

## 6. Which open questions Full could power (rough, from the Small K1 CIs)

The Small K1 CIs (locked test, naive cohort, Q2 to Q5 r, 95% CI): **B1 +6.5% [-3.2, 16.6]** (half-width 9.9 points), **B2 +11.8% [-7.5, 23.8]** (15.7), A1 +40.1% [34.7, 46.5] (5.9, already decisive). The half-width scales as 1 / sqrt(number of users) (positives are proportional to users). With the true effect taken as the test point estimate or the val point estimate (B1 +9.3%, B2 +16.1%), the probability that the lower bound of a single 95% CI is above 0 / above the MME of +5%:

| Holdout size | Half-width B1 naive | Half-width B2 naive | B1 P(lb > 0), P(lb >= +5%) at true 6.5% / 9.3% | B2 P(lb > 0), P(lb >= +5%) at true 11.8% / 16.1% |
| --- | --- | --- | --- | --- |
| Small test (as is) | 9.9 | 15.7 | | |
| Full minus Small, f = 0.25 (10.1 M users, 2.9 x Small) | 5.8 | 9.2 | 0.59, 0.07 / 0.88, 0.30 | 0.71, 0.30 / 0.93, 0.66 |
| f = 0.40 (4.6 x) | 4.6 | 7.3 | 0.79, 0.09 / 0.98, 0.45 | 0.89, 0.45 / 0.99, 0.85 |
| f = 1.00 (11.6 x, needs slice-wise scoring) | 2.9 | 4.6 | 0.99, 0.17 / 1.00, 0.83 | 1.00, 0.83 / 1.00, 1.00 |

These are single-test powers; K1 has a Holm family of 6, so the effective level is stricter and the powers are somewhat lower. Reading: **to decide K1 naive for B1 and B2 (sign and the MME) Full minus Small needs about f = 0.4 to 1.0; f = 0.25 would only roughly halve the interval.** A pooled-population primary (B1 +2.6%, B2 +2.0% on Small, CI half-widths of 1.3 and 0.8 points) does not need Full.

**X4 confirmation.** The single best X4 arm against LightGBM (the c_L of X4, a paired AP ratio of two different models, whose Small half-width is expected to be of the order of the Q2 to Q5 test half-width, 4.4 points for A1, 1.3 for B1, 0.8 for B2, perhaps 1.5 times larger for models of different classes). Full minus Small at f = 0.25 (2.9 x Small) shortens those by a factor 1.7, to about 2.6 points for A1 and about 1 point for B1/B2, which is enough to resolve the MME of +5% for A1 as well. The confirmation can be done at the **val and gap origins** (1235 to 1256) of Full minus Small, which keeps the locked test origins unread for new users; this would replace the one-origin, low-power use of the gap origin in the X4 addendum (section 8 there) by an independent-user confirmation with 2 to 12 times more users.

## 7. License (checked on the dataset page, 2026-12-04)

The hub page of `t-tech/T-ECD` (README at the pinned revision, front matter `license: cc-by-nc-sa-4.0`; the page's "License" section): "This dataset is released under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0) licence". The API reports `license:cc-by-nc-sa-4.0`, not gated, not private. The dataset page also states: "To prevent data leakage, events from the final 12 hours should not be used for prediction tasks" (the 12 h embargo already in the protocol). The license covers Small and Full alike; the project's use (personal, non-commercial, results and derived tables not redistributed) stays within it, as recorded in `DATA_LICENSES.md`. The hub's download example uses a token; the listing above did not need one.

## 8. Recommendation

1. **Yes, use Full as an independent-user holdout, as Full minus Small (40.5 M users), never as a pooled larger sample.** It is the only route to power the two questions that are underpowered on Small (K1 naive for B1 and B2) and to confirm the best X4 arm without touching the locked test again.
2. **Download only the domains the ladder uses, days >= 1082: about 136 GB** (marketplace, offers, retail, reviews, brands, items). Not payments. The user decides; nothing is downloaded by this probe.
3. **Sampling:** the existing `run` fits only a Small-sized sample (f about 0.08), so a change to per-origin scoring is needed first. Then use f = 0.25 of Full minus Small (10.1 M users, estimated peak about 18 GB) for the X4 confirmation; for K1 B1 and B2 either f = 0.40 (estimated 27 GB, at the limit, rough estimate) or, better, slice-wise scoring (no sampling, estimated under 10 GB). Measure the first stage on a 2% sample before committing to f (the extrapolations above are not measured on Full).
4. Before any scoring: a dated prereg addendum (tag first) with the models, origins, sample buckets and reading rules; assert that Small users are excluded; retrain the locked models identically (the run directories hold no model files).
