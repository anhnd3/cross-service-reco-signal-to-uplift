# Article 1 (Signal): protocol closed at M1b

Status: closed 2026-11-29 for G1b. Decisions below used **train and val origins only**; the only
quantity read beyond day 1263 is retail `view` *volume* (integrity level, no outcome). Source numbers are in
`docs/dataset_cards/tecd_m1a_profile.md` and `tecd_m1b_profile.md`; the machine-readable form is
`configs/experiments/a1/_base.yaml`.

## 1. Dataset
T-ECD Small (dataset sha `79bcf78c...`, 227 days 1082-1308, sha256 manifest `configs/datasets/manifests/tecd_small_full.json`)
stays the primary dataset. G1a passes for A1, B1 and B2. Full is not needed: Payments is infeasible (below).
License use: personal non-commercial research, CC BY-NC-SA 4.0; no data or derived tables are published.

## 2. Outcomes
| ID | Definition | Role |
| --- | --- | --- |
| A1 | first observed retail purchase event (`order` in retail) | primary |
| B1 / B2 | first marketplace / offers `clickout` | secondary, reported separately, called high-intent engagement |
| A2 | first order in a retail **subcategory** | conditional, deferred until after the primary |
| A3 | Payments first transaction | **dropped** |

* Retail `order` rows are item lines. All 5.53M rows (52,201 users) are in subdomain `other`; no duplicate (user, ts, item).
  Consecutive rows of a user are spaced by a median 20 min (78% within 1 h, 18% 1-12 h, 3% beyond 24 h), so a basket is spread over
  minutes to hours by timestamp jitter, not stamped at one instant. Only 36% of order rows have an earlier view/click/cart of the same
  item (cart 30%): many purchases have no browsing trail. Hence the name "purchase event", not "adoption".
* The label is `first qualifying outcome in [t, t+H)`; row counts do not affect it.
* Embargo g = 12 h exceeds the observed spacing scale (only ~3.6% of consecutive order gaps exceed 12 h). The 48 h embargo is a diagnostic.
* A3: Full payments for 1082-1308 is 393 GB of events (+338 GB receipts) against the 100 GB limit, and 52% of Small users already pay
  within 7 days (first-transaction adoption is saturated). Small is an exact row-level subset of Full (identity check passed), so the
  limitation is the service, not the identifiers. It is reported as a limitation.
* A2: category has only 21 values (17 with >= 200 positive users, below the 30 required); subcategory has 154, 63 with >= 200. A2 uses subcategory.

## 3. Time conventions
All windows are half-open. Origin t = 00:00 of day d, information cutoff c = t - g (g = 12 h), history [c-W, c), embargo [c, t),
outcome [t, t+H). W = 60, B = 60, H = 14, origins every 7 days.
* **Eligibility at c:** first event < c - B; at least one retail/marketplace/offers event in [c-W, c); no qualifying outcome before c.
  Reviews are not used for `first_ts` or `active`.
* **E-dep (primary):** population = all eligible users; users whose first outcome falls in [c, t) stay with y = 0 and `embargo_outcome = 1`.
  **E-retro (sensitivity):** drop them. Embargo outcomes are 1-3% of positives (A1 val 0.9-1.6%), so the two estimands differ little.
* **`confirmed`:** a second qualifying outcome at least **24 h** after the first, inside [t, t+H+14d); H_eff = 28 days.
  It is null when `t + 28 > T_end` and, on val, whenever the window would reach day 1264 (only val origin 1235 qualifies).
  It is a robustness label and never promotion criterion on this calendar.

## 4. Calendar (drift-aware) and validator
Every configuration goes through `core.time.split.validate_calendar` (history window, burn-in feasibility, label availability,
purge `max(prev + H_eff) <= min(next - g)` at inner-train/inner-val, train/val and val/test, gap placement). All calendars below pass.

| Split | Origins | n |
| --- | --- | --- |
| Train | 1150, 1157, ..., 1220 | 11 |
| Inner-train / inner-val (amendment A1) | 1150 ... 1192 / 1213, 1220 | 7 / 2 |
| Val | 1235, 1242, 1249 | 3 |
| Gap (not used, export deferred) | 1256 | 1 |
| Locked test | 1264, 1271, 1278, 1285, 1292 | 5 |

Why not the M1a calendar (`main_v1`, train 1143-1206, val 1221-1235): retail `view` volume steps up around days 1196-1208 and the
step sits at the old train/val boundary. Decomposition (views only): users with views per day rise 764 -> 2,929 (3.8x),
views per user stay ~600-650 (p50 26 -> 29), distinct viewed items per day 37k -> 78k, subdomain mix is unchanged
(catalog ~90%), and 64% of post-step view rows come from users first seen on or after day 1200. The level persists through
day 1263 (and later). So the drift is a persistent expansion of the browsing population and catalog, not a change in per-user
intensity. With `main_v1` the model would train almost entirely before the step and be scored after it, which penalises arms
that depend on target-domain counts (Q2) and would inflate Q5 - Q2. The drift-aware calendar puts three post-step origins in
train (1206, 1213, 1220) and all val origins after the step. Val uses strict labels (1249 + 14 = 1263 <= 1263.5).
Origin 1150 has 52.7% of the last train origin's eligible users, above the 25% rule, so no origin is dropped.

Sensitivity calendars (all validated): `main_v1`; `B30` (same origins, different burn-in); `B90` and `W90` (train 1178-1220);
`H28` (train 1150-1192, val 1221-1235, test 1264-1278); `g48` (train 1150-1213, val 1235-1242, test unchanged).
Sensitivity runs reuse the tuned hyperparameters of the main calendar.
Drift sensitivity: rank-normalise count features within each origin, applied to every arm alike.

## 5. Cohorts (thresholds from pooled train only)
C-Naive: no event in the target domain in [c-W, c). C-HighIntent: >= p90 of 30-day target clicks among users with any click
(A1 33, B1 8, B2 11), or any 30-day `added_to_cart` (A1) / `like` (B1, B2). C-Aware: the rest.
Train+val prevalence for A1: C-Naive 0.19-0.24%, C-Aware 1.7%, C-HighIntent 4.3-4.5%. C-Naive is >97% of eligible users and 78% of
A1 positives, so most positives have no target-domain history: E1.4 is the most informative analysis after the primary.

## 6. Features and metadata
* Main blocks (F_act, F_tgt, F_src_volume, F_src_semantic) use only event-derived information. `region`, `socdem_cluster`,
  `category`, `subcategory`, `brand_id` carry no snapshot time in the dataset card, so they form **F_static** and are sensitivity only.
  F_act drops region/socdem. Marketplace misses category for 42% of items and offers has no category.
* Reviews: only 3.7% of A1 positives (train+val) have a review in the history window (< 5%), so reviews are dropped from every block.
* Catalog join: unmatched event rows are 4.9e-5 (retail), 0 (marketplace, offers); the hard-failure threshold is 1e-3.
* F_transition and F_emb stay sensitivity. `uhash_v1` defines the S1/S2 subsets.
* Coverage is reported **per source**, never as one pooled number. A1 positives with history in the 60-day window: offers 98.9%,
  marketplace 69.3%. T-ECD mainly measures the direction offers/marketplace -> retail.

## 7. G1a numbers on the closed calendar (val, 3 origins)
| Target | positives per origin | unique positive users | prevalence | embargo/positives |
| --- | --- | --- | --- | --- |
| A1 | 3,069 / 3,532 / 3,486 | 6,576 | 0.22-0.25% | 0.9-1.6% |
| B1 | 6,243 / 6,320 / 5,640 | 11,990 | 0.46-0.48% | 2.0-3.0% |
| B2 | 16,611 / 21,442 / 21,500 | 38,429 | 1.4-1.6% | 1.9-2.1% |

Repeated positives (a user positive at consecutive origins) are 35% of val positive rows; origins are not independent replicates.
Non-overlapping sensitivity origins (strict H = 14): 1264, 1278, 1292.

## 8. Compute
Track Q uses LightGBM on CPU (20 threads) for consistent results across arms. The GPU (RTX 5070 Ti, VRAM cap 15.5 GB) is for
Track M (GRU and sequence models), settled at M2b. M1a/M1b stages peaked at 4.4 GB RSS. The M1c pipeline (`docs/pipeline/m1c_report.md`) peaks at
16.1 GB for the full S3 ladder (negative subsampling w = 0.1; limit 28 GB, no swap); S1 interim -> export takes 4.8 min. Tiers are `uhash_v1 < k`
filters (S1 5, S2 20, S3 100) of all-user tables; features are built per slice of 5 uhash buckets so their memory does not grow with the tier.

## 9. Open items carried to later milestones
Feature storage hash `649ba0f353a1` (M1c, names the feature directories; 181 columns for the widest arm) and registry hash (storage hash + column drops of amendment A5; stored in every manifest), tuning budget and negative-sampling rate (M2b; w = 0.1 is
what S3 needs), MME / delta_min (M3a, from val), replication datasets (M3c).

## 10. Limitations added at M1c
* T-ECD `price` is anonymised (retail [-10, 5.6] with 99% negative values, marketplace [-10, 10]): not an amount of money. Article 1's `value_ref` is an
  order-preserving proxy flagged `monetary = False`; article 2 must use a unit-free value assumption.
* The target's own outcome counts are constant 0 for eligible users (eligibility removes prior outcomes); they stay in the column set for stability.
* F_transition partly repeats volume (`trn__retail_to_retail` = `tgt__n_30d` for A1, rho = 1.0): read E1.6a with this in mind.

## 11. Amendments before tuning (M2b, plan section 18; decided on pipeline stability, not on the sign of Q5 - Q2)
* **A1 - early stopping.** Inner-train 1150-1192, inner-val {1213, 1220} (`validate_calendar`: 1192 + 14 = 1206 <= 1212.5). Tuning trains on 20% of users
  (tier S2, negatives kept with w = 0.1) and scores the objective and the early-stopping checkpoints on **100% of users** (tier S3) of both inner-val
  origins: macro AP over origins weighted by positives. Learning rate fixed at 0.05 inside every study, rounds chosen on a 10-round grid with
  `min_rounds = 50` and patience 50. In the S1 pilot rounds moved from 5-300 to 50-120 between arms.
* **A2 - eligible population by first appearance.** Measured from `first_event` and the event tables only (no outcome; the prior-outcome filter is not
  applied so the definition is the same at every origin): users with `first_ts >= 1196` are 0% of the eligible population at every train, val and gap origin
  and **2.1 / 3.4 / 4.6 / 5.6 / 6.6%** at test origins 1264 / 1271 / 1278 / 1285 / 1292 (`artifacts/m2b/composition_S3.csv`). The test therefore has a new group that
  train and val never contained. M3a pre-registers the test result **stratified by this group** (first_ts < 1196 and >= 1196).
* **A3 - negative subsampling check.** At S2, Q2 and Q5 are refit with w = 1 and w = 0.1 with the tuned parameters; the relative AP difference r = AP_Q5 / AP_Q2 - 1
  should not change materially (result in the M2b report). The subsampling mask is independent of the arm (rng from seed, origin, outcome), so arms train on the
  same rows. Because the mask changes with the seed, the SD over seeds 17 / 23 / 42 already includes the variance due to subsampling.
* **A4 - reading the decomposition.** `act = tgt + sum(src)` exactly, so Q3 (`ntv`) adds no information but adds *representation*: a tree cannot form a difference.
  The gain due to how volume is split across sources is **Q4 - Q3**, not Q4 - Q2; Q3 - Q2 is reported as the representation effect. Q1 -> Q2 is reported next to Q2 -> Q5
  because C-Naive is > 97% of the population, where F_tgt is 0 and Q2 ~ Q1.
* **A5 - F_transition duplicates.** A `trn__*` column is dropped for an outcome when |rho| >= 0.999 with a non-transition column of Q5 on the pooled train rows of S1
  (`features/dedup.py`, result in `configs/experiments/a1/trans_drop.json`, part of the registry hash). Exact equality is too strict: transitions count consecutive
  pairs (events minus runs). Result: `trn__retail_to_retail` for A1, B1 and B2 (rho 0.99997 / 0.99997 / 0.99999). `trn__offers_to_offers` (0.998) and
  `trn__marketplace_to_marketplace` (0.98) stay.
* **A6 - discipline.** MME (+5% relative) and every threshold stay as pre-proposed; the S3 pilot of M1c showed positive point estimates of Q5 - Q2 and nothing was
  changed because of it.
