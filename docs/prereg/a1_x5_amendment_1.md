# Amendment 1 to the X5 pre-registration: retail-brand leakage diagnostic and the P_noretail sensitivity arm

**Status: registered 05/12/2026 (2026-12-05), before any X5 result exists.** Parent: `docs/prereg/a1_x5_payments.md` (tag `a1-x5-prereg`, which is **not edited** except a one-line pointer under its Deviations). This file is frozen by the annotated tag `a1-x5-amend1`, put on the commit that adds it. After the tag only dated entries under "Deviations" may be appended.

**What exists at this point:** no payments file of days >= 1089 has been downloaded, no block P exists on real data, no AP/AUC or any other metric of an X5 model was computed, no val, gap or test origin was read. The X1 GPU queue is running and is not touched. The waiting X5 queue (`scripts/queue_x5.sh`, only polling for `queue_x1.finished`, no stage started) was stopped and is relaunched with the stages below.

## 1. Why

Payments carry a `brand_id`. In the schema probe (7 local days, `docs/dataset_cards/tecd_payments_schema.md`) 12.3% of the non-null-brand payment rows were at brands that also appear in the Small **retail** item catalogue, 4.3% marketplace, 43.7% offers. The Small retail catalogue has only **8 brands** (6 of them also in the offers catalogue), so these 12.3% are a few very large retailers. Two risks, to be settled before any result:

- **A1 (primary, first retail order).** A payment at a retail-catalogue brand just before the origin might be the payment of the very order that forms the label (a prepayment logged before the order event). The 12 h gap g protects against events inside `[origin - g, origin)`, but not against a prepayment earlier than that. If so, the P block would carry label information (leakage) for A1.
- **B2 (offers clickout).** Payments at offers-catalogue brands can be consequences of earlier clickouts (legitimate, but to be read carefully). Descriptive only here.

## 2. Brand -> domain mapping (fixed now)

- **Source:** `data/raw/tecd/dataset/small/<domain>/items.pq`, column `brand_id`, domains retail, marketplace, offers (the Small item catalogues; `brands.pq` is not used, it is not a catalogue of the domains).
- **Rule:** a brand belongs to the set of a domain iff at least one item of that catalogue carries it (null item brand ids are ignored). **The sets are not exclusive**: a brand in several catalogues is a member of each. In particular a brand in the retail catalogue is a **retail brand** even if it is also in offers or marketplace, and P_noretail removes it. A payment with a null `brand_id` is in no set (it is kept by P_noretail).
- **Stored list:** `configs/x5/brand_domains.json` (committed with this amendment; builder and loader `src/csr/modules/adoption/brand_domains.py`), with the sha256 of the three source files and of each list. The sha256 of a list is `sha256(json.dumps(sorted ids))`. The loader refuses a list whose hash differs from the one below.

| Set | brands | sha256 of the list |
| --- | --- | --- |
| retail | **8** | `b1f71b1ceb9792b042664bb4b1d98f36da1eaec17d9f6f575341a75a8950202b` |
| marketplace | 231 | `1c2d2e55fba29a4f27b71da7aa0e815a32c2fde5b0fc4a8261f006558a28a270` |
| offers | 5,683 | `c47e5bbce5544f5672c3f4b65e02caef310b3590131ae9aa4e1dff1f134a3a25` |

Overlaps: retail and marketplace 1, retail and offers 6, marketplace and offers 73. The retail list is `[25989, 37799, 48632, 60434, 65693, 146468, 185133, 240838]`. sha256 of the stored JSON file: `60fd1a37e30fef2882d27bc474044349c1fd9da0d062ee31322a916f0aafeb0e`.

## 3. The leakage diagnostic (train origins only, no model)

**Reads:** the S2 sample tables of A1 and B2 at the **train origins 1150 to 1220 (11 origins)** (columns `user_id`, `y_strict`, `embargo_outcome`; all rows, negatives not subsampled); the first-outcome index of scope `dev` (`first_outcome_dev.parquet`, events of days < 1264 only, so no test label is in it) for the time of each user's first A1 order and first B2 clickout; the Small-user payments of days 1089 to 1233 (the windows of the first train origin up to the horizon of the last one) restricted to the S2 users (uhash < 20) and to brands of the retail or offers set. **Not read:** any val, gap or test origin, any payment of day >= 1234, any feature table, any model, any score.

**Population and the matched control.** A row is a (user, origin); positives are `y_strict = 1`, negatives are all other rows of the same origin (including the rows with an embargo outcome, which stay in the training population as y = 0). For every origin `t`, c = t - 12 h. A positive has its **order time o** (first A1 order, in [t, t + 14 d)). For every negative of the origin a **matched random time point** is drawn from the empirical distribution of the order offsets (o - t) of the positives of the same origin (with replacement, `numpy.random.default_rng([17, origin, k])`, k = 0 for A1 and 1 for B2). "Time point" p is o for a positive and the matched point for a negative.

**Quantities** (for the brand set S: retail for A1, offers for B2; "payment" = a payment with brand in S):

| Id | Definition (share of rows with at least one such payment) |
| --- | --- |
| `c24` (**decision metric**, A1) | ts in [c - 24 h, c): inside the feature window, the last 24 h before origin - g. Same c for positives and negatives, no random point needed |
| `c48` | ts in [c - 48 h, c) |
| `o24`, `o48` | ts in [p - 24 h, p) and [p - 48 h, p) (order-anchored; the part after c is in the embargo interval or outcome window and is not visible to any feature) |
| `o24f`, `o48f` | the same windows restricted to ts < c, i.e. **inside the feature window** |

Also reported: the **distribution of the time gap p - (last payment in S before c, within [c - 60 d, c))** in hours, for the rows that have one (counts, quantiles 5, 25, 50, 75, 95, and the bins [12, 24), [24, 48), [48, 72), [72, 168), [168, 720), >= 720 h), for positives (gap to the first order) and negatives (gap to the matched point). Counts, shares and the **risk ratio RR = share(positives) / share(negatives)** are reported for every quantity, with a **user-cluster bootstrap CI** (CPU, numpy, 1,000 replicates, seed 17, one weight vector per replicate shared by all quantities, percentile 95% CI; users are resampled with all their rows). Compute: polars with 4 threads, `nice -n 19`, `run_guarded` limit 10 GB, no GPU.

## 4. Decision rule (fixed now)

**For A1, if RR(`c24`) >= 3 and the lower bound of its 95% CI >= 2, the primary X5 block becomes P_noretail and the full P is demoted to a sensitivity arm. Otherwise P stays primary and P_noretail is the sensitivity arm.** B2 and the other quantities are descriptive and never change the decision. The rule is applied by code (`python -m csr.modules.adoption.cli_x5 decide`), which writes `artifacts/x5/primary_block.txt` (`P` or `P_noretail`) and `docs/results/x5_leak_diagnostic.md`; the queue commits that report before any feature is built or any model is tuned. Every later X5 command refuses to run unless the report is committed and unchanged, the tag `a1-x5-amend1` exists, and `primary_block.txt` agrees with the committed decision.

**If the diagnostic cannot be computed** (an exception, the payments range or the sample tables incomplete, no positive, share of negatives = 0 so that RR is undefined, or a non-finite RR or lower bound): **P stays primary**, P_noretail is run as the sensitivity arm exactly as below, `decide` writes `primary_block.txt = P` and a report that states "not computed" with the reason, and a dated entry is appended under Deviations of this file (by the commit helper) so that the fallback is on record. The decision is not re-opened after a result is seen.

## 5. The block P_noretail (the registered sensitivity arm, always run)

- **Definition:** block P (`pay_v1`, 59 columns, same names, same windows, same missing rule) computed on the payments **without the rows whose brand is in the retail set** (rows with a null brand are kept). All counts, sums, `n_brands`, `brand_share`, `recency`, `has_pay` and `top_share_30d` therefore refer to the remaining rows. The **top-20 brand list is re-chosen** with the same rule as for P (non-null brands, ts < c of origin 1150, by row count, ties by smaller id) on the payments **without retail-set brands**, stored with its sha256 in `data/processed/a1/payments_topk_noretail.json`. The block is stored as `pay_v1_noretail`, with its own `spec.json` (which records the sha256 of the retail list); the core registry and the P block on disk are unchanged.
- **Arms:** `q5` (shared), `q5p` (Q5 + P) and `q5pn` (Q5 + P_noretail), all XGBoost-GPU. **The primary block is the one decided in section 4; the other block is the sensitivity arm.** Same tuning protocol (Optuna TPE seed 17, 50 trials or 0.5 GPU-h per study, trial 0 = the X4 tuned Q5 configuration, same early stopping), same seeds 17 / 23 / 42, same bootstrap (1,000 paired user-cluster replicates, seed 17, percentile 95% and 90% CI), same final-fit and saved-booster rules, same test discipline (val report committed first, test scored once). Nine studies (3 outcomes x {q5, q5p, q5pn}) and the final fits of q5, q5p, q5pn and the descriptive q2.
- **Statistics:** the Holm family of the primary stays the three outcomes of the **primary block**. The sensitivity arm is **outside that family**: reported with its own CI and its unadjusted bootstrap p, the same classification, and no claim of "payments add value" is made from it. The subgroup "with payments" of each block uses that block's own `has_pay`.
- **Reporting:** the val report and the test report show **both blocks side by side, label which one is primary and why** (the diagnostic numbers: shares, RR and its CI, the decision), and show the sensitivity as sensitivity. If the primary is P_noretail, the claim under test is "payments excluding payments at retail-catalogue brands add value", with the registered rule (r >= +5% and 95% CI lower bound > 0) unchanged.
- **Compute:** the 6 GPU-hour cap of the parent covers the primary and the sensitivity together (worst case of the tuning 9 x 0.5 = 4.5 GPU-h; expected well below). The memory limits of the queue are unchanged.

## 6. What this amendment does not change

The question, contrast, learner, design, calendar, population, labels, MME, Holm over three outcomes, the 59-column definition of P, the day range 1089 to 1291, the leakage rule `[c - W, c)` for features, the test discipline and everything else in `a1_x5_payments.md` stay as registered. No locked artifact is touched (`sha256sum -c docs/prereg/locked_artifacts.sha256`, 6 OK, checked by the queue at the start and the end).

## Deviations
(append dated entries only)
