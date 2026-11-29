# E1.8 replication on Zvuk -> MegaMarket (design, plan sections 21-22)

Question: does the signal question of article 1 repeat on an independent cross-service dataset? Source = Zvuk (music listening), target = MegaMarket
(e-commerce); both Sber services, one user-id space, 2023-01-15 .. 2023-05-14 (T_end = 120 days). Val only until the pre-registration is frozen.

## Hard rule (selection by outcome)
99.93% of MegaMarket users have at least one order, so *being present in MegaMarket reveals the outcome*. Therefore
* population(origin) = Zvuk users active in [c - W, c), first Zvuk event before c - B, with **no MegaMarket event of any type before c**;
* outcome = first MegaMarket order (event code 0) in [t, t + H); `embargo_outcome` = first order in [c, t);
* no feature uses MegaMarket data and nothing uses "is present in MegaMarket"; F_tgt is empty by construction, so the ladder is
  **Q1 (Zvuk volume, recency, frequency) vs Q5 (Q1 + Zvuk listening semantics)**, the counterpart of the C-Naive cohort of T-ECD (where the gain is largest);
* a Zvuk user without any MegaMarket event is treated as "has not bought yet". This holds only if MegaMarket contains every buyer of the shared id space
  (54% of Zvuk users appear in MegaMarket: an indication, not proof). The sensitivity "all Zvuk users not yet ordered" has a selection bias and is not reported as a result.

## Time and calendar
W = 30, B = 30, H = 14, g = 12 h, origins every 7 days, day 0 = 2023-01-15 00:00; `validate_calendar` passes (`sber_v1`):
train 31 / 38 / 45 / 52 / 59, inner-train 31 / 38, inner-val 59, val 74 / 81, test 96 / 103 (59 + 14 = 73 <= 73.5; 81 + 14 = 95 <= 95.5; 103 + 14 = 117 <= 120).
Strict labels only (H_eff = 28 does not fit). The locked-test guard of article 1 applies: the dev index reads MegaMarket days < 96 only and test origins are refused until tag `a1-prereg`.

## Features (Zvuk, window [c - W, c), exact microsecond half-open cut)
* R1 (act): events, sessions and play seconds over 1 / 7 / 30 days, active days, recency, span, events per active day (13 columns).
* R5 = R1 + semantics (39 columns): distinct tracks / artists / clusters (7 and 30 d), repeat ratio, skip share (< 5 s), play mean / median, events per session,
  mean session length, artist entropy, night share, 24 hour-of-day shares. Artist and cluster come from the track table (first artist per track).
* Deviation from article 1: one code path (events cut to the window before the feature runs) with a poison-event canary, no separate raw / optimized pair.

## Gate G-R and fallbacks
G-R: >= 1,000 positives on val and >= 300 per val origin; also >= 5,000 common users with an order (plan 21.1). If not met the replication falls back to MBD-mini
(plan 21.1); that fallback is not built and is reported as a limitation. Protocol: Optuna 50 trials for Q1 and Q5 (inner-val 59, 100% of users), seeds 17 / 23 / 42,
paired user-cluster bootstrap (1,000 replicates) on r = AP_Q5 / AP_Q1 - 1.
License: CC BY-NC-SA 4.0 (Zvuk, MegaMarket), personal non-commercial use; see `DATA_LICENSES.md`. SBOL is not used.
