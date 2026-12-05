# Signal: does behaviour in other services predict a user's first adoption of a target service?

Aiden Nguyen. Article 1 of 3, draft v1 (core v1.0 plus the validation-only learner study X4). Not for publication before v1.1.

## Abstract

We ask whether behaviour in the other services of an ecosystem predicts a user's first adoption of a target service, beyond overall activity and target history. On T-ECD Small (a public three-service benchmark) we use landmarking with a 14-day horizon, an information ladder from heuristics (Q0) to a full tabular model (Q6) scored by tuned LightGBM, and one pre-registered primary contrast: Q2 (activity and target history) against Q5 (Q2 plus source-service volume and semantics). On the locked test (five weekly origins; 13,501 positive user-origin rows for the first retail order) Q5 raises average precision (AP) over Q2 by +10.5% [+6.4%, +15.2%] for the first retail order, with the lower bound above the pre-registered minimal meaningful effect of +5%. For marketplace and offers clickouts the gains are +2.6% [+1.3%, +3.9%] and +2.0% [+1.2%, +2.8%], below that threshold and practically equivalent to no change at that scale. The retail gain sits in users with no retail history (+40.1% [+34.7%, +46.5%]) and in the offers source. It is positive in every calendar tried but undetermined in most smaller sensitivity runs, and it holds for two other learner classes on validation data. A replication on a music-to-marketplace pair is inconclusive. A tuned GRU does not beat the tabular model; we make no general claim about sequence models. All results are predictive associations on one dataset, not causal effects.

## 1 Introduction

An ecosystem (a retailer, a marketplace and an offers service under one login) gives a recommender a view of a user that no single service has. The question is narrow: when a user first appears in a target service, do their actions in the other services help to rank them as a likely adopter?

We study **first adoption** because it is where cross-domain information has the most room (a user with no target history has nothing else to be ranked on) and because the label is clean: a user is at risk until the first qualifying outcome, which is observed once.

Contributions:

1. A pre-registered, leakage-controlled landmarking design with an information ladder, so each information block is measured with the same model and tuning budget.
2. A locked-test estimate of the cross-domain gain with confidence intervals, a minimal meaningful effect (MME) and multiplicity correction, for one primary and two secondary outcomes.
3. A map of which source services carry the signal, which users it helps, and how stable it is across calendars, learners and one replication attempt. Where evidence is thin we say so.
4. A record of what was locked and what deviated (section 6).

The data are observational, so nothing here is a causal effect (a later article in the series is causal).

## 2 Data and design

### 2.1 Data and outcomes

T-ECD Small is a public benchmark of 227 days (days 1082 to 1308 on an undisclosed origin), 3,500,000 users and microsecond timestamps. We use three services: **retail**, **marketplace** and **offers**. Reviews are dropped (too few positives). Price is anonymised and not used as an amount. Region, socio-demographic cluster and item category have no snapshot time in the dataset card and are excluded from the main feature blocks.

| ID | Definition (as registered) | Role |
| --- | --- | --- |
| A1 | first observed retail `order` event | primary |
| B1 | first marketplace `clickout` | secondary, high-intent engagement |
| B2 | first offers `clickout` | secondary, high-intent engagement |

A1 is a *purchase event*, not a verified first purchase: retail orders are item lines spread over minutes to hours, only about a third of order rows have an earlier view, click or cart of the same item, and "first" means first inside the observed window. B1 and B2 are clickouts, an intent signal, and are never pooled with A1.

### 2.2 Landmarking, not person-period survival analysis

The design is **landmarking** (van Houwelingen, 2007). A landmark is an origin *t*. At each origin we take users still at risk, compute features from history before *t*, and ask whether the first outcome happens in the next H = 14 days. The stacked landmark datasets give one prediction problem with a fixed horizon.

This is not a discrete-time survival analysis (DTSA) with person-period rows, and we do not model a per-period hazard. A user contributes one row per origin; origins are 7 days apart and the horizon is 14, so label windows overlap and the same user, often the same positive, appears at several origins (on validation, repeated positives are 35% of positive rows). Origins are not independent replicates, so the bootstrap resamples *users* (section 3.4).

At origin *t* the information cutoff is *c* = *t* − 12 h and history is [*c* − W, *c*) with W = 60 days; the gap [*c*, *t*) is an embargo. A user is eligible if the first event is earlier than *c* − B (burn-in B = 60 days), the user has an event in any of the three services in the window, and no qualifying outcome occurred before *c*. Users whose first outcome falls inside the embargo stay in the risk set with label 0 (E-dep, primary); dropping them (E-retro) is a sensitivity and changes little (embargo outcomes are 1 to 3% of positives).

### 2.3 Calendar and splits

| Split | Origins (day numbers, 7 days apart) |
| --- | --- |
| Train | 1150 to 1220 (11 origins); inner-train 1150 to 1192 |
| Inner-val (tuning, early stopping) | 1213, 1220 |
| Val | 1235, 1242, 1249 |
| Gap | 1256 (not used in this article) |
| Locked test | 1264, 1271, 1278, 1285, 1292 |

A calendar validator checks that labels of one split never reach into the next (for example 1249 + 14 ≤ 1263.5). The calendar is *drift-aware*: retail view volume steps up around days 1196 to 1208 (users with views per day rise from 764 to 2,929 while views per user stay flat), a persistent expansion of the browsing population. Training before the step and scoring after it would penalise models that depend on target counts and could inflate the cross-domain gain, so three post-step origins are in training. The test still holds a group that train and val never saw: users first seen from day 1196, 2.1% of the eligible population at origin 1264 and 6.6% at 1292 (section 4.3).

Evaluation uses all users (tier S3); training uses a 20% user sample (tier S2) with negatives kept at weight 0.1. On the locked test A1 has 7,275,364 (user, origin) rows and 13,501 positive rows, B1 has 7,030,319 and 33,700, and B2 has 5,427,907 and 68,068. Prevalence is low (0.22 to 0.25% for A1 on val), so we report relative changes.

### 2.4 Leakage controls

Features use event timestamps before *c* only. The code refuses test and gap origins until the registration tag exists; tests inject poison events after the cutoff; a calendar validator and a label-window guard run in the pipeline. On validation, raising the embargo from 12 h to 48 h lowers AP for every outcome and arm, as a leak-free pipeline should, and the A1 gain stays (+12.1% at 12 h, +15.7% at 48 h; point values). Training with negative weight 1 instead of 0.1 changes r by less than its seed spread.

### 2.5 Cohorts

Thresholds come from pooled training origins. *Naive* users have no event in the target domain in the 60-day window; *high-intent* users are in the top decile of recent target clicks (or have a cart or like event); *aware* is the rest. The naive cohort is over 97% of eligible users and, on the locked test, holds 10,419 of the 13,501 A1 positives.

## 3 Methods

### 3.1 Information ladder

All rungs after Q0 are LightGBM models with the same protocol; they differ in feature blocks.

| Rung | Information |
| --- | --- |
| Q0 | heuristics: global popularity (the prevalence floor), frequency, recency, target engagement, cohort popularity |
| Q1 | overall activity across the three services |
| Q2 | Q1 plus target-domain history |
| Q3 | Q2 with volume re-represented (activity equals target plus sources exactly: no new information) |
| Q4 | Q2 plus source-domain volume per service |
| Q5 | Q4 plus source-domain semantics: event composition by surface and action, distinct items, conversion ratios, over 1, 7, 30 and 60-day windows |
| Q6 | Q5 plus transition counts between services |

"Semantics" means event-type composition, not item content: Q5 holds no category of the source items. Q0 is reported on validation only.

### 3.2 Learners and tuning

The primary learner is LightGBM (Ke et al., 2017) on CPU, with 50 Optuna trials (Akiba et al., 2019) per outcome and arm; objective and early stopping use the inner-val origins {1213, 1220} over all users; the model is refit on all training origins. Seed 17 is the headline, seeds 23 and 42 are robustness. Robustness learners are CatBoost (Prokhorenkova et al., 2018; same protocol), logistic regression, and, in a validation-only study, TabM (Gorishniy et al., 2025) and XGBoost (Chen and Guestrin, 2016) on GPU. A GRU (Cho et al., 2014) is Track M (section 4.6).

### 3.3 Primary contrast and reading rules

The primary comparison is Q2 to Q5 with the same model and tuning budget: r = AP_Q5 / AP_Q2 − 1, where AP is PR-AUC per (target, origin), macro-averaged with positives as weights. The MME is +5% relative. Each estimate is read by its 95% CI against 0 and against the MME:

| Reading | Condition |
| --- | --- |
| Effect at least MME established | lower bound at least +5% |
| Improvement, point at least MME | lower bound above 0, point at least +5%, lower bound below +5% |
| Improvement below MME | lower bound above 0, point below +5% |
| Practical equivalence | the 90% CI lies inside (−5%, +5%) |
| Negative result | upper bound below 0 |
| Inconclusive | everything else |

A CI that contains 0 is never reported as an effect, and does not mean equivalence either; equivalence is stated only where the 90% CI rule holds.

### 3.4 Inference

The bootstrap is paired and user-clustered: 1,000 replicates resample users and both models are scored on the same resample. Holm correction (Holm, 1979) runs over the three outcomes; with 1,000 replicates the smallest p is 0.001, so a Holm p of 0.003 is a floor, not an estimate. The cohort analysis (K1) has its own Holm family of six (three cohort effects, three interactions). An interaction is a difference of two r values in points, so the MME does not apply and it is read against 0 only.

### 3.5 What was registered

Design, outcomes, MME, calendar, parameters and reading rules were frozen at tag `a1-prereg` before the test was read, and six parameter files were locked by sha256. The test used exactly the models that scored val, retrained identically on CPU: no refit with val origins and no tuning on test. The learner study X4 has its own registration (`a1-x4-prereg`) and an amendment that adds a futility rule. K1 is declared a discovery made on val cohorts, so it does not carry the headline.

## 4 Results

### 4.1 Primary ladder on the locked test

| Outcome | Positives | AP Q2 | AP Q5 | r [95% CI] | Reading |
| --- | --- | --- | --- | --- | --- |
| A1 | 13,501 | 0.02342 | 0.02587 | +10.5% [+6.4%, +15.2%] | effect at least MME established (Holm p 0.003) |
| B1 | 33,700 | 0.02197 | 0.02255 | +2.6% [+1.3%, +3.9%] | improvement below MME; practically equivalent (90% CI [+1.5%, +3.7%]) |
| B2 | 68,068 | 0.03987 | 0.04067 | +2.0% [+1.2%, +2.8%] | improvement below MME; practically equivalent (90% CI [+1.3%, +2.7%]) |

*Table 1. Primary contrast, locked test, tier S3, seed 17.*

**Headline.** For the first retail order, source-service features raise AP over activity and target history by +10.5% [+6.4%, +15.2%], and the lower bound is above the +5% MME. It is the only claim in the primary family that we label an established effect at or above the MME.

![Fig 1](figures/fig1_ladder.png)

*Fig 1. Information ladder. Top: AP per rung on the locked test (point values; the test report has no CI for single rungs and no Q0). Bottom: step contrasts with 95% CI on validation (blue) and the locked-test primary contrast (red).*

Ladder steps carry CIs on val only. Target-domain history (Q1 to Q2) is the large step: A1 +32.3% [+24.8%, +40.4%], B1 +48.2% [+43.1%, +54.6%], B2 +12.1% [+11.0%, +13.2%]. On A1 the cross-domain gain is in the semantic step (Q4 to Q5 +8.8% [+5.8%, +11.6%]); re-representing volume (Q2 to Q3 -0.3% [-2.9%, +2.4%]), splitting volume across sources (Q3 to Q4 -0.7% [-3.7%, +2.3%]) and transition features (Q5 to Q6 -0.6% [-2.6%, +1.4%]) are inconclusive and practically equivalent to 0. For B1 and B2 the semantic step is small (+1.9% [+0.5%, +3.1%] and +1.3% [+0.8%, +1.9%]). On the test, A1 AP is 0.02342 (Q2), 0.02346 (Q3), 0.02325 (Q4), 0.02587 (Q5) and 0.02545 (Q6); the report has no CIs for those contrasts, so this is descriptive. On val the best Q0 heuristic for A1 (0.0130) is well below Q1 (0.0195) and Q5 (0.0278).

### 4.2 Secondary outcomes B1 and B2

B1 and B2 are positive and small: both clear 0 but not the MME, and both meet the practical-equivalence rule. The cross-domain features add a small, detectable amount, not enough to matter at the pre-registered scale; for B1 even that is fragile (section 4.5). They are intent signals, so we do not call them adoption gains.

### 4.3 Cohorts

**Naive users (K1, locked test).** For A1 the naive cohort gains +40.1% [+34.7%, +46.5%] (10,419 positives) and the interaction naive minus non-naive is +36.4 points [+28.3, +44.6], positive. For B1 (+6.5% [-3.2%, +16.6%]) and B2 (+11.8% [-7.5%, +23.8%]) the naive effects are inconclusive and the interactions (+4.0 [-5.4, +14.8], +9.8 [-9.3, +21.8]) are not determined. On val the A1 pattern was the same: naive +31.0% [+22.8%, +37.7%], aware +7.0% [-1.8%, +16.8%], high-intent +1.2% [-4.8%, +7.2%], the last two inconclusive. K1 was a val discovery; the test confirms it for A1 only.

![Fig 2](figures/fig2_cohorts.png)

*Fig 2. Cohort effects. Red: locked test; blue and green: val. No `aware` estimate is reported on the test.*

**Naive Q4 to Q5 comparator.** For comparison with the replication (4.7) we compute Q4 to Q5 (semantics added on top of source volume) inside the naive cohort from stored test predictions: A1 +37.9% [+32.8%, +44.1%] (effect at least MME established), B1 +6.0% [-1.4%, +17.1%] and B2 +12.5% [-0.8%, +24.3%] (both inconclusive). For A1 in that cohort Q5 has AUC 0.791 and AP 5.40 times that of a random ranking.

**New users.** Users first seen from day 1196 are a descriptive stratum: A1 +3.9% [-16.8%, +34.9%] on 285 positives, not determined, against +10.5% [+6.4%, +15.5%] for older users. The group is too small to say whether the gain holds for it.

### 4.4 Which source domains carry the signal

Fig 3 gives the transfer cells on the locked test (add one source to Q2, or leave one out of Q5), Holm-corrected per target.

![Fig 3](figures/fig3_transfer.png)

*Fig 3. Transfer by source domain, locked test. Hatched cells: CI contains 0 or Holm p of 0.05 or more; no direction is claimed.*

For A1, offers carries the gain: adding it gives +7.1% [+3.6%, +11.3%] (Holm p 0.004) and removing it from Q5 costs -6.4% [-9.2%, -3.1%] (0.004). Marketplace points the same way (+3.3% [+0.3%, +6.9%] added, -3.0% [-5.8%, -0.1%] removed) but with Holm p of 0.076 for both, so we claim no direction for it. For B1, adding offers gives +1.6% [+0.5%, +2.7%] (0.008); removing offers (Holm p 0.070) and both retail cells are not claimed. For B2, marketplace is the source: +1.9% [+1.0%, +2.7%] added and -1.8% [-2.5%, -1.1%] removed (0.008); retail adds nothing determined. No cell shows negative transfer. T-ECD thus mainly measures the direction offers and marketplace to retail. Q6 changes AP little against Q5 (A1 0.02545 against 0.02587; B1 0.02252 against 0.02255; B2 0.04074 against 0.04067), a descriptive statement since the report has no CI.

**What the model uses (X2, validation, descriptive).** On a 25% user sample of val, shuffling the offers group lowers A1 AP by 37.2% [-44.0%, -29.4%] for all users and by 70.1% [-76.1%, -61.0%] in the naive cohort; the marketplace group lowers it by 8.0% [-12.5%, -3.1%]. A model-free bridge agrees in direction: naive users who viewed offers items in the last 60 days adopt A1 at a lift of 8.09 [5.76, 12.32] over those who did not. The rank correlation between that bridge and the SHAP ranking is +0.31 (p = 0.167), so agreement of the two is not established. These results explain the model, not behaviour.

**Controls and matched event budget.** Scoring Q5 with the source columns permuted lowers A1 AP by 37.3% [-40.7%, -33.0%] relative to Q5, so the model does use them (Fig 4). At a fixed event budget (val subpopulation with at least N target events and N/2 outside the target), replacing half the target events by source events gives no reliable gain: eight of nine outcome-by-N cells have a CI containing 0 and one (B2, N = 20: +5.3% [+3.0%, +7.7%]) is above 0 and below the MME. B1 point estimates are negative in all three cells (for example -4.6% [-9.5%, +0.3%]) with CIs that contain 0. This is a small subpopulation, not the primary one.

![Fig 4](figures/fig4_controls.png)

*Fig 4. Controls on val. Top: Q5 scored with source columns missing or permuted. Bottom: matched event budget.*

### 4.5 Robustness

**Calendars and refit (E1.7, locked test).** Calendars other than the main one use tier S2 (about 20% of users) and the main-calendar parameters, so A1 has 2,602 to 3,276 positives there rather than 13,501 and intervals are wide.

| Variant (tier) | A1 | B1 | B2 |
| --- | --- | --- | --- |
| main (S3) | +10.5% [+6.4%, +15.2%] | +2.6% [+1.3%, +3.9%] | +2.0% [+1.2%, +2.8%] |
| refit with val origins (S3) | +9.6% [+5.9%, +13.4%] | +1.3% [-0.1%, +2.7%] | +2.4% [+1.6%, +3.1%] |
| main (S2) | +7.9% [-3.1%, +17.9%] | +2.3% [-1.6%, +5.6%] | +3.3% [+1.4%, +5.3%] |
| main_v1 (S2) | +8.3% [-1.7%, +18.3%] | -2.2% [-6.6%, +1.2%] | +3.0% [+1.2%, +5.1%] |
| B30 (S2) | +6.0% [-4.4%, +17.5%] | -0.1% [-3.7%, +3.9%] | +3.0% [+1.1%, +5.2%] |
| B90 (S2) | +5.0% [-5.4%, +14.3%] | -0.4% [-5.4%, +3.9%] | +4.3% [+2.3%, +6.4%] |
| W90 (S2) | +6.0% [-7.3%, +19.1%] | +0.2% [-3.1%, +4.3%] | +3.2% [+1.3%, +5.4%] |
| H28 (S2) | +14.2% [+6.0%, +22.4%] | +3.5% [-0.0%, +6.9%] | +2.9% [+1.3%, +4.5%] |
| g48 (S2) | +7.8% [-3.0%, +19.8%] | +2.8% [-1.2%, +6.5%] | +2.4% [+0.7%, +4.2%] |

*Table 2. Primary contrast under sensitivity calendars and a refit with the val origins, locked test.*

![Fig 5](figures/fig5_robustness.png)

*Fig 5. Robustness of r. Top: calendars and refit on the locked test (red: tier S3; orange: tier S2). Bottom: other learner classes on val (X4), r_L per learner against its own Q2.*

For A1 the sign is positive in every calendar, with points from +5.0% to +14.2%, and the refit with val origins gives +9.6% [+5.9%, +13.4%]. Only the H28 calendar and the two S3 rows have a CI above 0; the other S2 rows, including the main calendar on S2, are inconclusive. The A1 gain is consistent in sign and size, but the sensitivity runs are too small to confirm it alone. B2 stays positive with a CI above 0 in every row and below the MME. **B1 is not stable in sign:** main_v1, B30 and B90 have the opposite sign to the main calendar on S2, all with CIs containing 0, and the refit's lower bound is -0.1%. On val every calendar had the same sign as main, so the flips appeared only on the test.

**Other learners (X4, validation only, GPU).** We trained TabM and XGBoost on Q2 and Q5 with the same protocol and budget and scored them on the val rows used for the locked LightGBM. Two readings are kept apart. r_L = AP_Q5(L) / AP_Q2(L) − 1 asks whether the gain belongs to the data or to LightGBM. c_L = AP_Q5(L) / AP_Q5(LightGBM) − 1 asks whether any learner is a better scorer.

| Outcome | LightGBM (locked), r | TabM, r_L | XGBoost, r_L |
| --- | --- | --- | --- |
| A1 | +7.7% [+3.5%, +11.1%] | +10.1% [+5.6%, +14.1%] | +10.3% [+6.5%, +14.7%] |
| B1 | +2.3% [+0.7%, +3.8%] | -0.3% [-2.1%, +1.3%] | +1.2% [-0.8%, +3.4%] |
| B2 | +1.7% [+1.0%, +2.5%] | +1.2% [+0.5%, +1.9%] | +3.0% [+2.1%, +4.1%] |

*Table 3. X4 reading 1 (r_L), validation, seed 17.*

The A1 gain holds in both classes: +10.1% [+5.6%, +14.1%] (TabM) and +10.3% [+6.5%, +14.7%] (XGBoost), against +7.7% [+3.5%, +11.1%] for the locked LightGBM on the same rows. On A1 the differences from LightGBM (+2.44 and +2.66 points) have CIs containing 0, so no larger gain is claimed; TabM and XGBoost also have a lower Q2 AP (0.02264 and 0.02295 against 0.02583), so a larger r_L does not mean a better scorer. **The B1 gain is not robust across learners:** only LightGBM has a CI above 0. B2 gains are all below the MME.

The ceiling reading is separate (Fig 6). On A1, c_L is -10.4% [-14.4%, -6.2%] for TabM and -9.0% [-12.5%, -5.3%] for XGBoost; no learner reaches the required +6.4% (with a CI lower bound above 0). The registered futility rule ended the study there (branch STOP): RealMLP, TabICLv2 and the XGBoost variants were not run, and LightGBM Q5 remains the scorer for Article 2.

![Fig 6](figures/fig6_ceiling.png)

*Fig 6. Ceiling reading of X4 on val. Dashed line: the +6.4% threshold for "better scorer". Not comparable with Fig 5.*

**Other robustness.** CatBoost on the locked test gives A1 +5.7% [+1.9%, +9.4%] (improvement, point at least MME, lower bound below MME), B1 +2.6% [+1.1%, +3.9%] and B2 +2.2% [+1.4%, +3.1%]: same sign and order of size as LightGBM; we do not claim the two families differ. On val, logistic regression is worse than LightGBM everywhere with CIs excluding 0 (A1 Q5 -10.7% [-14.3%, -6.6%]).

### 4.6 Sequence models (Track M)

Track M asks whether a sequence model adds to the tabular rung Q6. We tuned one GRU over event tokens (vocabulary cell plus age bucket, newest 500 events of the window) under the locked protocol on a 20% user subset of tier S2 and compared it with LightGBM Q6 on the same rows. The gate registered on val (G2d) was not passed: the best arm, a late fusion on A1, gave +5.2% [-1.6%, +12.8%] against a required 6.4%, and the GRU's cross-domain gain had the same sign as LightGBM's. On the locked test (scored once, descriptive) the GRU against Q6 gives A1 -5.5% [-19.5%, +10.1%] (not determined), B1 -6.7% [-12.0%, -1.6%] (below Q6) and B2 -1.7% [-3.8%, +0.7%] (not determined); the cross-fitted hybrid is A1 -0.6% [-8.3%, +8.3%] and the late fusion A1 +7.9% [-2.1%, +17.1%], both not determined.

So the GRU was not shown to beat Q6, and is shown to be worse only for B1. This concerns one GRU, tuned once, on a user subset (A1 tuning hit its cost cap at 27 of 33 trials; the best configurations sit at the edge of the hidden-size grid). **We make no general claim about sequence models.** The larger sequence study (X1) was never run.

### 4.7 Replication on Zvuk and MegaMarket

The replication uses another service pair: Zvuk (music listening) as source and first MegaMarket order as target, with a hard population rule (Zvuk-active users with no MegaMarket event before the cutoff), W = B = 30 days, test origins 96 and 103, and the comparison R1 (Zvuk volume) to R5 (plus listening semantics). The test has 156,793 rows and 3,342 positives. The result is r = +3.9% [-2.7%, +10.6%], p = 0.28: **inconclusive**. The CI contains 0, and the 90% CI [-1.8%, +9.4%] is not inside ±5%, so equivalence is not shown either. The val run of the same design was also inconclusive (+1.2% [-4.0%, +6.9%]). Point values by seed 17, 23 and 42 are +3.9%, +5.5% and +6.6% (descriptive; no CI is reported for seeds 23 and 42).

The replication models are close to random (AUC 0.52 on val), so a relative AP difference between two almost random rankings has little to detect, and data, outcome, windows and population differ from T-ECD. It neither reproduces nor contradicts the A1 naive-cohort step.

## 5 Discussion

**What is claimed.** On T-ECD Small, for the first retail purchase event, other-service features improve a tuned LightGBM that already has activity and target history by +10.5% [+6.4%, +15.2%] AP on a locked, pre-registered test, with the lower bound above the MME. The gain is concentrated in users with no retail history, is carried mainly by the offers source, lies in the composition of source events rather than their volume (val), keeps its sign in every calendar and appears under two other learner classes (val). At a fixed event budget, swapping target events for source events gives no reliable gain, so the signal is not just "more events".

**What is not claimed.** We do not claim that cross-domain behaviour causes adoption or that an intervention would change it. We do not claim generality beyond this dataset: the one replication is inconclusive and near random. We do not claim that B1 or B2 gains matter in practice, that sequence models cannot help, or any direction for the marketplace source on A1.

**B1 is fragile.** The B1 gain is +2.6% [+1.3%, +3.9%] on the test, but its sign flips in three smaller calendars, the val-refit interval touches 0, and two of three learners do not clear 0. We do not interpret it. B1 also differs from A1 in kind: a marketplace clickout is an intent signal, not a purchase. A possible reason A1 differs is that a first purchase has the least target history, so the cross-domain block has the most room; this fits the cohort pattern but was not tested.

**Article 2.** LightGBM Q5 stays the scorer for Article 2 ("Decide"): in the X4 ceiling reading no learner reached it, and the futility rule stopped the other arms.

## 6 Limitations and deferred work

- **One dataset, one primary outcome.** The replication is inconclusive and near random; other datasets (X3, including SBOL) are not done.
- **Unused and deferred holdouts.** Gap origin 1256 is unused: X4 section 8 (a confirmatory origin) is deferred, so X4 is validation-only with no confirmatory holdout. A T-ECD Full user holdout is deferred as well.
- **X1 never ran.** The tuned parameters of the larger sequence study were lost with a worktree, a re-tune was stopped at study 3 of 9, and the rest was skipped by the X4 futility rule. No X1 number exists. X2b (categories as source features) and X3 are not done, and X2 is validation-only.
- **Small sensitivity runs.** Calendars other than the main one use 20% of users with parameters tuned on that sample, so several A1 cells there contain 0. K1 is a val discovery, the new-user stratum has 285 positives, and the matched-budget analysis is a subpopulation.
- **Q0 and single-rung CIs on test** are not in the test report, so Fig 1 shows test AP as points and step CIs from val.
- **Deviations (dated 05/12/2026 in the registration file).** The first test attempt was killed at 26.2 GB of RAM before any metric existed; the core test then ran once, serially. Test runs carry code shas `90717d3` and `9f72a55` instead of the tag commit `1fcde92` (queue scripts only; nothing under `src/`, `configs/` or `docs/prereg/` differs). Some run directories end in `-dirty` (uncommitted changes of unrecorded nature), including the Track M hybrid test run and the validation runs behind the transfer matrix. One replication parameter file was re-derived with a hash equal to the locked one. An untuned GRU run on val preceded the tuned one.
- **Noise and data.** On val the seed standard deviation of the A1 gain is 3.2 points. X4 ensemble weights were chosen on the tuning inner-val. Results are predictive associations on observational data.
- **Figure not made.** The planned Pareto figure (cost against accuracy) is omitted: no committed report has such a comparison across learners.

## 7 Reproducibility

Code, registration files and reports are in the repository. Tags: `a1-prereg` (commit `1fcde92`, frozen design), `a1-x4-prereg` (learner study) and `a1-v1.0` (core results and regression numbers). Data are not redistributed: T-ECD, Zvuk and MegaMarket are CC BY-NC-SA 4.0, used for personal non-commercial research, and derived tables keep the licence. The pipeline is a set of `csr` commands (index, samples, features, run, test-report; the replication has its own) driven by a serial queue; `sha256sum -c docs/prereg/locked_artifacts.sha256` checks the six locked parameter files. `uv run pytest tests/regression` checks the headline numbers against the reports and the figure data against report rows; `docs/articles/01-signal/make_figures.py` regenerates the figures from values copied from the reports. The core test took 1 h 36 min on one machine (Intel Core i7-13700, 20 threads; 40 GB RAM under WSL2; one NVIDIA RTX 5070 Ti for the GRU and X4) with a summed-RSS peak of 28.57 GB. LightGBM and CatBoost ran on CPU; TabM, XGBoost and the GRU on GPU (torch 2.11.0, CUDA 12.8).

## References

- Akiba, T., Sano, S., Yanase, T., Ohta, T., Koyama, M. (2019). Optuna: a next-generation hyperparameter optimization framework. KDD '19.
- Chen, T., Guestrin, C. (2016). XGBoost: a scalable tree boosting system. KDD '16.
- Cho, K., et al. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. EMNLP 2014.
- Gorishniy, Y., Kotelnikov, A., Babenko, A. (2025). TabM: advancing tabular deep learning with parameter-efficient ensembling. ICLR 2025.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics 6(2), 65-70.
- Ke, G., et al. (2017). LightGBM: a highly efficient gradient boosting decision tree. NeurIPS 2017.
- Liakhnovich, et al. (2026). T-ECD. KDD '26, pp. 9382-9391. DOI 10.1145/3770855.3817588.
- Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., Gulin, A. (2018). CatBoost: unbiased boosting with categorical features. NeurIPS 2018.
- Shevchenko, V., et al. (2024). From variability to stability: advancing RecSys benchmarking practices (Zvuk and MegaMarket datasets). KDD '24, arXiv 2402.09766.
- van Houwelingen, H. C. (2007). Dynamic prediction by landmarking in event history analysis. Scandinavian Journal of Statistics 34(1), 70-85.
