# Signal: does behaviour in other services predict a user's first adoption of a target service? Technical report

Aiden Nguyen. Technical report of Article 1 of 4 (the readable portfolio version is `article.md`), draft v1.2 (core v1.0, the validation-only learner study X4, the sequence study X1, the payments study X5 and the long-lookback study X6).

## Abstract

Does behaviour in the other services of an ecosystem predict a user's first adoption of a target service, beyond overall activity and target history? On T-ECD Small (a public three-service benchmark) we use landmarking with a 14-day horizon, an information ladder from heuristics (Q0) to a full tabular model (Q6) scored by tuned LightGBM, and one pre-registered primary contrast: Q2 (activity and target history) against Q5 (Q2 plus source-service volume and semantics). On the locked test (five weekly origins; 13,501 positive user-origin rows for the first retail order) Q5 raises average precision (AP) over Q2 by +10.5% [+6.4%, +15.2%] for the first retail order, with the lower bound above the pre-registered minimal meaningful effect of +5%. For marketplace and offers clickouts the gains are +2.6% [+1.3%, +3.9%] and +2.0% [+1.2%, +2.8%]: positive, with CIs excluding 0, but below the pre-registered minimal meaningful effect and, by the registered rule (90% CI inside ±5%), practically negligible at that scale. The marketplace gain is fragile: its sign flips in three S2 test calendars, the lower bound of its val-refit CI is -0.1%, and under TabM and XGBoost on validation its CI contains 0. The retail gain is concentrated in users with no retail history (+40.1% [+34.7%, +46.5%]) and comes mainly from the offers source. It is positive in every calendar tried but undetermined in most smaller sensitivity runs, and it holds for two other learner classes on validation data. A replication on a music-to-marketplace pair is inconclusive. No sequence or deep tabular model tried (a tuned GRU, SASRec, a larger GRU, TabM, and fusions with LightGBM) reaches the pre-registered value rule against the tabular model, and event order adds little; within SASRec, all-domain sequences beat target-only ones (A1 +34.7% [+25.5%, +41.8%] on the test), so the cross-domain signal is not specific to one representation (a direction check, not comparable in size with the headline). We make no general claim about sequence models. A further extension adds T-ECD payments (brand and anonymised price) as a source block to Q5, with XGBoost on GPU for both arms: on the locked test it raises AP for the first retail order by +6.5% [+2.1%, +11.9%] (Holm p 0.004), which meets the registered rule, but the lower bound is below the minimal meaningful effect and validation was inconclusive (+2.2% [-2.3%, +6.4%]), so we read it as positive but weaker and less stable evidence than the core cross-domain result. A last extension (X6, registered separately) qualifies the first-order result. When both arms also see a long lookback of up to 365 days, the A1 gain on the locked test is +3.8% [-1.0%, +8.8%] (Holm p 0.136), inconclusive by the registered rule; the validation value (+9.1% [+4.7%, +13.6%]) did not replicate. The A1 gain is smaller once the user's own longer retail history is in the baseline: 4.6 points below the gain without the long lookback, though that difference is not determined (interval [-8.9, +0.3]). It stays large for users with no retail history ever (+50.5% [+39.9%, +66.6%]) and is near zero in point value for lapsed users (+3.4% [-2.1%, +9.4%], the interval contains 0). The registered "persists" rule is met for the offers clickout (+5.5% [+4.3%, +6.8%]); the marketplace clickout stays below the minimal meaningful effect (+3.7% [+1.9%, +5.3%]). A label-censoring check supports the core claim: on users with no retail order before day 1082 the core A1 gain is +11.9% [+7.0%, +17.5%] on the test. Reviews add little, brand pseudo-sectors nothing, a receipts block is inconclusive as registered (A1 +3.8% [-0.5%, +7.5%]) with an unexplained positive sensitivity arm (+5.4% [+2.2%, +8.6%]), and the split of the gain between sources is descriptive and unstable between validation and test. All results are predictive associations on one dataset, not causal effects.

## 1 Introduction

An ecosystem (a retailer, a marketplace and an offers service under one login) gives a recommender a view of a user that no single service has. The question is narrow: when a user first appears in a target service, do their actions in the other services help rank them as a likely adopter?

We study **first adoption** because cross-domain information has the most room there (a user with no target history has nothing else to be ranked on) and the label is clean: a user is at risk until the first qualifying outcome, which is observed once.

Contributions: (1) a pre-registered, leakage-controlled landmarking design with an information ladder, so each information block is measured with the same model and tuning budget; (2) a locked-test estimate of the cross-domain gain with confidence intervals, a minimal meaningful effect (MME) and multiplicity correction, for one primary and two secondary outcomes; (3) a map of which source services carry the signal, which users it helps, and how stable it is across calendars, learners and one replication; (4) a record of what was locked and what deviated (section 6); (5) a qualification of the first-order result by a long-lookback extension and a label-censoring audit (section 4.9).

The data are observational, so nothing here is a causal effect.

## 2 Data and design

### 2.1 Data and outcomes

T-ECD Small is a public benchmark of 227 days (days 1082 to 1308 on an undisclosed origin), 3,500,000 users and microsecond timestamps. We use three services: **retail**, **marketplace** and **offers**. Reviews are dropped (too few positives), price is anonymised and not used in the core ladder (the payments extension X5, section 4.8, uses payment prices), and region, socio-demographic cluster and item category have no snapshot time in the dataset card and are excluded.

| ID | Definition (as registered) | Role |
| --- | --- | --- |
| A1 | first observed retail `order` event | primary |
| B1 | first marketplace `clickout` | secondary, high-intent engagement |
| B2 | first offers `clickout` | secondary, high-intent engagement |

A1 is a *purchase event*, not a verified first purchase: retail orders are item lines spread over minutes to hours, only about a third of order rows have an earlier view, click or cart of the same item, and "first" means first inside the observed window. B1 and B2 are clickouts, an intent signal, never pooled with A1.

### 2.2 Landmarking, not person-period survival analysis

The design is **landmarking** (van Houwelingen, 2007). At each origin *t* we take users still at risk, compute features from history before *t*, and ask whether the first outcome happens in the next H = 14 days. The stacked landmark datasets give one prediction problem with a fixed horizon.

This is not a discrete-time survival analysis with person-period rows; we do not model a per-period hazard. Origins are 7 days apart and the horizon is 14, so label windows overlap and the same positive often appears at several origins (on validation, repeated positives are 35% of positive rows). Origins are not independent replicates, so the bootstrap resamples *users* (section 3.4).

At origin *t* the information cutoff is *c* = *t* − 12 h and history is [*c* − W, *c*) with W = 60 days; the gap [*c*, *t*) is an embargo. A user is eligible if the first event is earlier than *c* − B (burn-in B = 60 days), the user has an event in any of the three services in the window, and no qualifying outcome occurred before *c*. Users whose first outcome falls inside the embargo stay in the risk set with label 0 (E-dep, primary); dropping them (E-retro) changes little (they are 1 to 3% of positives).

### 2.3 Calendar and splits

| Split | Origins (day numbers, 7 days apart) |
| --- | --- |
| Train | 1150 to 1220 (11 origins); inner-train 1150 to 1192 |
| Inner-val (tuning, early stopping) | 1213, 1220 |
| Val | 1235, 1242, 1249 |
| Gap | 1256 (not used in this article) |
| Locked test | 1264, 1271, 1278, 1285, 1292 |

A calendar validator checks that labels of one split never reach into the next (for example 1249 + 14 ≤ 1263.5). The calendar is *drift-aware*: retail view volume steps up around days 1196 to 1208 (users with views per day rise from 764 to 2,929 while views per user stay flat). Training before the step and scoring after it could inflate the cross-domain gain, so three post-step origins are in training. The test still holds a group that train and val never saw: users first seen from day 1196 (2.1% of eligible users at origin 1264, 6.6% at 1292; section 4.3).

Evaluation uses all users (tier S3); training uses a 20% user sample (tier S2), negatives at weight 0.1. On the locked test A1 has 7,275,364 (user, origin) rows and 13,501 positive rows, B1 has 7,030,319 and 33,700, and B2 has 5,427,907 and 68,068. Prevalence is low (0.22 to 0.25% for A1 on val), so we report relative changes.

### 2.4 Leakage controls

Features use event timestamps before *c* only. The code refuses test and gap origins until the registration tag exists; tests inject poison events after the cutoff; a calendar validator and a label-window guard run in the pipeline. On validation, raising the embargo from 12 h to 48 h lowers AP for every outcome and arm, as a leak-free pipeline should, and the A1 gain stays (+12.1% and +15.7%; point values). Training with negative weight 1 instead of 0.1 changes r by less than its seed spread.

### 2.5 Cohorts

Thresholds come from pooled training origins. *Naive* users have no event in the target domain in the 60-day window; *high-intent* users are in the top decile of recent target clicks (or have a cart or like event); *aware* is the rest. The naive cohort is over 97% of eligible users and holds 10,419 of the 13,501 A1 positives on the locked test.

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

"Semantics" means event-type composition, not item content. Q0 is reported on validation only.

### 3.2 Learners and tuning

The primary learner is LightGBM (Ke et al., 2017) on CPU, with 50 Optuna trials (Akiba et al., 2019) per outcome and arm; objective and early stopping use the inner-val origins {1213, 1220}; the model is refit on all training origins. Seed 17 is the headline, seeds 23 and 42 are robustness. Robustness learners are CatBoost (Prokhorenkova et al., 2018; same protocol), logistic regression and, in a validation-only study on GPU, TabM (Gorishniy et al., 2025) and XGBoost (Chen and Guestrin, 2016). A GRU (Cho et al., 2014) is Track M and SASRec (Kang and McAuley, 2018) is part of the sequence study X1 (section 4.6).

### 3.3 Primary contrast and reading rules

The primary comparison is Q2 to Q5 with the same model and tuning budget: r = AP_Q5 / AP_Q2 − 1, where AP is PR-AUC per (target, origin), macro-averaged with positives as weights. The MME is +5% relative. Each estimate is read by its 95% CI against 0 and the MME:

| Reading | Condition |
| --- | --- |
| Effect at least MME established | lower bound at least +5% |
| Improvement, point at least MME | lower bound above 0, point at least +5%, lower bound below +5% |
| Improvement below MME | lower bound above 0, point below +5% |
| Practical equivalence | the 90% CI lies inside (−5%, +5%) |
| Negative result | upper bound below 0 |
| Inconclusive | everything else |

A CI that contains 0 is never reported as an effect, and does not mean equivalence; equivalence is stated only where the 90% CI rule holds.

### 3.4 Inference

The bootstrap is paired and user-clustered: 1,000 replicates resample users and both models are scored on the same resample. Holm correction (Holm, 1979) runs over the three outcomes; the smallest possible p is 0.001, so a Holm p of 0.003 is a floor, not an estimate. The cohort analysis (K1) has its own Holm family of six (three cohort effects, three interactions). An interaction is a difference of two r values in points, so the MME does not apply and it is read against 0 only.

### 3.5 What was registered

Design, outcomes, MME, calendar, parameters and reading rules were frozen at tag `a1-prereg` before the test was read, and six parameter files were locked by sha256. The test used the models that scored val, retrained identically on CPU, with no tuning on test. The learner study X4 has its own registration (`a1-x4-prereg`) and an amendment that adds a futility rule; the payments study X5 has `a1-x5-prereg` and an amendment (`a1-x5-amend1`) that registers the leakage check below before any result. K1 is declared a discovery made on val cohorts, so it does not carry the headline.

## 4 Results

### 4.1 Primary ladder on the locked test

| Outcome | Positives | AP Q2 | AP Q5 | r [95% CI] | Reading |
| --- | --- | --- | --- | --- | --- |
| A1 | 13,501 | 0.02342 | 0.02587 | +10.5% [+6.4%, +15.2%] | effect at least MME established (Holm p 0.003) |
| B1 | 33,700 | 0.02197 | 0.02255 | +2.6% [+1.3%, +3.9%] | improvement below MME; practically equivalent (90% CI [+1.5%, +3.7%]) |
| B2 | 68,068 | 0.03987 | 0.04067 | +2.0% [+1.2%, +2.8%] | improvement below MME; practically equivalent (90% CI [+1.3%, +2.7%]) |

*Table 1. Primary contrast, locked test, tier S3, seed 17.*

**Headline.** A1 is the only claim in the primary family that we label an established effect at or above the MME.

![Fig 1](figures/fig1_ladder.png)

*Fig 1. Information ladder. Top: AP per rung on the locked test (point values; the test report has no CI for single rungs and no Q0). Bottom: step contrasts with 95% CI on validation (blue) and the locked-test primary contrast (red).*

Target-domain history (Q1 to Q2) is the large step on val: A1 +32.3% [+24.8%, +40.4%], B1 +48.2% [+43.1%, +54.6%], B2 +12.1% [+11.0%, +13.2%]. On A1 the cross-domain gain is in the semantic step (Q4 to Q5 +8.8% [+5.8%, +11.6%]); re-representing volume (Q2 to Q3 -0.3% [-2.9%, +2.4%]), splitting volume across sources (Q3 to Q4 -0.7% [-3.7%, +2.3%]) and transition features (Q5 to Q6 -0.6% [-2.6%, +1.4%]) are inconclusive against 0 and practically equivalent (90% CI inside ±5%). For B1 and B2 the semantic step is small (+1.9% [+0.5%, +3.1%] and +1.3% [+0.8%, +1.9%]). On the test, A1 AP is 0.02342 (Q2), 0.02346 (Q3), 0.02325 (Q4), 0.02587 (Q5) and 0.02545 (Q6), descriptive since the report has no CIs. On val the best Q0 heuristic for A1 (0.0130) is well below Q1 (0.0195) and Q5 (0.0278).

### 4.2 Secondary outcomes B1 and B2

B1 and B2 are positive with CIs above 0 but below the MME, and both meet the registered practical-equivalence rule (90% CI inside ±5%): small, detectable, practically negligible at the pre-registered scale. For B1 even that is fragile (section 4.5). They are intent signals, so we do not call them adoption gains.

### 4.3 Cohorts

**Naive users (K1, locked test).** For A1 the naive cohort gains +40.1% [+34.7%, +46.5%] (10,419 positives) and the interaction naive minus non-naive is +36.4 points [+28.3, +44.6], positive. For B1 (+6.5% [-3.2%, +16.6%]) and B2 (+11.8% [-7.5%, +23.8%]) the naive effects are inconclusive and the interactions (+4.0 [-5.4, +14.8], +9.8 [-9.3, +21.8]) are not determined. On val the A1 pattern was the same: naive +31.0% [+22.8%, +37.7%], aware +7.0% [-1.8%, +16.8%], high-intent +1.2% [-4.8%, +7.2%], the last two inconclusive. K1 was a val discovery; the test confirms it for A1 only.

![Fig 2](figures/fig2_cohorts.png)

*Fig 2. Cohort effects. Red: locked test; blue and green: val. No `aware` estimate is reported on the test.*

**Naive Q4 to Q5 comparator.** For comparison with the replication (4.7), Q4 to Q5 (semantics on top of source volume) inside the naive cohort, from stored test predictions: A1 +37.9% [+32.8%, +44.1%] (effect at least MME established), B1 +6.0% [-1.4%, +17.1%] and B2 +12.5% [-0.8%, +24.3%] (both inconclusive). For A1 in that cohort Q5 has AUC 0.791 and AP 5.40 times that of a random ranking.

**New users.** Users first seen from day 1196 are a descriptive stratum: A1 +3.9% [-16.8%, +34.9%] on 285 positives, not determined, against +10.5% [+6.4%, +15.5%] for older users. The group is too small to say whether the gain holds there.

### 4.4 Which source domains carry the signal

Fig 3 gives the transfer cells on the locked test (add one source to Q2, or leave one out of Q5), Holm-corrected per target.

![Fig 3](figures/fig3_transfer.png)

*Fig 3. Transfer by source domain, locked test. Hatched cells: CI contains 0 or Holm p of 0.05 or more; no direction is claimed.*

For A1, offers is the main source: adding it gives +7.1% [+3.6%, +11.3%] (Holm p 0.004) and removing it from Q5 costs -6.4% [-9.2%, -3.1%] (0.004). Marketplace points the same way (+3.3% [+0.3%, +6.9%] added, -3.0% [-5.8%, -0.1%] removed) but with Holm p of 0.076 for both, so we claim no direction for it. For B1, adding offers gives +1.6% [+0.5%, +2.7%] (0.008); removing offers (Holm p 0.070) and both retail cells are not claimed. For B2, marketplace is the source: +1.9% [+1.0%, +2.7%] added and -1.8% [-2.5%, -1.1%] removed (0.008); retail adds nothing determined. No cell shows negative transfer. Q6 changes AP little against Q5 (A1 0.02545 against 0.02587; B1 0.02252 against 0.02255; B2 0.04074 against 0.04067), descriptive since the report has no CI.

**What the model uses (X2, validation, descriptive).** On a 25% user sample of val, shuffling the offers group lowers A1 AP by 37.2% [-44.0%, -29.4%] for all users and by 70.1% [-76.1%, -61.0%] in the naive cohort; the marketplace group lowers it by 8.0% [-12.5%, -3.1%]. A model-free bridge agrees in direction: naive users who viewed offers items in the last 60 days adopt A1 at a lift of 8.09 [5.76, 12.32] over those who did not. The rank correlation between that bridge and the SHAP ranking is +0.31 (p = 0.167), so agreement of the two is not established. These results explain the model, not behaviour.

**Controls and matched event budget.** Scoring Q5 with the source columns permuted lowers A1 AP by 37.3% [-40.7%, -33.0%], so the model does use them (Fig 4). At a fixed event budget (val subpopulation with at least N target events and N/2 outside the target), replacing half the target events by source events gives no reliable gain: eight of nine outcome-by-N cells have a CI containing 0 and one (B2, N = 20: +5.3% [+3.0%, +7.7%]) is above 0 and below the MME. B1 point estimates are negative in all three cells (for example -4.6% [-9.5%, +0.3%]), CIs containing 0. This is a small subpopulation.

![Fig 4](figures/fig4_controls.png)

*Fig 4. Controls on val. Top: Q5 scored with source columns missing or permuted. Bottom: matched event budget.*

### 4.5 Robustness

**Calendars and refit (E1.7, locked test).** Calendars other than the main one use tier S2 (about 20% of users) and the main-calendar parameters, so A1 has 2,602 to 3,276 positives rather than 13,501 and intervals are wide.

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

For A1 the sign is positive in every calendar, with points from +5.0% to +14.2%. Only the H28 calendar and the two S3 rows (main and refit) have a CI above 0; the other S2 rows, including the main calendar on S2, are inconclusive. The sensitivity runs are too small to confirm the A1 gain alone. B2 stays positive with a CI above 0 in every row and below the MME. **B1 is not stable in sign:** main_v1, B30 and B90 have the opposite sign to the main calendar on S2, all with CIs containing 0, and the refit's lower bound is -0.1%. On val every calendar had the same sign as main, so the flips appeared only on the test.

**Other learners (X4, validation only, GPU).** We trained TabM and XGBoost on Q2 and Q5 with the same protocol and budget and scored them on the val rows of the locked LightGBM. Two readings are kept apart. r_L = AP_Q5(L) / AP_Q2(L) − 1 asks whether the gain belongs to the data or to LightGBM. c_L = AP_Q5(L) / AP_Q5(LightGBM) − 1 asks whether any learner is a better scorer.

| Outcome | LightGBM (locked), r | TabM, r_L | XGBoost, r_L |
| --- | --- | --- | --- |
| A1 | +7.7% [+3.5%, +11.1%] | +10.1% [+5.6%, +14.1%] | +10.3% [+6.5%, +14.7%] |
| B1 | +2.3% [+0.7%, +3.8%] | -0.3% [-2.1%, +1.3%] | +1.2% [-0.8%, +3.4%] |
| B2 | +1.7% [+1.0%, +2.5%] | +1.2% [+0.5%, +1.9%] | +3.0% [+2.1%, +4.1%] |

*Table 3. X4 reading 1 (r_L), validation, seed 17.*

The A1 gain holds in both classes (Table 3). The differences from LightGBM (+2.44 and +2.66 points) have CIs containing 0, so no larger gain is claimed; TabM and XGBoost also have a lower Q2 AP (0.02264 and 0.02295 against 0.02583), so a larger r_L does not mean a better scorer. **The B1 gain is not robust across learners:** only LightGBM has a CI above 0. B2 gains are all below the MME.

The ceiling reading is separate (Fig 6). On A1, c_L is -10.4% [-14.4%, -6.2%] for TabM and -9.0% [-12.5%, -5.3%] for XGBoost; no learner reaches the required +6.4% (with a CI lower bound above 0). The registered futility rule ended the study there (branch STOP): RealMLP, TabICLv2 and the XGBoost variants were not run, and LightGBM Q5 stays the scorer for Article 2.

![Fig 6](figures/fig6_ceiling.png)

*Fig 6. Ceiling reading of X4 on val. Dashed line: the +6.4% threshold for "better scorer". Not comparable with Fig 5.*

**Other robustness.** CatBoost on the locked test gives A1 +5.7% [+1.9%, +9.4%] (improvement, point at least MME, lower bound below MME), B1 +2.6% [+1.1%, +3.9%] and B2 +2.2% [+1.4%, +3.1%]: same sign and order of size as LightGBM; no difference between the families is claimed. On val, logistic regression is worse than LightGBM everywhere with CIs excluding 0 (A1 Q5 -10.7% [-14.3%, -6.6%]).

### 4.6 Sequence models (Track M and X1)

Track M asks whether a sequence model adds to Q6. We tuned one GRU over event tokens (vocabulary cell plus age bucket, newest 500 events of the window) under the locked protocol on a 20% user subset of tier S2 and compared it with LightGBM Q6 on the same rows. The gate registered on val (G2d) was not passed: the best arm, a late fusion on A1, gave +5.2% [-1.6%, +12.8%] against a required 6.4%, and the GRU's cross-domain gain had the same sign as LightGBM's. On the locked test (scored once, descriptive) the GRU against Q6 gives A1 -5.5% [-19.5%, +10.1%] (not determined), B1 -6.7% [-12.0%, -1.6%] (below Q6) and B2 -1.7% [-3.8%, +0.7%] (not determined); the cross-fitted hybrid is A1 -0.6% [-8.3%, +8.3%] and the late fusion A1 +7.9% [-2.1%, +17.1%], both not determined.

The GRU was not shown to beat Q6 and is shown worse only for B1. This concerns one GRU, tuned once, on a user subset (A1 tuning hit its cost cap at 27 of 33 trials; the best configurations sit at the edge of the hidden-size grid). **We make no general claim about sequence models.** X1 is the larger study that Track M called for.

**X1: more models, trained on tier S2.** X1 trains SASRec (a causal transformer over the same event tokens, each of 3 outcomes tuned separately), TabM on the Q6 features, an untuned larger GRU (GRU-L, a capacity check), a feature-level hybrid (XGBoost-GPU Q6 plus the SASRec representation, read against XGBoost-GPU Q6) and a late fusion with LightGBM Q6, and scores them on the locked test rows of the core run. The registered rule is that an arm has value if r against LightGBM Q6 is at least +6.4% and the lower bound of the CI is above 0 (Holm over 11 comparisons). **No arm reaches it on any outcome, on val or on test, and every sequence or tabular arm is below LightGBM Q6** (Table 4). The late fusion is the closest on A1 and its CI on the test just contains 0 (on val -3.8% [-6.2%, -1.2%]); the hybrid is not determined against its own XGBoost-GPU base, which is itself -12.2% [-16.2%, -8.5%] against LightGBM Q6. Seed replicates (SASRec A1 AP 0.019 to 0.020, TabM 0.0226 to 0.0234, against 0.02545 for Q6) do not change the picture. LightGBM Q5 stays the scorer handed to Article 2.

| Arm (r against) | A1 | B1 | B2 |
| --- | --- | --- | --- |
| SASRec, all domains (LightGBM Q6) | -25.1% [-29.5%, -20.7%] | -12.9% [-14.9%, -11.0%] | -6.6% [-7.6%, -5.7%] |
| TabM on Q6 (LightGBM Q6) | -8.6% [-12.9%, -3.8%] | -8.7% [-10.9%, -6.8%] | -1.3% [-2.0%, -0.4%] |
| GRU-L (LightGBM Q6) | -26.9% [-31.0%, -22.7%] | -15.6% [-17.9%, -13.5%] | -5.2% [-6.2%, -4.3%] |
| Late fusion with Q6 (LightGBM Q6) | -3.4% [-6.3%, +0.1%] | not run | not run |
| Hybrid (XGBoost-GPU Q6) | +2.0% [-0.2%, +4.4%] | not run | not run |

*Table 4. X1 against the reference, locked test, tier S3, seed 17. Values are r = AP_arm / AP_reference - 1; no row meets the value rule.*

**The cross-domain signal survives a change of representation.** The same SASRec was trained on target-domain events only and on events of all three services (each with its own tuning). On the test the all-domain model is above the target-only one: A1 +34.7% [+25.5%, +41.8%], B1 +16.2% [+13.3%, +19.1%] and B2 +11.8% [+10.2%, +13.5%], all CIs above 0 (val +43.6% [+33.6%, +53.4%], +6.8% [+3.3%, +10.2%] and +10.7% [+9.2%, +12.3%]). In the naive cohort the A1 contrast is +354.0% [+331.4%, +394.4%]. These sizes are **not comparable** with the LightGBM contrast Q2 to Q5 (+10.5% on A1): a target-only sequence is almost empty for users with no target history, while Q2 already contains total activity, so the two contrasts start from different baselines. They are a direction and robustness result (the gain has the same sign under another representation and learner family), not a larger effect.

**Event order adds little.** Shuffling the order of the events in the window, with the same tokens and a separate tuning, gives nearly the same AP as the ordered model: shuffled to ordered is A1 -1.7% [-6.0%, +2.5%] on the test (not determined), B1 +3.6% [+2.1%, +5.4%] and B2 +1.2% [+0.3%, +2.2%]. The two B differences have CIs above 0 on the test but are below the MME of 5% and are absent on val (B1 -0.4% [-2.3%, +1.7%], B2 +0.0% [-0.8%, +0.9%]). In this setup the signal is carried mostly by which domains and actions occur (a bag of events), not by their order.

**What X1 does not show.** SASRec was tuned with about 9 trials per study (the cost rule; the GPU budget cap was hit in 3 of the 9 studies) against 50 for LightGBM, XGBoost and TabM; GRU-L was not tuned; the hybrid uses XGBoost-GPU rather than LightGBM (a substitution registered on 05/12/2026); the fusion weight was chosen on inner-val with an XGBoost-GPU proxy, because no LightGBM Q6 fit exists on those origins; and the tokens carry no amounts or prices, unlike richer event representations. The claim is therefore that these sequence models, in this setup, did not beat LightGBM, not a statement about sequence models in general. Calibration is not studied here (the large calibration error of the fusion only reflects that standardised logits are not probabilities).

### 4.7 Replication on Zvuk and MegaMarket

The replication uses Zvuk (music listening) as source and first MegaMarket order as target, for Zvuk-active users with no MegaMarket event before the cutoff, W = B = 30 days, test origins 96 and 103, and the comparison R1 (Zvuk volume) to R5 (plus listening semantics). The test has 156,793 rows and 3,342 positives. The result is r = +3.9% [-2.7%, +10.6%], p = 0.28: **inconclusive**. The CI contains 0, and the 90% CI [-1.8%, +9.4%] is not inside ±5%, so equivalence is not shown either. The val run of the same design was also inconclusive (+1.2% [-4.0%, +6.9%]). Point values by seed 17, 23 and 42 are +3.9%, +5.5% and +6.6% (descriptive; no CI is reported for seeds 23 and 42).

The replication models are close to random (AUC 0.52 on val), so a relative AP difference between two almost random rankings has little to detect, and data, outcome, windows and population differ from T-ECD. It neither reproduces nor contradicts the A1 result.

### 4.8 Payments as a source block (X5)

X5 asks whether payments add to Q5. T-ECD Small has no payments, but its users are a subset of the users of T-ECD Full with the same ids, so we use the Full payment events of Small users (days 1089 to 1291, filtered). A payment row has a user, a time, an anonymised price and a brand id, with no type, MCC or category. The new source block P has 59 columns (counts, sums, recency and brand concentration over 7, 30 and 60 days, windows ending at the cutoff *c*). Both arms, Q5 and Q5 + P, are XGBoost on GPU with the same tuning protocol (50 trials, trial 0 the X4 Q5 configuration), seeds 17, 23, 42; r = AP(Q5 + P) / AP(Q5) − 1 on the same S3 rows, 1,000 paired user-cluster replicates, Holm over the three outcomes; "payments add value" needs r ≥ +5% and a lower bound above 0. The boosters that scored val scored the test, once. The test is the confirmatory read and val supports it.

**Leakage check, registered before any result.** A payment at a retail-catalogue brand just before an order could be the payment of the order itself. On train origins only, with no model, the share of A1 positives with a retail-brand payment in the 24 h before the cutoff is 24.54% against 15.99% for negatives, a risk ratio of 1.53 [1.46, 1.60]. This is below the registered switch rule (ratio at least 3 with lower bound at least 2), so P stayed the primary block and P_noretail (retail-brand payments removed) is a sensitivity arm. Only 22 of 7,085 positives had a retail-brand payment in the 24 h before the order that was also before the cutoff.

| Outcome | AP Q5 | AP Q5 + P | Test r [95% CI] | Val r [95% CI] |
| --- | --- | --- | --- | --- |
| A1 | 0.02142 | 0.02282 | +6.5% [+2.1%, +11.9%] | +2.2% [-2.3%, +6.4%] |
| B1 | 0.02127 | 0.02056 | -3.3% [-5.0%, -1.7%] | -2.0% [-4.0%, +0.3%] |
| B2 | 0.03955 | 0.04083 | +3.2% [+2.5%, +4.0%] | +2.1% [+1.4%, +2.8%] |

*Table 5. X5, Q5 to Q5 + P (XGBoost-GPU), seed 17. AP values are test values from XGBoost and differ from the LightGBM values of Table 1; compare the relative change within this table. A1 is primary.*

**A1.** On the test the A1 result is +6.5% [+2.1%, +11.9%] (Holm p 0.004). It meets the registered rule (r at least +5%, lower bound above 0), with the lower bound below the MME, and by seed the point values are +4.6% (seed 23) and +7.7% (seed 42). Validation did not show it (+2.2% [-2.3%, +6.4%], inconclusive). The evidence for A1 is therefore positive but weaker and less stable than the core cross-domain result (+10.5% [+6.4%, +15.2%], lower bound above the MME). **B1** is negative, -3.3% [-5.0%, -1.7%], and practically equivalent (90% CI inside ±5%); **B2** is +3.2% [+2.5%, +4.0%], below the MME and practically equivalent.

**Sensitivity arm P_noretail (descriptive; no claim is made from it).** Without retail-brand payments the A1 result is +8.6% [+4.2%, +12.7%] on the test and +5.5% [+1.2%, +9.5%] on val, and B1 is about 0 (+0.8% on both). Removing retail-brand payments does not shrink the A1 gain, which fits the leakage check: the gain is not carried by retail-brand payments just before the order. It is not promoted to the primary result.

**Naive users (descriptive).** In the naive cohort, users with no target-domain event in the window, the A1 point value is +10.3% [+4.3%, +15.8%] on the test (+10.3% on val) and for B2 +28.5% [+15.5%, +37.7%] (+28.5% on val); B1 is inconclusive (-1.8% [-9.4%, +5.3%]). The payment gain is largest where the user has no target history (A1 and B2), in line with the core finding; the sizes are not comparable with the core contrast, which starts from Q2.

**What X5 does not show.** The learner is XGBoost-GPU, not the LightGBM of the core, so X5 is an extension read against its own Q5 and does not change the core claim; "LightGBM Q5 stays the scorer handed to Article 2". The payment schema is poor (anonymised price, brand id, no type or category), and it is still one dataset. The result is a predictive association, not a causal one.

### 4.9 Long lookback, label audit, reviews, receipts, pseudo-sectors and a source lattice (X6)

X6 was registered on 10 December 2026 (`docs/prereg/a1_x6_signal_ext.md`, tag `a1-x6-prereg`) before any X6 result existed. It cannot change the primary comparison or any claim of the core or of X5. Every arm is XGBoost on GPU with the X4 and X5 tuning protocol (Optuna TPE, 50 trials or 0.5 GPU-hours per study, trial 0 the X4 or X5 tuned configuration), seeds 17, 23 and 42 (17 is the headline), 1,000 paired user-cluster replicates on GPU, MME +5%. E1 is the only confirmatory family (Holm over A1, B1, B2); E0, E2, E3, E4 and every subgroup and difference are descriptive, and no claim is stated from an interval that contains 0. The val boosters scored the test once; the reused X5 `q5` and `q5p` arms are the saved boosters and predictions (the identity checks passed). The test is the confirmatory read for E1, the val result is the design check, and no futility rule gates the test.

**Blocks.** V (reviews in the 60-day window, 29 columns; brand-level ratings, no item and no category), L (long lookback outside the 60-day window, 50 columns: 60 to 180 and 180 to 365 days before the cutoff for retail, marketplace and reviews, 60 to 120 days for offers), R (receipts in the 60-day window, 55 columns) and R_nocat (26 columns: rows matched to either catalogue removed), S (payments by 32 clusters of brand-embedding space, 65 columns). All use events before the cutoff only, and the coverage of every window at the first train origin was checked on the files.

**E0, the label audit (no model).** The core first-event index starts at day 1082 and has no history before it, so a user whose first target event came earlier is counted as a first adopter. With the history files (retail from day 730, marketplace from 516, offers from 1022, reviews from 0), on the test: A1 returning users hold 1.93% of the rows and 14.72% of the positives (1,988 of 13,501), with a positive rate of 1.42% against 0.16% for true-first users; B1 2.48% of rows and 8.04% of positives (rate 1.56% against 0.45%); B2 6.27% and 15.17% (rate 3.03% against 1.13%; the B2 audit is weak, because the offers history is 60 days). On validation the A1 returning share of positives is 18.38% and on train 26.55%. The naive cohort of A1 on the test is 95.28% never (rate 0.11%, 7,710 positives) and 4.72% lapsed (rate 0.81%, 2,709 positives). For 65.93% of the users counted in the audit (1,527,242 of 2,316,470) the first event in the full history is earlier than the first event in the Small files.

**E1, long lookback (PRIMARY).** Q2L = Q2 + L(target); Q5L = Q5 + V + L(target) + L(sources); r_L = AP(Q5L) / AP(Q2L) − 1. The signal persists only if r_L is at least +5% and the lower bound of the 95% CI is above 0.

| Outcome | AP Q2L | AP Q5L | Test r_L [95% CI] | 90% CI | p Holm | Reading | Persists |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 (headline) | 0.02292 | 0.02378 | +3.8% [-1.0%, +8.8%] | [-0.3%, +8.0%] | 0.136 | inconclusive | no |
| B1 | 0.02130 | 0.02208 | +3.7% [+1.9%, +5.3%] | [+2.2%, +5.0%] | 0.003 | improvement below MME | no |
| B2 | 0.03833 | 0.04045 | +5.5% [+4.3%, +6.8%] | [+4.4%, +6.6%] | 0.003 | improvement, point at least MME (lower bound below MME) | yes |

*Table 6. X6 E1, test, seed 17 (XGBoost-GPU; AP values differ from the LightGBM values of Table 1).*

| Outcome | AP Q2L | AP Q5L | Val r_L [95% CI] | 90% CI | p Holm | Reading | Persists |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 (headline) | 0.02728 | 0.02977 | +9.1% [+4.7%, +13.6%] | [+5.6%, +12.7%] | 0.003 | improvement, point at least MME (lower bound below MME) | yes |
| B1 | 0.02056 | 0.02106 | +2.4% [+0.3%, +4.6%] | [+0.6%, +4.3%] | 0.018 | improvement below MME | no |
| B2 | 0.05627 | 0.05977 | +6.2% [+5.0%, +7.4%] | [+5.2%, +7.2%] | 0.003 | effect at least MME established | yes |

*Table 7. X6 E1, validation, seed 17.*

The A1 value that met the persists rule on validation (+9.1% [+4.7%, +13.6%]) did not replicate on the test (+3.8% [-1.0%, +8.8%], Holm p 0.136, inconclusive), and the test carries the claim. B2 meets the persists rule on the test (+5.5% [+4.3%, +6.8%]) with a lower bound below the MME. B1 is an improvement below the MME on both splits.

**E1 secondary (test, descriptive, outside Holm).**

| Outcome | r_short = AP(Q5) / AP(Q2) − 1 | r_L − r_short (points) | r_L naive | r_L never | r_L lapsed | r_L true-first |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | +8.4% [+2.5%, +13.4%] | -4.6 [-8.9, +0.3] | +17.9% [+14.1%, +22.4%] | +50.5% [+39.9%, +66.6%] | +3.4% [-2.1%, +9.4%] | +6.3% [+0.7%, +12.7%] |
| B1 | +2.4% [+0.8%, +4.0%] | +1.2 [-0.7, +3.0] | +23.5% [+16.5%, +33.2%] | +21.7% [+8.1%, +37.9%] | +19.5% [+9.5%, +36.3%] | +3.7% [+1.8%, +5.4%] |
| B2 | +2.8% [+1.8%, +3.8%] | +2.7 [+1.6, +3.9] | +21.6% [+12.1%, +34.8%] | +58.9% [+4.4%, +122.2%] | +21.7% [+11.9%, +35.6%] | +4.8% [+3.4%, +6.1%] |

*Table 8. X6 E1 secondary, test. r_short is computed with XGBoost under the same protocol (Q2 tuned in X6, Q5 reused from X5), so it differs from the core LightGBM gain.*

The A1 gain is smaller once the user's own longer retail history is in the baseline: 4.6 points below the gain without the long lookback, though that difference is not determined (interval [-8.9, +0.3]). The A1 gain stays large for users with no retail history ever (never, +50.5% [+39.9%, +66.6%]) and is near zero in point value for lapsed users (+3.4% [-2.1%, +9.4%], the interval contains 0). Non-stationarity of L (same bootstrap, no extra fits): AP(Q2L) against AP(Q2) is +16.0% [+11.0%, +20.8%] for A1, +2.6% [+0.5%, +4.6%] for B1 and -0.4% [-1.3%, +0.6%] for B2; AP(Q5L) against AP(Q5) is +11.0% [+6.7%, +15.3%], +3.8% [+2.0%, +5.7%] and +2.3% [+1.4%, +3.1%]. For A1 the long windows add more to the arm without sources; the baseline is stronger with them and the cross-service increment smaller, an association with no mechanism tested. The registration noted that the long windows are denser at later origins (among the S3 origins, retail rows in the 60 to 180-day window go from 50,954,826 at origin 1235 to 91,213,332 at origin 1292; the raw counts were not normalised); whether this explains the validation-test gap was not tested. Share of the total gain of the Q5L booster by unit (seed 17): for A1 base 50.8%, U1 9.6%, U2 38.2%, U3 (V and reviews L) 1.4%; for B1 base 83.9% and U3 1.4%; for B2 base 82.1% and U3 2.7%.

**E0b, do left-censored labels explain the core gain?** A descriptive re-analysis of the saved core LightGBM predictions (val run `20261129-140148_a1-ladder-s3_96808d5`, test run `20261203-144104_a1-ladder-s3_90717d3`), with returning users removed from both arms. It trains no model, and the test was read before, so it is not new test evidence; it is read by the interval against 0 only.

| Outcome | Core r, all | True-first | Naive, true-first | Never | Lapsed |
| --- | --- | --- | --- | --- | --- |
| A1 | +10.5% [+6.4%, +15.2%] | +11.9% [+7.0%, +17.5%] | +42.4% [+36.2%, +49.3%] | +44.5% [+38.0%, +52.5%] | +17.7% [+6.7%, +30.3%] |
| B1 | +2.6% [+1.3%, +3.9%] | +2.7% [+1.2%, +4.1%] | +7.3% [-2.5%, +18.9%] | +3.0% [-10.6%, +15.2%] | +16.6% [-7.8%, +49.6%] |
| B2 | +2.0% [+1.2%, +2.8%] | +2.1% [+1.1%, +3.0%] | +12.5% [-7.4%, +24.7%] | -5.9% [-26.4%, +76.8%] | +3.1% [-13.7%, +13.7%] |

*Table 9. E0b, locked test: the core Q2 to Q5 gain by population (LightGBM, saved predictions).*

On the test the A1 gain is +11.9% [+7.0%, +17.5%] for true-first users against +10.5% [+6.4%, +15.2%] for all, so left-censored labels do not explain the core gain. On validation: +8.3% [+3.9%, +12.3%] against +7.7% [+3.9%, +10.9%]. Never minus lapsed for A1 on the test is +26.8 points [+12.5, +40.4].

**E2, receipts (descriptive).** Receipts are item lines (transaction, approximate item id, price, count) for days 1089 to 1291; r_R = AP(Q5 + P + R*) / AP(Q5 + P) − 1, p unadjusted, no "adds value" claim. Leakage diagnostic, registered and committed before any receipts feature (train origins 1150 to 1220, tier S2, no model): 24.77% of the A1 positives against 12.34% of the negatives had a catalogue-matched receipt in the 24 h before the cutoff, a risk ratio of 2.01 [1.92, 2.09], below the switch rule (at least 3 with lower bound at least 2), so R is primary and R_nocat the sensitivity arm.

| Outcome | R (primary), test | R_nocat (sensitivity), test | R (primary), val | R_nocat (sensitivity), val |
| --- | --- | --- | --- | --- |
| A1 | +3.8% [-0.5%, +7.5%] | +5.4% [+2.2%, +8.6%] | +1.8% [-1.2%, +5.3%] | +5.0% [+2.4%, +7.7%] |
| B1 | -0.2% [-1.8%, +1.2%] | +2.5% [+0.9%, +4.1%] | +0.6% [-1.4%, +3.1%] | +0.7% [-1.3%, +2.6%] |
| B2 | +0.4% [-0.3%, +0.9%] | +0.6% [-0.0%, +1.2%] | +0.8% [+0.2%, +1.4%] | +1.0% [+0.4%, +1.6%] |

*Table 10. X6 E2, receipts on top of Q5 + P (XGBoost-GPU), seed 17.*

For A1 the primary block is inconclusive on both splits, and the sensitivity arm is positive on both. The pattern is unexplained and descriptive. One hypothesis, not tested: receipt rows matched to the catalogue overlap with the retail target history already in L, so the remaining rows carry the non-redundant part. Subgroups (test, A1): 88.3% of rows have a receipt in the window; r_R is +9.1% [+4.2%, +14.5%] in the naive cohort and +3.9% [-0.4%, +7.7%] with a receipt.

**E3, pseudo-sectors (descriptive).** K = 32 spherical k-means clusters of the brand embeddings (seed 17, no label, assignment stored with its hash), payment counts and sums per cluster in the 30-day window added to Q5 + P: test r_S is +0.2% [-2.3%, +2.2%] for A1, -0.4% [-2.0%, +1.0%] for B1 and -0.6% [-1.2%, -0.1%] for B2; validation -1.8% [-3.5%, +0.4%], -1.6% [-3.6%, +0.4%] and +0.3% [-0.1%, +0.8%]. No gain. Reviews add little: their Shapley share on the test is 7.6% for A1, -2.1% for B1 and -4.3% for B2 (slightly negative).

**E4, source lattice (descriptive).** Five units on top of the base Q2L (U1 and U2 the other two services with their long windows, U3 reviews, U4 payments, U5 receipts; for A1 U1 is marketplace and U2 offers, for B1 retail and offers, for B2 retail and marketplace), 32 subsets by 3 outcomes, exact Shapley values of macro AP, seed 17, the tuned configuration of the top model, conditional on the shared activity block, full bootstrap mode, nothing selected.

| Outcome | Split | U1 | U2 | U3 | U4 | U5 |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | test | 9.0% | 10.0% | 7.6% | 32.2% | 41.3% |
| A1 | val | 16.7% | 32.5% | 5.5% | 13.9% | 31.4% |
| B1 | test | 9.8% | 23.3% | -2.1% | 29.5% | 39.4% |
| B1 | val | 57.4% | -38.6% | 7.2% | 27.3% | 46.7% |
| B2 | test | 73.6% | 0.6% | -4.3% | 10.2% | 19.9% |
| B2 | val | 63.0% | 8.5% | -5.5% | 12.3% | 21.8% |

*Table 11. X6 E4, share of the total AP difference between the full set and the base, by unit.*

For A1 on the test, receipts 41%, payments 32%, offers 10%, marketplace 9% and reviews 8%. On the test, payments and receipts are the most redundant pair for A1 (Shapley interaction index -0.000915, the lowest of ten pairs); on validation the lowest pair is offers with receipts (-0.000709), then payments with receipts (-0.000579). The attribution is not stable between validation and test: the A1 offers share goes from 32.5% to 10.0%, and for B1 the first two shares change a lot. The B1 shares have wide intervals; read them as descriptive only.

**Seeds.** Seeds 23 and 42 are robustness only. A1 AP by seed on the test: Q2L 0.02292 (17), 0.02102 (23), 0.02035 (42); Q5L 0.02378, 0.02415, 0.02353; Q2 0.01976, 0.02028, 0.01930; Q5 0.02142, 0.02157, 0.02159. Across seeds the baseline AP ranges from 0.02035 to 0.02292, a spread wider than the +5% MME. The headline stays seed 17 and is inconclusive; no other r_L is computed from the other seeds.

**Cost and deviation.** GPU-hours for tuning and fits: 1.28 (cap 15). The longest stages were the receipts feature build for the test (440.6 s), the lattice (1,788.8 s on val, 1,817.6 s on the test) and the test report (1,402.4 s); each timed stage ran alone. One deviation is dated 12 December 2026: the E0b stage crashed on a reader mismatch of `configs/x6/core_runs.json` and was fixed after the queue with no analysis change (it also ran once at 28 GB after a 12 GB memory-guard kill, the registered retry rule); all previously reported numbers were unchanged by diff.

**What X6 does not show.** The learner is XGBoost-GPU, not the core LightGBM, so X6 is read against its own arms and does not change the core claim; LightGBM Q5 stays the scorer handed to Article 2. The A1 long-lookback result is inconclusive on the test and the validation result did not replicate. Receipts, pseudo-sectors, the lattice and the cohorts are descriptive. E0b re-analyses an already read test. One ecosystem; predictive associations only.

## 5 Discussion

**What is claimed.** On T-ECD Small, other-service features raise AP for the first retail purchase event by +10.5% [+6.4%, +15.2%] over a tuned LightGBM with activity and target history, on a locked, pre-registered test, with the lower bound above the MME. The gain is concentrated in users with no retail history, comes mainly from the offers source, lies in the composition of source events rather than their volume (val), keeps its sign in every calendar, appears under two other learner classes (val) and under a sequence model over event tokens (all-domain against target-only SASRec, test). At a fixed event budget, swapping target events for source events gives no reliable gain. Payments (X5) add a smaller and less stable A1 gain on the test (+6.5%, lower bound below the MME; inconclusive on val), read against an XGBoost Q5 rather than the locked LightGBM. A label audit (X6, E0b) supports the claim: on users with no retail order before day 1082 the core A1 gain is +11.9% [+7.0%, +17.5%].

**The qualifier from X6.** With a long lookback of up to 365 days on both sides, the A1 gain on the test is +3.8% [-1.0%, +8.8%], inconclusive; the validation value (+9.1% [+4.7%, +13.6%]) did not replicate. The A1 gain is smaller once the user's own longer retail history is in the baseline: 4.6 points below the gain without the long lookback, though that difference is not determined (interval [-8.9, +0.3]). The core claim (+10.5% [+6.4%, +15.2%], 60-day windows) stands as measured, and X6 qualifies it; it does not replace it.

**What is not claimed.** We do not claim that cross-domain behaviour causes adoption or that an intervention would change it, nor generality beyond this dataset (the one replication is inconclusive and near random), nor that B1 or B2 gains matter in practice, that sequence models cannot help, or any direction for the marketplace source on A1.

**B1 is fragile.** The B1 gain is +2.6% [+1.3%, +3.9%] on the test, but its sign flips in three smaller calendars, the val-refit interval touches 0, and under TabM and XGBoost its CI contains 0 on val. We do not interpret it. A marketplace clickout is an intent signal, not a purchase. A first purchase may differ because it has the least target history, so the cross-domain block has the most room; this fits the cohort pattern but was not tested.

## 6 Limitations and deferred work

- **One dataset, one primary outcome.** The replication is inconclusive and near random; other datasets (X3) are not done. SBOL was probed and withdrawn from X3 (a sale exists only inside a bank offer, so first adoption is entangled with the bank's targeting; it is parked for the decision and causal articles), so X3 needs another cross-service dataset with a time-stamped first adoption.
- **Unused and deferred holdouts.** Gap origin 1256 is unused (X4 section 8, a confirmatory origin, is deferred), so X4 is validation-only. A T-ECD Full user holdout is deferred as well.
- **X1 caveats and a gap.** SASRec has about 9 tuning trials per study against 50 for the tabular learners, GRU-L is untuned, the hybrid uses XGBoost-GPU, the fusion weight comes from an XGBoost-GPU proxy, and the tokens carry no amounts or prices (section 4.6). The TabM test stage was killed at the memory guard after 7 of 9 cells and its retry failed on a run-id collision; the two missing seed-42 cells (B1, B2) were scored once afterwards with unchanged parameters (AP 0.02034 and 0.03996, in the range of seeds 17 and 23; addendum of 06/12/2026 in `x1_test_report.md`), and the seed-17 results of all arms were complete before that. X2b (categories as source features) and X3 are not done, and X2 is validation-only.
- **X5 caveats.** X5 uses XGBoost-GPU for both arms (its own Q5, not the core LightGBM), the payment table has only anonymised price and brand (no type, MCC or category), the A1 lower bound is below the MME and val was inconclusive, and the data are one dataset (T-ECD; the payments come from T-ECD Full, for the Small users). Receipts enter only as the descriptive X6 block (section 4.9).
- **X6 caveats.** XGBoost-GPU for every arm; the headline A1 result with a long lookback is inconclusive on the test and the validation value did not replicate; the A1 baseline Q2L ranges across seeds from 0.02035 to 0.02292, a spread wider than the +5% MME, and seeds 23 and 42 are robustness only; the long windows are denser at later origins and were not normalised; receipts, pseudo-sectors, the lattice and the cohort splits are descriptive, and the receipts sensitivity pattern is unexplained (a hypothesis is stated and not tested); the lattice is one seed, conditional on the shared activity block, and its shares differ between validation and test; the B2 label audit is weak (offers history of 60 days); E0b re-analyses an already read test; one dataset.
- **Small runs.** Non-main calendars use 20% of users, so several A1 cells there contain 0. K1 is a val discovery, the new-user stratum has 285 positives, and the matched-budget analysis is a subpopulation.
- **Q0 and single-rung CIs on test** are not in the test report (Fig 1 shows points and val step CIs).
- **Deviations (dated 05/12/2026 and 06/12/2026 in the registration file).** The first test attempt was killed at 26.2 GB of RAM before any metric existed; the core test then ran once, serially. Test runs carry code shas `90717d3` and `9f72a55` instead of the tag commit `1fcde92` (queue scripts only; nothing under `src/`, `configs/` or `docs/prereg/` differs). Some run directories end in `-dirty` (uncommitted changes of unrecorded nature), including the Track M hybrid test run and the validation runs behind the transfer matrix. One replication parameter file was re-derived with a hash equal to the locked one. An untuned GRU run on val preceded the tuned one. Two X1 test stages were killed at the 10 GB memory guard: the hybrid was retried at 28 GB and succeeded, and the TabM stage lost its retry to a run-id collision after 7 of 9 cells.
- **Noise and data.** On val the seed standard deviation of the A1 gain is 3.2 points. X4 ensemble weights were chosen on the tuning inner-val. Results are predictive associations on observational data. The planned Pareto figure (cost against accuracy) is omitted: no committed report compares learners that way.

## 7 Reproducibility

Tags: `a1-prereg` (commit `1fcde92`, frozen design), `a1-x4-prereg` (learner study), `a1-x5-prereg` and `a1-x5-amend1` (payments study), `a1-x6-prereg` (long-lookback study) and `a1-v1.0` (core results and regression numbers). Data are not redistributed: T-ECD, Zvuk and MegaMarket are CC BY-NC-SA 4.0, used for personal non-commercial research, and derived tables keep the licence. The pipeline is a set of `csr` commands driven by a serial queue; `sha256sum -c docs/prereg/locked_artifacts.sha256` checks the six locked parameter files. `uv run pytest tests/regression` checks the headline numbers and figure data against the reports; `docs/articles/01-signal/make_figures.py` regenerates the figures. The core test took 1 h 36 min on one machine (Intel Core i7-13700, 20 threads; 40 GB RAM under WSL2; one NVIDIA RTX 5070 Ti) with a summed-RSS peak of 28.57 GB. LightGBM and CatBoost ran on CPU; TabM, XGBoost, the GRU and SASRec on GPU (torch 2.11.0, CUDA 12.8); the X1 models were not saved, only their scores, while the X5 and X6 boosters were (X6: 159 boosters, with their predictions, the feature blocks V, L, R, R_nocat and S, and the brand clusters).

## References

- Akiba, T., Sano, S., Yanase, T., Ohta, T., Koyama, M. (2019). Optuna: a next-generation hyperparameter optimization framework. *KDD '19*, pp. 2623-2631. DOI 10.1145/3292500.3330701.
- Chen, T., Guestrin, C. (2016). XGBoost: a scalable tree boosting system. *KDD '16*, pp. 785-794. DOI 10.1145/2939672.2939785.
- Cho, K., van Merrienboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., Bengio, Y. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. *EMNLP 2014*, pp. 1724-1734. DOI 10.3115/v1/D14-1179.
- Gorishniy, Y., Kotelnikov, A., Babenko, A. (2025). TabM: advancing tabular deep learning with parameter-efficient ensembling. *ICLR 2025*. arXiv 2410.24210.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6(2), 65-70.
- Kang, W.-C., McAuley, J. (2018). Self-attentive sequential recommendation. *ICDM 2018*, pp. 197-206. arXiv 1808.09781.
- Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., Liu, T.-Y. (2017). LightGBM: a highly efficient gradient boosting decision tree. *NeurIPS 2017* (Advances in Neural Information Processing Systems 30).
- Liakhnovich, et al. (2026). T-ECD. KDD '26, pp. 9382-9391. DOI 10.1145/3770855.3817588.
- Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., Gulin, A. (2018). CatBoost: unbiased boosting with categorical features. *NeurIPS 2018* (Advances in Neural Information Processing Systems 31), pp. 6638-6648.
- Shevchenko, V., et al. (2024). From variability to stability: advancing RecSys benchmarking practices (Zvuk and MegaMarket datasets). KDD '24, arXiv 2402.09766.
- van Houwelingen, H. C. (2007). Dynamic prediction by landmarking in event history analysis. *Scandinavian Journal of Statistics* 34(1), 70-85. DOI 10.1111/j.1467-9469.2006.00529.x.
