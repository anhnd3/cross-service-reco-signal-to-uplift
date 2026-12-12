---
kicker: RESEARCH ARTICLE · 2026 · Empirical study · Recommender systems
title: Signal
subtitle: Behaviour elsewhere predicts first adoption, for some users.
deck: A pre-registered study on the public T-ECD benchmark of whether what users do in retail, marketplace and offers services helps rank who will try a new service, with a primer on adoption, landmarking, leakage and evaluation.
author: Aiden Nguyen
status: Technical companion · Article 1 of 4 · v1.2 · core results v1.0 · X6 long lookback
---

::: central
Does what a user does in other services tell us who will try a new one?

Partly. On T-ECD Small, adding other-service features to activity and target-service history raises average precision (AP) for the first retail order by +10.5% [+6.4%, +15.2%] on a pre-registered, locked test. The gain is concentrated in users with no retail history and comes mainly from the offers service. For marketplace and offers clickouts the gains are positive but small.

One qualifier comes from a later, separately registered extension (X6, section 10). When both arms also see a long lookback of up to 365 days, the A1 gain on the locked test is +3.8% [-1.0%, +8.8%] (Holm p 0.136), which the registered rule reads as inconclusive. The validation value, +9.1% [+4.7%, +13.6%], did not replicate on the test. The A1 gain is smaller once the user's own longer retail history is in the baseline: 4.6 points below the gain without the long lookback, though that difference is not determined (interval [-8.9, +0.3]). The signal stays large for users with no retail history ever (+50.5% [+39.9%, +66.6%]) and is near zero in point value for lapsed users (+3.4% [-2.1%, +9.4%], the interval contains 0). A check on label censoring supports the core claim: on users with no retail order before day 1082 the core gain is +11.9% [+7.0%, +17.5%].
:::

::: boundary Evidence boundary
**What this is.** A design registered before the test was read, a locked test scored once, and one confirmed ecosystem, T-ECD (a retailer, a marketplace and an offers service under one login). A replication on a second pair, Zvuk to MegaMarket, was run and is inconclusive. A later extension, X6 (long lookback, reviews, receipts, pseudo-sectors, a source lattice and a label audit), was registered separately and its test was read once after its validation report was committed.

**What it measures.** Predictive association: features from other services help rank likely adopters. It makes no claim that these behaviours bring adoption about or about what an intervention would do.
:::

::: kpi Evidence at a glance
+10.5% | First retail order, AP gain of Q5 over Q2 | [+6.4%, +15.2%], lower bound above the +5% minimal meaningful effect
+40.1% | Users with no retail history | [+34.7%, +46.5%], 10,419 positives
Offers | Main source of the signal | adding it +7.1% [+3.6%, +11.3%], leaving it out -6.4% [-9.2%, -3.1%]
No gain | Sequence and deep tabular models against LightGBM | event order adds little
+6.5% | Payments as an extra block | [+2.1%, +11.9%] on test, validation inconclusive
Open | Replication Zvuk to MegaMarket | +3.9% [-2.7%, +10.6%], inconclusive
+3.8% | Long lookback on both sides (X6): first retail order, AP gain of Q5L over Q2L | [-1.0%, +8.8%], Holm p 0.136, inconclusive; validation +9.1% did not replicate on the test
+50.5% | Long lookback, users with no retail history ever | [+39.9%, +66.6%]; lapsed users +3.4% [-2.1%, +9.4%], interval contains 0
+11.9% | Label-censoring check: core A1 on users with no retail order before day 1082 | [+7.0%, +17.5%] on test; naive true-first +42.4% [+36.2%, +49.3%]; left-censored labels do not explain the core gain
Open | Receipts block (descriptive) | primary block +3.8% [-0.5%, +7.5%], inconclusive; sensitivity arm without catalogue-matched rows +5.4% [+2.2%, +8.6%], unexplained
No gain | Pseudo-sectors of brands; reviews add little | pseudo-sectors A1 +0.2% [-2.3%, +2.2%]; reviews about 8% of the A1 Shapley total
:::

::: brief In brief
- Features from other services raise AP for the first retail order by +10.5% [+6.4%, +15.2%] over activity and target history, with the lower bound above the pre-registered minimal meaningful effect of +5%. Marketplace and offers clickouts gain +2.6% and +2.0%, practically negligible.
- The first-order gain sits in users with no retail history (+40.1% [+34.7%, +46.5%]) and comes mainly from the offers service. It lies in the composition of source events, not their volume.
- It holds under two other learner classes on validation. No sequence or deep tabular model beats LightGBM, and shuffling event order costs little.
- Payments add a smaller and less stable gain on the test (+6.5% [+2.1%, +11.9%]; validation inconclusive). The replication on Zvuk and MegaMarket is inconclusive.
- A long lookback qualifies the first-order result. With up to 365 days of history on both sides, the A1 gain on the test is +3.8% [-1.0%, +8.8%] (Holm p 0.136), inconclusive by the registered reading; the validation value (+9.1% [+4.7%, +13.6%]) did not replicate. For B2 the registered "persists" rule is met (+5.5% [+4.3%, +6.8%]); B1 stays below the minimal meaningful effect (+3.7% [+1.9%, +5.3%]).
- The A1 gain is smaller once the user's own longer retail history is in the baseline: 4.6 points below the gain without the long lookback, though that difference is not determined (interval [-8.9, +0.3]). It stays large for users with no retail history ever (+50.5% [+39.9%, +66.6%]) and is near zero in point value for lapsed users (+3.4% [-2.1%, +9.4%]). Left-censored labels do not explain the core gain: on users with no retail order before day 1082 it is +11.9% [+7.0%, +17.5%].
- Reviews, receipts and brand pseudo-sectors add little or nothing determined, and the split of the gain between sources is descriptive and unstable between validation and test.
- All results are predictive associations from one ecosystem. LightGBM Q5 is the scorer handed to Article 2.
:::

::: callout What changed in v1.2
- New section 10 (X6): a long lookback of up to 365 days, a label-censoring audit, reviews, receipts, brand pseudo-sectors and a source lattice.
- The core claim is unchanged: +10.5% [+6.4%, +15.2%] with 60-day windows. The central answer, the evidence boxes and the takeaways now carry the qualifier that the A1 gain with a long lookback is inconclusive on the test.
- The Table 10 caption now says that its AP values are XGBoost values and differ from Table 07.
- Key takeaways are now section 11.
:::

## 01 Foundations: what kind of problem is first adoption?

Sections 04 to 10 rest on five design choices, explained here in plain terms with their sources. A reader who knows landmarking and rolling-origin evaluation can go straight to section 02.

### Why service adoption, and not next-item?

Next-item recommendation ranks items inside a catalogue that the system owns, and it assumes item identifiers live long enough to be learned. What gets recommended sits on a ladder of abstraction (Figure 01). The higher the rung, the more stable the unit and the less detail it carries.

![anim:ladder](anim:ladder)

*Figure 01. The abstraction ladder of "the thing recommended". Next-item works at the left, where detail is highest and identifiers are least stable. This series scores at the service rung, which is always stable and always owned by the platform.*

| Industry | Who holds the inventory | Most stable unit | Next-item fit |
| --- | --- | --- | --- |
| Telecom | The operator; tens to hundreds of plans, rarely changing | The plan | Good |
| Own-operated retail | The retailer; large catalogue, stable ids | SKU, category | Good |
| Marketplace | Sellers; duplicated listings, constant stock-outs | Category, seller | Partial |
| Travel and events | Partners and venues; prices, seats and screenings live briefly | Route, film, venue | At route or film level |
| Fines, bills, mandatory insurance | Agencies and providers; no product choice | The service itself | Not meaningful |

*Table 01. The same question, "what do we recommend?", across industries.*

Four reasons support scoring at the service level.

1. **The inventory is not the platform's to control.** Partner offers carry no stable id from which to learn an embedding or a next-item chain.
2. **Super-apps decide at the service level.** Banners, entry points, pushes and promotion budgets are allocated per service; the item inside is the domain team's or the partner's job.
3. **Cold start is the default state.** Over 97% of eligible users have no retail event in the 60-day window. A next-item model has no history to read there. The remaining signal is behaviour in other services, which is the research question.
4. **The outcome is rare and happens once.** For A1 the prevalence is 0.22 to 0.25% on validation, and each user adopts a single time. This is rare-event classification, not repeated ranking over long sequences, so gradient boosting on aggregates is the anchor and sequence models have to earn their place.

The two layers complement each other: adoption picks the service, next-item the item inside it. Retail in T-ECD has real SKUs and stands in for "a service"; what carries over to other data is the protocol, not the numbers.

### Landmarking and discrete-time survival

Each row is a pair (user, origin t). The question is whether the user's first qualifying event happens in [t, t + 14 days), using only information before a cutoff c = t − 12 h. The users still at risk at an origin are those who have not had the event yet; this is the risk set. Figure 02 shows the mechanism.

![anim:landmark](anim:landmark)

*Figure 02. One origin at a time, drawn on the real day axis. The origin moves in 7-day steps; the history window ends at the cutoff, a 12-hour embargo follows, and the 14-day outcome window comes after. Users who adopted before the cutoff leave the risk set. The users and their adoption days are illustrative; the windows are the design.*

This design is called **landmarking** (van Houwelingen, 2007 [1]). It belongs to the discrete-time survival family [2, 3] but is not the person-period form. Person-period analysis cuts time into non-overlapping periods and models one hazard per period. Here origins are 7 days apart and the horizon is 14, so label windows overlap and the same positive appears at several origins (on validation, repeated positives are 35% of positive rows).

Survival thinking still gives three rules for the protocol (Table 02). Survival-specific metrics are not needed: a label is assigned only when its whole window has been observed, so binary metrics apply.

| Survival concept | In this protocol | If ignored |
| --- | --- | --- |
| Left-censoring | Burn-in of 60 days: the user's first event must be earlier than c − 60 days | Users who bought before the data began are counted as first-time |
| Right-censoring | A label is missing when the outcome window runs past the last observed day | Unobserved users get label 0 and prevalence looks too low |
| Risk set | Users with an outcome before c are removed; those whose outcome falls in the embargo stay with label 0 | Information after the cutoff leaks into the population |

*Table 02. Three survival concepts and the rule each one produces.*

### Time, leakage and rolling-origin evaluation

Rolling-origin evaluation scores a model at successive origins in time order, as periodic scoring in production would [4]. Labels here span 14 days, so a training label can reach into the validation period unless splits are separated by a gap and an embargo, the purge-and-embargo idea from financial machine learning [5]. Leakage is a family of failures, not one [6], and the split itself can change which model looks best [7]. Table 03 lists the forms met here and the control for each.

| Form of leakage | Example here | Control |
| --- | --- | --- |
| Features see the future | An event after the cutoff enters a feature | Features use events before c only; tests inject poison events after the cutoff |
| Label windows cross splits | A training label reaches into validation | Calendar validator and label-window guard; a gap origin |
| Risk-set leakage | A user who already adopted stays in the population | Eligibility rule; embargo cases kept with label 0 |

*Table 03. Leakage forms and the control used.*

### The model landscape

The study compares families, not single models (Table 04).

| Family | What it reads | Role in this study |
| --- | --- | --- |
| Popularity heuristics; logistic regression | Counts; log-scaled aggregates, linearly | Floor (rung Q0) and sanity check |
| Gradient boosting on aggregates: LightGBM [8], XGBoost [9], CatBoost [10] | Window aggregates | The anchor. Trees suit skewed counts, and boosting remains strong on tabular data [11, 12] |
| Deep tabular: TabM [13] | The same aggregates, through an MLP ensemble | Checks whether the learner, not the data, limits the result |
| Sequence models: GRU [14], GRU4Rec [15], SASRec [16] | The latest events as tokens, up to 500 | Keep order and timing that aggregates lose |
| Cross-domain sequential recommenders: SyNCRec [17], ABXI [18], FLADRec [19] | Item sequences across domains | Context only. They solve next-item, not adoption |
| Event-sequence transformers: SOHET [20], Perseus [21] | Heterogeneous event streams, with pre-training | Context only. Perseus comes from the group behind T-ECD [22] |
| Hybrids and stacking [23, 24, 25, 26] | Both aggregates and a sequence model | Tested as a late fusion and as a feature-level hybrid |
| Tabular foundation models: TabPFN [27], TabICL [28] | Rows as in-context examples | Planned, not run |

*Table 04. Model families and their role. Run here: heuristics, logistic regression, boosting, TabM, sequence models and hybrids. The rest is context or planned work.*

The cross-domain sequential recommenders answer a different question (which item next, across domains), so they frame the field without being the baseline. Hybrids are common in practice: nuFormer joins transformer embeddings of transactions with engineered tabular features [25], and TBS rank-averages a boosted model with a fine-tuned sequence network, reporting that gains over a window-aggregate LightGBM shrink as labels and tabular data grow richer [26]. Tabular foundation models predict in one forward pass; TabPFN is built for small to moderate tables [27] and TabICL aims at larger ones [28]. A TabICLv2 arm was planned and not run, because the registered futility rule stopped the learner study (section 07).

Event-sequence benchmarks give context. In EBES, permuting event order at test time lowered scores only a little on real-world datasets, which the authors read as order being less critical than it might seem [29]. In the Multimodal Banking Dataset, a baseline of hand-crafted aggregates stays among the strongest methods next to the best learned event encoder, and fusing modalities helps [30]. Neither transfers automatically, so this study tests the question on its own data.

### Evaluating a rare event

- **AP and not ROC.** With a prevalence near 0.2%, ROC-AUC can look good for a weak ranking, while the AP of a random ranking equals the prevalence [31, 32]. We report relative AP change.
- **Paired user-cluster bootstrap.** The same user appears at several origins, so users are resampled, and both models are scored on the same resample [33, 34]. Figure 03 shows how the interval forms.
- **Multiplicity.** Holm's procedure controls the family-wise error across the three outcomes [35].
- **Minimal meaningful effect and equivalence.** A smallest effect worth caring about is registered in advance (+5% relative). If the 90% interval lies inside ±5%, the difference is practically negligible, the logic of two one-sided tests [36]. An interval containing 0 is never read as equivalence.
- **Registration and tuning parity.** The analysis is frozen before the test is read [37], and every arm gets the same budget of 50 Optuna trials [38].

![anim:bootstrap](anim:bootstrap)

*Figure 03. The paired user-cluster bootstrap. Each replicate resamples users with replacement, scores both models on the same resample and records r. After 1,000 replicates the 2.5th and 97.5th percentiles give the 95% interval. The dots are schematic; the interval shown is the reported one for A1 on the locked test.*

## 02 The task and data

T-ECD Small is a public benchmark of 227 days (days 1082 to 1308 on an undisclosed origin), 3,500,000 users and microsecond timestamps [22]. We use three services: **retail**, **marketplace** and **offers**. Reviews are dropped from the core ladder (too few positives); the extension in section 10 adds them as a feature block. Price is anonymised and not used in the core ladder; the payments extension in section 09 and the receipts block in section 10 are the exceptions. Region, socio-demographic cluster and item category have no snapshot time in the dataset card and are excluded.

| ID | Definition (as registered) | Role |
| --- | --- | --- |
| A1 | First observed retail `order` event | Primary |
| B1 | First marketplace `clickout` | Secondary, high-intent engagement |
| B2 | First offers `clickout` | Secondary, high-intent engagement |

*Table 05. Outcomes.*

A1 is a purchase event, not a verified first purchase: retail orders are item lines spread over minutes to hours, only about a third of order rows have an earlier view, click or cart of the same item, and "first" means first inside the observed window. B1 and B2 are clickouts, an intent signal, and are never pooled with A1.

Evaluation uses all users (tier S3). Training uses a 20% user sample (tier S2) with negatives at weight 0.1. On the locked test A1 has 7,275,364 (user, origin) rows and 13,501 positive rows, B1 has 7,030,319 and 33,700, and B2 has 5,427,907 and 68,068. Prevalence is low (0.22 to 0.25% for A1 on validation), so results are reported as relative changes.

## 03 How the evidence is built

**Landmarks.** The horizon is H = 14 days, the history window W = 60 days and the burn-in B = 60 days. A user is eligible if the first event is earlier than c − B, the user has an event in any of the three services in the window, and no qualifying outcome occurred before c.

**Calendar.** Figure 04 draws the split to scale. The calendar is drift-aware: retail view volume steps up around days 1196 to 1208 (users with views per day rise from 764 to 2,929 while views per user stay flat). Training before the step and scoring after it could inflate the cross-domain gain, so three post-step origins are in training. The test still holds a group that train and validation never saw: users first seen from day 1196 (2.1% of eligible users at origin 1264, 6.6% at 1292).

![anim:calendar](anim:calendar)

*Figure 04. The split calendar on the day axis, to scale. Train origins 1150 to 1220 (11; inner-validation 1213 and 1220 for tuning and early stopping), validation 1235, 1242 and 1249, a gap origin 1256 not used here, and five locked test origins 1264 to 1292. A validator checks that labels of one split never reach the next (for example 1249 + 14 ≤ 1263.5). The amber band is the level shift of retail views.*

**Leak checks.** On validation, raising the embargo from 12 h to 48 h lowers AP for every outcome and arm, as a leak-free pipeline should, and the A1 gain stays (+12.1% and +15.7%; point values). Training with negative weight 1 instead of 0.1 changes r by less than its seed spread.

**Information ladder.** Every rung after Q0 is a LightGBM model with the same protocol; rungs differ only in feature blocks (Figure 05). "Semantics" means event-type composition by surface and action, distinct items and conversion ratios over 1, 7, 30 and 60-day windows, not item content.

![anim:infoladder](anim:infoladder)

*Figure 05. The information ladder. Blocks stack from heuristics (Q0) to the full tabular model with transitions (Q6). The pre-registered primary contrast is Q2 against Q5: what source volume and semantics add to activity and target history.*

**Reading rules.** The primary measure is r = AP_Q5 / AP_Q2 − 1, where AP is PR-AUC per (target, origin), macro-averaged with positives as weights. The minimal meaningful effect (MME) is +5% relative, and each estimate is read by its 95% interval against 0 and the MME (Table 06). A CI that contains 0 is never reported as an effect and does not mean equivalence.

| Reading | Condition |
| --- | --- |
| Effect at least MME established | Lower bound at least +5% |
| Improvement, point at least MME | Lower bound above 0, point at least +5%, lower bound below +5% |
| Improvement below MME | Lower bound above 0, point below +5% |
| Practical equivalence | The 90% CI lies inside (−5%, +5%) |
| Negative result | Upper bound below 0 |
| Inconclusive | Everything else |

*Table 06. Reading rules, as registered.*

**Inference.** With 1,000 replicates the smallest possible p is 0.001, so a Holm p of 0.003 is a floor, not an estimate. The cohort analysis has its own Holm family of six. *Naive* users have no event in the target domain in the 60-day window, *high-intent* users are in the top decile of recent target clicks (or have a cart or like event), and *aware* is the rest.

## 04 Does cross-domain behaviour help?

On the locked test, source-service features raise AP over activity and target history for all three outcomes (Table 07). Only A1 reaches the registered effect size.

| Outcome | Positives | AP Q2 | AP Q5 | r [95% CI] | Reading |
| --- | --- | --- | --- | --- | --- |
| A1 | 13,501 | 0.02342 | 0.02587 | +10.5% [+6.4%, +15.2%] | Effect at least MME established (Holm p 0.003) |
| B1 | 33,700 | 0.02197 | 0.02255 | +2.6% [+1.3%, +3.9%] | Improvement below MME; practically equivalent (90% CI [+1.5%, +3.7%]) |
| B2 | 68,068 | 0.03987 | 0.04067 | +2.0% [+1.2%, +2.8%] | Improvement below MME; practically equivalent (90% CI [+1.3%, +2.7%]) |

*Table 07. Primary contrast Q2 to Q5, locked test, tier S3, seed 17.*

A1 is the only claim in the primary family that we label an established effect at or above the MME. B1 and B2 are positive with intervals above 0 but below it, and both meet the registered equivalence rule: small, detectable and practically negligible. They are intent signals, so we do not call them adoption gains.

![fig1](figures/fig1_ladder.png)

*Figure 06. The ladder on the locked test. Top: AP per rung (point values; the test report has no CI for single rungs and no Q0). Bottom: step contrasts with 95% CI on validation (blue) and the locked-test primary contrast (red).*

Target-domain history (Q1 to Q2) is the large step on validation: A1 +32.3% [+24.8%, +40.4%], B1 +48.2% [+43.1%, +54.6%], B2 +12.1% [+11.0%, +13.2%]. On A1 the cross-domain gain is in the semantic step (Q4 to Q5 +8.8% [+5.8%, +11.6%]); re-representing volume (Q2 to Q3 -0.3% [-2.9%, +2.4%]), splitting volume across sources (Q3 to Q4 -0.7% [-3.7%, +2.3%]) and transition features (Q5 to Q6 -0.6% [-2.6%, +1.4%]) are inconclusive and practically equivalent.

### How stable is it across calendars?

Calendars other than the main one use tier S2 (about 20% of users) and the main-calendar parameters, so A1 has 2,602 to 3,276 positives rather than 13,501 and the intervals are wide (all rows are in the top panel of Figure 11). A refit with the validation origins on tier S3 gives A1 +9.6% [+5.9%, +13.4%], B1 +1.3% [-0.1%, +2.7%] and B2 +2.4% [+1.6%, +3.1%]. On S2 the main calendar gives A1 +7.9% [-3.1%, +17.9%] and the H28 calendar +14.2% [+6.0%, +22.4%].

For A1 the sign is positive in every calendar, with points from +5.0% to +14.2%. Only H28 and the two S3 rows have an interval above 0; the other S2 rows are inconclusive, so the sensitivity runs are too small to confirm the A1 gain alone. B2 stays positive with an interval above 0 in every row and below the MME. **B1 is not stable in sign:** main_v1 (-2.2% [-6.6%, +1.2%]), B30 (-0.1% [-3.7%, +3.9%]) and B90 (-0.4% [-5.4%, +3.9%]) have the opposite sign to the main calendar on S2, all with intervals containing 0, and the refit's lower bound is -0.1%. On validation every calendar had the same sign as the main one, so the flips appeared only on the test. We do not interpret B1 further.

## 05 Who benefits?

**Users with no retail history.** For A1 the naive cohort gains +40.1% [+34.7%, +46.5%] (10,419 positives of 13,501), and the interaction naive minus non-naive is +36.4 points [+28.3, +44.6], positive. The naive cohort is over 97% of eligible users. For B1 (+6.5% [-3.2%, +16.6%]) and B2 (+11.8% [-7.5%, +23.8%]) the naive effects are inconclusive and the interactions (+4.0 [-5.4, +14.8], +9.8 [-9.3, +21.8]) are not determined. On validation the A1 pattern was the same (naive +31.0% [+22.8%, +37.7%]; aware and high-intent inconclusive). The cohort analysis was a validation discovery, and the test confirms it for A1 only.

![fig2](figures/fig2_cohorts.png)

*Figure 07. Cohort effects. Red: locked test; blue and green: validation. No aware estimate is reported on the test.*

**Source volume against semantics in the naive cohort.** Q4 to Q5 inside the naive cohort, from stored test predictions, is A1 +37.9% [+32.8%, +44.1%] (effect at least MME established), B1 +6.0% [-1.4%, +17.1%] and B2 +12.5% [-0.8%, +24.3%] (both inconclusive).

**Newer users.** Users first seen from day 1196 form a descriptive stratum: A1 +3.9% [-16.8%, +34.9%] on 285 positives, not determined, against +10.5% [+6.4%, +15.5%] for older users.

## 06 Where does the signal come from?

Figure 08 summarises the A1 evidence on sources and on what kind of information matters. The full transfer cells are in Figure 09.

![anim:sources](anim:sources)

*Figure 08. Left: A1 transfer on the locked test, adding one source to Q2 or leaving one out of Q5; solid bars have Holm p 0.004, hatched bars have Holm p 0.076 and carry no claimed direction. Right: validation ladder steps for A1; only the semantic step Q4 to Q5 has an interval above 0.*

For A1, offers is the main source: adding it gives +7.1% [+3.6%, +11.3%] (Holm p 0.004) and removing it from Q5 costs -6.4% [-9.2%, -3.1%] (0.004). Marketplace points the same way (+3.3% [+0.3%, +6.9%] added, -3.0% [-5.8%, -0.1%] removed) but with Holm p of 0.076 for both, so we claim no direction for it. For B1, adding offers gives +1.6% [+0.5%, +2.7%] (0.008); the other B1 cells are not claimed. For B2, marketplace is the source: +1.9% [+1.0%, +2.7%] added and -1.8% [-2.5%, -1.1%] removed (0.008); retail adds nothing determined. No cell shows negative transfer. Q6 changes AP little against Q5 (A1 0.02545 against 0.02587; descriptive, no CI in the report).

![fig3](figures/fig3_transfer.png)

*Figure 09. Transfer by source domain, locked test. Hatched cells: CI contains 0 or Holm p of 0.05 or more; no direction is claimed.*

**What the model uses (descriptive, validation).** Shuffling the offers group lowers A1 AP by 37.2% [-44.0%, -29.4%] for all users and by 70.1% [-76.1%, -61.0%] in the naive cohort; the marketplace group lowers it by 8.0% [-12.5%, -3.1%]. A model-free bridge agrees in direction: naive users who viewed offers items in the last 60 days adopt A1 at a lift of 8.09 [5.76, 12.32] over those who did not. These results describe the model, not behaviour.

**Controls and matched event budget.** Scoring Q5 with the source columns permuted lowers A1 AP by 37.3% [-40.7%, -33.0%], so the model does use them (Figure 10). At a fixed event budget, replacing half the target events by source events gives no reliable gain: eight of nine outcome-by-N cells have a CI containing 0 and one (B2, N = 20: +5.3% [+3.0%, +7.7%]) is above 0 and below the MME.

![fig4](figures/fig4_controls.png)

*Figure 10. Controls on validation. Top: Q5 scored with source columns missing or permuted. Bottom: matched event budget.*

## 07 Does it survive other calendars, learners and representations?

**Other learners (X4, validation only, GPU).** TabM and XGBoost were trained on Q2 and Q5 with the same protocol and budget and scored on the validation rows of the locked LightGBM. Two readings are kept apart. r_L = AP_Q5(L) / AP_Q2(L) − 1 asks whether the gain belongs to the data or to LightGBM. c_L = AP_Q5(L) / AP_Q5(LightGBM) − 1 asks whether any learner is a better scorer.

| Outcome | LightGBM (locked), r | TabM, r_L | XGBoost, r_L |
| --- | --- | --- | --- |
| A1 | +7.7% [+3.5%, +11.1%] | +10.1% [+5.6%, +14.1%] | +10.3% [+6.5%, +14.7%] |
| B1 | +2.3% [+0.7%, +3.8%] | -0.3% [-2.1%, +1.3%] | +1.2% [-0.8%, +3.4%] |
| B2 | +1.7% [+1.0%, +2.5%] | +1.2% [+0.5%, +1.9%] | +3.0% [+2.1%, +4.1%] |

*Table 08. Reading 1 of the learner study (r_L), validation, seed 17.*

The A1 gain holds in both classes. The differences from LightGBM (+2.44 and +2.66 points) have intervals containing 0, and TabM and XGBoost have a lower Q2 AP (0.02264 and 0.02295 against 0.02583), so a larger r_L does not mean a better scorer. **The B1 gain is not robust across learners:** only LightGBM has an interval above 0. B2 gains are all below the MME. On the test, CatBoost gives A1 +5.7% [+1.9%, +9.4%] (lower bound below the MME), with the same sign and order of size as LightGBM for B1 and B2. On validation, logistic regression is worse than LightGBM everywhere (A1 Q5 -10.7% [-14.3%, -6.6%]).

![fig5](figures/fig5_robustness.png)

*Figure 11. Robustness of r. Top: calendars and refit on the locked test (red: tier S3; orange: tier S2). Bottom: other learner classes on validation, r_L per learner against its own Q2.*

The ceiling reading is separate (Figure 12). On A1, c_L is -10.4% [-14.4%, -6.2%] for TabM and -9.0% [-12.5%, -5.3%] for XGBoost; no learner reaches the required +6.4% with a lower bound above 0. The registered futility rule ended the study there: RealMLP, TabICLv2 and the XGBoost variants were not run, and LightGBM Q5 stays the scorer for Article 2.

![fig6](figures/fig6_ceiling.png)

*Figure 12. Ceiling reading of the learner study on validation. Dashed line: the +6.4% threshold for "better scorer". Not comparable with Figure 11.*

**Sequence models (a GRU, then SASRec and others).** A first study tuned one GRU over event tokens (the newest 500 events of the window) on a 20% user subset. The gate registered on validation was not passed (best arm, a late fusion on A1: +5.2% [-1.6%, +12.8%] against a required 6.4%), and on the locked test the GRU against Q6 is A1 -5.5% [-19.5%, +10.1%] (not determined), B1 -6.7% [-12.0%, -1.6%] (below Q6) and B2 -1.7% [-3.8%, +0.7%] (not determined).

A larger study then trained SASRec (a causal transformer over the same tokens), TabM on the Q6 features, an untuned larger GRU (GRU-L), a feature-level hybrid (XGBoost-GPU Q6 plus the SASRec representation) and a late fusion with LightGBM Q6. An arm has value if r against LightGBM Q6 is at least +6.4% with the lower bound above 0 (Holm over 11 comparisons). **No arm reaches it on any outcome, on validation or on test, and every sequence or tabular arm is below LightGBM Q6** (Table 09). The late fusion is the closest on A1 and its interval on the test just contains 0 (on validation -3.8% [-6.2%, -1.2%]); the hybrid is not determined against its own XGBoost-GPU base, which is itself -12.2% [-16.2%, -8.5%] against LightGBM Q6.

| Arm (r against) | A1 | B1 | B2 |
| --- | --- | --- | --- |
| SASRec, all domains (LightGBM Q6) | -25.1% [-29.5%, -20.7%] | -12.9% [-14.9%, -11.0%] | -6.6% [-7.6%, -5.7%] |
| TabM on Q6 (LightGBM Q6) | -8.6% [-12.9%, -3.8%] | -8.7% [-10.9%, -6.8%] | -1.3% [-2.0%, -0.4%] |
| GRU-L (LightGBM Q6) | -26.9% [-31.0%, -22.7%] | -15.6% [-17.9%, -13.5%] | -5.2% [-6.2%, -4.3%] |
| Late fusion with Q6 (LightGBM Q6) | -3.4% [-6.3%, +0.1%] | not run | not run |
| Hybrid (XGBoost-GPU Q6) | +2.0% [-0.2%, +4.4%] | not run | not run |

*Table 09. Sequence and tabular arms against the reference, locked test, tier S3, seed 17. Values are r = AP_arm / AP_reference - 1; no row meets the value rule.*

**The cross-domain signal survives a change of representation.** The same SASRec was trained on target-domain events only and on events of all three services, each with its own tuning. On the test the all-domain model is above the target-only one: A1 +34.7% [+25.5%, +41.8%], B1 +16.2% [+13.3%, +19.1%] and B2 +11.8% [+10.2%, +13.5%], all intervals above 0 (validation +43.6% [+33.6%, +53.4%], +6.8% [+3.3%, +10.2%] and +10.7% [+9.2%, +12.3%]).  These sizes are not comparable with the LightGBM contrast Q2 to Q5: a target-only sequence is almost empty for users with no target history, while Q2 already contains total activity. They show a direction, not a larger effect.

**Event order adds little.** Shuffling the order of the events in the window, with the same tokens and a separate tuning, gives nearly the same AP as the ordered model: shuffled to ordered is A1 -1.7% [-6.0%, +2.5%] on the test (not determined), B1 +3.6% [+2.1%, +5.4%] and B2 +1.2% [+0.3%, +2.2%]. The two B differences are below the MME and absent on validation (B1 -0.4% [-2.3%, +1.7%], B2 +0.0% [-0.8%, +0.9%]). In this setup the signal is carried mostly by which domains and actions occur, a bag of events, and little by their order (Figure 13).

![anim:tokens](anim:tokens)

*Figure 13. What the sequence models read. A target-only stream is empty for a user with no retail history; an all-domain stream is not. Shuffling the tokens changes the order but not the bag. Test results: all-domain over target-only A1 +34.7% [+25.5%, +41.8%]; shuffled to ordered A1 -1.7% [-6.0%, +2.5%], not determined. Tokens are illustrative.*

**What this does not show.** SASRec was tuned with about 9 trials per study (the cost rule) against 50 for the tabular models, GRU-L was not tuned, and the tokens carry no amounts or prices. The claim is that these sequence models, in this setup, did not beat LightGBM; it is not a statement about sequence models in general.

## 08 Does it travel?

A replication uses Zvuk (music listening) as source and first MegaMarket order as target [39], for Zvuk-active users with no MegaMarket event before the cutoff, W = B = 30 days, test origins 96 and 103, comparing R1 (Zvuk volume) with R5 (plus listening semantics). The test has 156,793 rows and 3,342 positives. The result is r = +3.9% [-2.7%, +10.6%], p = 0.28: **inconclusive**. The interval contains 0, and the 90% interval [-1.8%, +9.4%] is not inside ±5%, so equivalence is not shown either. The validation run of the same design was also inconclusive (+1.2% [-4.0%, +6.9%]); point values by seed are +3.9%, +5.5% and +6.6% (descriptive).

The replication models are close to random (AUC 0.52 on validation), so a relative AP difference between two almost random rankings has little to detect, and data, outcome, windows and population differ from T-ECD. The replication neither reproduces nor contradicts the A1 result.

## 09 Do payments add more?

T-ECD Small has no payments, but its users are a subset of the users of T-ECD Full with the same ids, so the Full payment events of Small users (days 1089 to 1291, filtered) are used. A payment row has a user, a time, an anonymised price and a brand id, with no type or category. The new source block P has 59 columns (counts, sums, recency and brand concentration over 7, 30 and 60 days). Both arms, Q5 and Q5 + P, are XGBoost on GPU with the same tuning protocol; r = AP(Q5 + P) / AP(Q5) − 1 on the same rows, with Holm over the three outcomes. "Payments add value" needs r at least +5% and a lower bound above 0. The validation boosters scored the test once. The payments are T-ECD data, not a new dataset.

**Leakage check, registered before any result.** A payment at a retail-catalogue brand just before an order could be the payment of the order itself. On train origins only, with no model, the share of A1 positives with a retail-brand payment in the 24 h before the cutoff is 24.54% against 15.99% for negatives, a risk ratio of 1.53 [1.46, 1.60]. This is below the registered switch rule (ratio at least 3 with lower bound at least 2), so P stayed the primary block and P_noretail (retail-brand payments removed) is a sensitivity arm.

| Outcome | AP Q5 | AP Q5 + P | Test r [95% CI] | Val r [95% CI] |
| --- | --- | --- | --- | --- |
| A1 | 0.02142 | 0.02282 | +6.5% [+2.1%, +11.9%] | +2.2% [-2.3%, +6.4%] |
| B1 | 0.02127 | 0.02056 | -3.3% [-5.0%, -1.7%] | -2.0% [-4.0%, +0.3%] |
| B2 | 0.03955 | 0.04083 | +3.2% [+2.5%, +4.0%] | +2.1% [+1.4%, +2.8%] |

*Table 10. Q5 to Q5 + P (XGBoost-GPU), seed 17. AP values are test values from XGBoost, so they differ from the LightGBM values of Table 07; compare the relative change within this table. A1 is primary.*

**A1.** On the test the result is +6.5% [+2.1%, +11.9%] (Holm p 0.004). It meets the registered rule, with the lower bound below the MME, and by seed the point values are +4.6% (seed 23) and +7.7% (seed 42). Validation did not show it (+2.2% [-2.3%, +6.4%], inconclusive). The evidence is therefore positive but weaker and less stable than the core cross-domain result (+10.5% [+6.4%, +15.2%], lower bound above the MME). **B1** is negative, -3.3% [-5.0%, -1.7%], and practically equivalent; **B2** is +3.2% [+2.5%, +4.0%], below the MME and practically equivalent.

**Sensitivity arm and naive users (descriptive; no claim from them).** Without retail-brand payments the A1 result is +8.6% [+4.2%, +12.7%] on the test and +5.5% [+1.2%, +9.5%] on validation, so removing them does not shrink the A1 gain, which fits the leakage check. In the naive cohort A1 is +10.3% [+4.3%, +15.8%] and B2 +28.5% [+15.5%, +37.7%]: the payment gain is largest where the user has no target history, in line with the core finding.

X5 is an extension read against its own XGBoost Q5; it does not change the core claim, and LightGBM Q5 stays the scorer handed to Article 2.

## 10 Does it survive a longer lookback?

The core design looks back 60 days. That choice hides two things. A user with no retail event in the window (naive) may have shopped at the retailer months earlier. And a retail order before day 1082, the first day of the Small files, is invisible to the core labels, so some "first" orders are repeat orders. X6 asks whether the A1 result holds when every arm also sees a longer lookback, and how large the label problem is. It was registered on 10 December 2026 (tag `a1-x6-prereg`), before any X6 result existed. All arms are XGBoost [9] on GPU with the X5 tuning protocol, and the test was scored once, by the boosters that scored validation. Only E1 below is a confirmatory family (Holm over the three outcomes). E0, E2, E3 and E4 are descriptive, and no claim is stated from an interval that contains 0.

### The label problem (E0)

The core first-event index starts at day 1082, so a user whose first retail order came earlier still counts as a first adopter. History files for earlier days (retail from day 730, marketplace from 516, offers from 1022, reviews from day 0) let us measure this. On the test, 14.72% of the A1 positives (1,988 of 13,501) belong to users with a retail order before day 1082 ("returning"), against 1.93% of the rows. The positive rate is 1.42% for returning users and 0.16% for the rest ("true-first"). Naive rows split into "never" (no retail event of any action in all available history; 95.28% of naive rows, positive rate 0.11%) and "lapsed" (an earlier retail event, none in the last 60 days; 4.72%, rate 0.81%). For 65.93% of the users counted in the audit (1,527,242 of 2,316,470) the first event in the full history is earlier than the first event in the Small files. The offers history covers only 60 days before day 1082, so the audit for B2 is weak. These numbers describe the problem and change no choice in the design.

### The primary result (E1)

Q2L is Q2 plus the target service's own long windows. Q5L is Q5 plus the long windows of the target and of the other services, and a block of review features. Both arms see the long target history, so r_L = AP(Q5L) / AP(Q2L) − 1 is the cross-service gain given that history. The long windows run from 60 to 180 and from 180 to 365 days before the cutoff for retail, marketplace and reviews, and from 60 to 120 days for offers, whose history starts at day 1022. They do not overlap the 60-day window. The signal "persists" only if r_L is at least +5% with a lower bound above 0.

| Outcome | AP Q2L | AP Q5L | Test r_L [95% CI] | Val r_L [95% CI] | Reading on the test |
| --- | --- | --- | --- | --- | --- |
| A1 | 0.02292 | 0.02378 | +3.8% [-1.0%, +8.8%] | +9.1% [+4.7%, +13.6%] | Inconclusive (Holm p 0.136); does not persist |
| B1 | 0.02130 | 0.02208 | +3.7% [+1.9%, +5.3%] | +2.4% [+0.3%, +4.6%] | Improvement below MME (Holm p 0.003); does not persist |
| B2 | 0.03833 | 0.04045 | +5.5% [+4.3%, +6.8%] | +6.2% [+5.0%, +7.4%] | Improvement, point at least MME, lower bound below MME (Holm p 0.003); persists |

*Table 11. Q2L to Q5L (XGBoost-GPU), seed 17; AP values are test values from XGBoost and differ from the LightGBM values of Table 07. A1 is the headline.*

![fig7](figures/fig7_longlookback.png)

*Figure 14. The cross-service gain with a long lookback, validation and locked test, against the +5% minimal meaningful effect.*

**A1 is inconclusive on the test.** r_L is +3.8% [-1.0%, +8.8%] (Holm p 0.136). The interval contains 0, so the registered reading is inconclusive and the persists rule is not met. On validation the value was +9.1% [+4.7%, +13.6%], which met the rule; it did not replicate on the test, and the test carries the claim. B2 meets the persists rule (+5.5% [+4.3%, +6.8%]), with a lower bound below the MME. B1 is an improvement below the MME (+3.7% [+1.9%, +5.3%]).

**Against the 60-day design.** With the same learner and tuning, the 60-day gain for A1 is r_short +8.4% [+2.5%, +13.4%] (XGBoost, with Q2 tuned in X6; the core LightGBM value is +10.5%). The difference r_L − r_short is -4.6 points [-8.9, +0.3]. For B1 it is +1.2 points [-0.7, +3.0] and for B2 +2.7 points [+1.6, +3.9].

**Where the long windows help.** For A1 the long windows add more to the arm without sources: AP(Q2L) against AP(Q2) is +16.0% [+11.0%, +20.8%], and AP(Q5L) against AP(Q5) is +11.0% [+6.7%, +15.3%]. The baseline is stronger with the long windows and the cross-service increment is smaller; the two go together here, and no mechanism is tested. For B2 the pattern is the other way round (-0.4% [-1.3%, +0.6%] and +2.3% [+1.4%, +3.1%]). The registration noted that the long windows are denser at later origins: among the S3 origins, retail rows in the 60 to 180-day window go from 50,954,826 at origin 1235 to 91,213,332 at origin 1292. The raw counts were not normalised, and we do not test whether this explains the gap between validation and test.

### Who carries the A1 gain

Table 12 splits r_L by cohort on the test (descriptive, outside Holm).

| Outcome | All users | Naive | Never | Lapsed | True-first |
| --- | --- | --- | --- | --- | --- |
| A1 | +3.8% [-1.0%, +8.8%] | +17.9% [+14.1%, +22.4%] | +50.5% [+39.9%, +66.6%] | +3.4% [-2.1%, +9.4%] | +6.3% [+0.7%, +12.7%] |
| B1 | +3.7% [+1.9%, +5.3%] | +23.5% [+16.5%, +33.2%] | +21.7% [+8.1%, +37.9%] | +19.5% [+9.5%, +36.3%] | +3.7% [+1.8%, +5.4%] |
| B2 | +5.5% [+4.3%, +6.8%] | +21.6% [+12.1%, +34.8%] | +58.9% [+4.4%, +122.2%] | +21.7% [+11.9%, +35.6%] | +4.8% [+3.4%, +6.1%] |

*Table 12. r_L by cohort, locked test, seed 17. Never and lapsed split the naive cohort; true-first removes users with an order of the target kind before day 1082.*

The A1 gain is smaller once the user's own longer retail history is in the baseline: 4.6 points below the gain without the long lookback, though that difference is not determined (interval [-8.9, +0.3]). The signal stays large for users with no retail history ever: +50.5% [+39.9%, +66.6%], against +44.5% [+38.0%, +52.5%] for the same cohort in the 60-day core design (Table 13). For lapsed users, who had earlier retail history, the long-lookback value is near zero in point value (+3.4% [-2.1%, +9.4%], the interval contains 0), where the core 60-day design gave +17.7% [+6.7%, +30.3%] (Table 13). One hypothesis, not tested: what the other services told us about lapsed users is also visible in their own longer retail history, which both arms now see. On the true-first population r_L is +6.3% [+0.7%, +12.7%].

### Do left-censored labels explain the core gain? (E0b)

E0b re-analyses the saved core LightGBM predictions with returning users removed from both arms (true-first). It trains no model and is not new test evidence, because the test was read before; it is a descriptive check, read by the interval against 0 only.

| Outcome | Core r, all users | True-first | Naive, true-first | Never | Lapsed |
| --- | --- | --- | --- | --- | --- |
| A1 | +10.5% [+6.4%, +15.2%] | +11.9% [+7.0%, +17.5%] | +42.4% [+36.2%, +49.3%] | +44.5% [+38.0%, +52.5%] | +17.7% [+6.7%, +30.3%] |
| B1 | +2.6% [+1.3%, +3.9%] | +2.7% [+1.2%, +4.1%] | +7.3% [-2.5%, +18.9%] | +3.0% [-10.6%, +15.2%] | +16.6% [-7.8%, +49.6%] |
| B2 | +2.0% [+1.2%, +2.8%] | +2.1% [+1.1%, +3.0%] | +12.5% [-7.4%, +24.7%] | -5.9% [-26.4%, +76.8%] | +3.1% [-13.7%, +13.7%] |

*Table 13. The core Q2 to Q5 gain on the true-first population and on the never and lapsed cohorts, locked test (LightGBM, saved predictions).*

On the test the core A1 gain is +11.9% [+7.0%, +17.5%] for true-first users, against +10.5% [+6.4%, +15.2%] for all, and +42.4% [+36.2%, +49.3%] for naive true-first users. Left-censored labels do not explain the core gain. On validation the same check gives +8.3% [+3.9%, +12.3%] against +7.7% [+3.9%, +10.9%]. In the core, never users gain +44.5% [+38.0%, +52.5%] and lapsed users +17.7% [+6.7%, +30.3%], a difference of +26.8 points [+12.5, +40.4].

### Reviews, receipts and pseudo-sectors

**Reviews.** A review is a rating of a brand, with no item and no category. They are rare: 75,814 of the 7,275,364 A1 test rows have a review in the window. In the long-lookback booster, the review columns hold 1.4% of the total gain for A1. In the source lattice below, reviews have a Shapley share of 7.6% for A1 and slightly negative shares for B1 (-2.1%) and B2 (-4.3%). Reviews add little.

**Receipts (descriptive).** A receipt is an item line of a purchase, with a transaction, an approximate item id, a price and a count. The block R (55 columns, 7, 30 and 60 days) is added to Q5 + P, so r_R = AP(Q5 + P + R) / AP(Q5 + P) − 1 reads receipts on top of payments. As in X5, a leakage check came first: a receipt matched to the retail catalogue just before an order could be the receipt of the order itself. On train origins only, with no model, 24.77% of A1 positives and 12.34% of negatives had such a receipt in the 24 h before the cutoff, a risk ratio of 2.01 [1.92, 2.09]. That is below the registered switch rule (ratio at least 3 with lower bound at least 2), so R stayed the primary block and R_nocat, which removes every row matched to the retail or marketplace catalogue, is the sensitivity arm.

| Outcome | R (primary), test | R_nocat (sensitivity), test | R (primary), val | R_nocat (sensitivity), val |
| --- | --- | --- | --- | --- |
| A1 | +3.8% [-0.5%, +7.5%] | +5.4% [+2.2%, +8.6%] | +1.8% [-1.2%, +5.3%] | +5.0% [+2.4%, +7.7%] |
| B1 | -0.2% [-1.8%, +1.2%] | +2.5% [+0.9%, +4.1%] | +0.6% [-1.4%, +3.1%] | +0.7% [-1.3%, +2.6%] |
| B2 | +0.4% [-0.3%, +0.9%] | +0.6% [-0.0%, +1.2%] | +0.8% [+0.2%, +1.4%] | +1.0% [+0.4%, +1.6%] |

*Table 14. Receipts on top of Q5 + P (XGBoost-GPU), seed 17; p unadjusted, no "adds value" claim.*

For A1 the primary block is inconclusive on the test (+3.8% [-0.5%, +7.5%]) and on validation (+1.8% [-1.2%, +5.3%]). The sensitivity arm is positive on both, +5.4% [+2.2%, +8.6%] on the test and +5.0% [+2.4%, +7.7%] on validation. We have no explanation, and the pattern is descriptive. One hypothesis, not tested: receipt rows matched to the catalogue overlap with the retail history that L already holds, so the rows that remain carry the non-redundant part.

**Pseudo-sectors (no gain).** The brands with an embedding were grouped into 32 clusters of embedding space (no label used, no sector name claimed), and counts and sums of payments per cluster were added to Q5 + P. On the test, r_S is +0.2% [-2.3%, +2.2%] for A1, -0.4% [-2.0%, +1.0%] for B1 and -0.6% [-1.2%, -0.1%] for B2; on validation they are -1.8% [-3.5%, +0.4%], -1.6% [-3.6%, +0.4%] and +0.3% [-0.1%, +0.8%]. The A1 and B1 intervals contain 0 and the B2 test value is slightly negative; all are practically equivalent by the 90% rule.

### Which sources share the gain? (E4)

The lattice fits every subset of five source units on top of Q2L (96 fits with the tuned configuration of the full model; one seed) and computes exact Shapley values of AP. The units are the other two services (each with its long windows), reviews, payments and receipts. The values are conditional on the shared activity block, and the lattice selects nothing.

| Unit | Test share | Val share | Test Shapley value [95% CI] |
| --- | --- | --- | --- |
| U1 marketplace | 9.0% | 16.7% | +0.00031 [-0.00021, +0.00092] |
| U2 offers | 10.0% | 32.5% | +0.00034 [-0.00031, +0.00092] |
| U3 reviews | 7.6% | 5.5% | +0.00026 [-0.00004, +0.00058] |
| U4 payments | 32.2% | 13.9% | +0.00111 [+0.00043, +0.00184] |
| U5 receipts | 41.3% | 31.4% | +0.00142 [+0.00074, +0.00211] |

*Table 15. A1, share of the total AP difference between the full set and the base Q2L by unit (test AP 0.02159 to 0.02503), and the test Shapley value with its 95% CI.*

On the test the A1 shares are receipts 41%, payments 32%, offers 10%, marketplace 9% and reviews 8%. On the test, payments and receipts are the most redundant pair (Shapley interaction index -0.000915, the lowest of the ten pairs); on validation receipts overlap most with offers (-0.000709) and then with payments (-0.000579). The attribution is not stable between validation and test: the offers share goes from 32% to 10%. It is descriptive. It describes a different model from the core (long windows, payments and receipts are in), so these shares are not comparable with the transfer results of section 06. The B1 and B2 shares are in the technical report.

### Do the seeds agree?

| Seed | AP Q2 | AP Q2L | AP Q5 | AP Q5L |
| --- | --- | --- | --- | --- |
| 17 | 0.01976 | 0.02292 | 0.02142 | 0.02378 |
| 23 | 0.02028 | 0.02102 | 0.02157 | 0.02415 |
| 42 | 0.01930 | 0.02035 | 0.02159 | 0.02353 |

*Table 16. A1, AP by seed on the test (XGBoost-GPU). Seed 17 is the headline; seeds 23 and 42 are robustness only and no r_L is computed from them.*

Reported as it stands: the A1 baseline Q2L is 0.02292 at seed 17, the headline seed, against 0.02102 at seed 23 and 0.02035 at seed 42, while Q5L moves less (0.02378, 0.02415, 0.02353). Across seeds the baseline AP ranges from 0.02035 to 0.02292, a spread wider than the +5% MME. By the registration, seeds 23 and 42 are descriptive only. The headline stays seed 17 and is inconclusive, and we do not compute another r_L from the other seeds.

### What X6 does not show

- The learner is XGBoost-GPU, not the core LightGBM. X6 is read against its own arms and does not change the core claim; LightGBM Q5 stays the scorer handed to Article 2.
- The A1 result with a long lookback is inconclusive on the test; the validation result did not replicate and is not a claim.
- Receipts, pseudo-sectors, the lattice and the cohort splits are descriptive. The receipts pattern is unexplained, and its hypothesis is untested.
- E0b is a re-analysis of an already read test. The B2 label audit is weak, because the offers history is short.
- Everything is one ecosystem and a predictive association, not a statement about why users adopt or what an intervention would do.

## 11 Key takeaways

::: takeaways
**What worked**

1. A pre-registered, leakage-controlled design measured the cross-domain gain at +10.5% [+6.4%, +15.2%] for the first retail order, with the lower bound above the minimal meaningful effect.
2. The gain is concentrated where a user has no retail history (+40.1% [+34.7%, +46.5%]), comes mainly from the offers service, and lies in the composition of source events rather than their volume.
3. The direction holds under two other learner classes on validation and under a sequence model that reads all services.
4. Order adds little: a bag of events carries most of what the sequence models read.
5. Left-censored labels do not explain the core gain: on users with no retail order before day 1082 it is +11.9% [+7.0%, +17.5%]. With a long lookback the signal stays large for users with no retail history ever (+50.5% [+39.9%, +66.6%]).

**What still falls short**

1. One ecosystem confirms the result. The Zvuk to MegaMarket replication is inconclusive and its models are near random; payments are T-ECD data, not a new dataset; a second cross-service dataset (X3) is not done.
2. The marketplace and offers gains are below the minimal meaningful effect, and the B1 gain is fragile: its sign flips in three smaller calendars, the validation-refit interval touches 0, and under TabM and XGBoost its interval contains 0.
3. Sensitivity calendars use 20% of users, so several A1 cells there are inconclusive. The cohort finding was discovered on validation, the newer-user stratum has 285 positives, and the matched-budget analysis is a small subpopulation.
4. The learner study is validation-only, with no confirmatory holdout, and the source-importance analysis explains the model, not behaviour.
5. The sequence comparison used fewer tuning trials than the tabular models and tokens without amounts or prices, so it does not show that sequence models cannot help.
6. The payments gain is weaker: its lower bound is below the minimal meaningful effect, validation was inconclusive, and the schema has only anonymised price and brand.
7. With a long lookback on both sides the A1 gain on the test is +3.8% [-1.0%, +8.8%], inconclusive; the validation value (+9.1% [+4.7%, +13.6%]) did not replicate. The A1 gain is smaller once the user's own longer retail history is in the baseline (4.6 points below the gain without the long lookback; interval [-8.9, +0.3], not determined), and for lapsed users it is near zero in point value (+3.4% [-2.1%, +9.4%]).
8. Reviews add little and pseudo-sectors nothing. The receipts pattern (primary block inconclusive, sensitivity arm +5.4% [+2.2%, +8.6%]) is unexplained, and the split of the gain between sources is descriptive and unstable (offers 32% on validation, 10% on the test). Across seeds the A1 baseline AP ranges from 0.02035 to 0.02292, a spread wider than the +5% minimal meaningful effect.
:::

::: callout Practical conclusion
In T-ECD, adding source-service volume and event composition to activity and target history is worth +10.5% AP on the first retail order in the 60-day design, and much more for users with no retail history. With a long lookback on both sides the A1 gain on the test is inconclusive (+3.8% [-1.0%, +8.8%]); it stays large for users with no retail history ever. The sequence and deep tabular models tried here did not beat the tabular model, so LightGBM Q5 stays the scorer handed to Article 2.
:::

::: callout Scope of inference
Results are predictive associations on observational data from one confirmed ecosystem. They do not show that cross-domain behaviour brings adoption about or that an intervention would change it, they are not evidence about other platforms, and the B1 and B2 gains are not claimed to matter in practice. No direction is claimed for the marketplace source on A1. In section 10 only the long-lookback contrast E1 is confirmatory; the receipts, pseudo-sector, lattice and cohort results are descriptive.
:::

## Status and provenance

::: status
The design is frozen at tag `a1-prereg`; the learner study has its own registration (`a1-x4-prereg`) and a futility amendment, and the payments study has `a1-x5-prereg` with an amendment (`a1-x5-amend1`) that registers the leakage check before any result, and the long-lookback study has `a1-x6-prereg`, registered on 10 December 2026 before any X6 result. Core results are tagged `a1-v1.0`. The X6 registration records one dated deviation (12 December 2026): a reader fix in the label-audit stage, with no change to any analysis or number. Deviations from the plan, with dates, are recorded in the registration files under [`docs/prereg/`](https://github.com/anhnd3/cross-service-reco-signal-to-uplift/tree/main/docs/prereg) in the repository, not listed here. Every number in this article is copied from a committed report under `docs/results/` and checked by regression tests; the full technical report is `docs/articles/01-signal/technical_report.md`.
:::

## References

1. van Houwelingen, H. C. (2007). Dynamic prediction by landmarking in event history analysis. *Scandinavian Journal of Statistics* 34(1), 70-85. DOI 10.1111/j.1467-9469.2006.00529.x.
2. Allison, P. D. (1982). Discrete-time methods for the analysis of event histories. *Sociological Methodology* 13, 61-98.
3. Singer, J. D., Willett, J. B. (1993). It's about time: using discrete-time survival analysis to study duration and the timing of events. *Journal of Educational Statistics* 18(2), 155-195. DOI 10.3102/10769986018002155.
4. Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: an analysis and review. *International Journal of Forecasting* 16(4), 437-450. DOI 10.1016/S0169-2070(00)00065-0.
5. López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley, chapter 7.
6. Kaufman, S., Rosset, S., Perlich, C., Stitelman, O. (2012). Leakage in data mining: formulation, detection, and avoidance. *ACM TKDD* 6(4), article 15. DOI 10.1145/2382577.2382579.
7. Gusak, D., Volodkevich, A., Klenitskiy, A., Vasilev, A., Frolov, E. (2025). Time to split: exploring data splitting strategies for offline evaluation of sequential recommenders. *RecSys '25*. arXiv 2507.16289.
8. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., Liu, T.-Y. (2017). LightGBM: a highly efficient gradient boosting decision tree. *NeurIPS 2017* (Advances in Neural Information Processing Systems 30).
9. Chen, T., Guestrin, C. (2016). XGBoost: a scalable tree boosting system. *KDD '16*, pp. 785-794. DOI 10.1145/2939672.2939785.
10. Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., Gulin, A. (2018). CatBoost: unbiased boosting with categorical features. *NeurIPS 2018* (Advances in Neural Information Processing Systems 31), pp. 6638-6648.
11. Grinsztajn, L., Oyallon, E., Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on tabular data? arXiv 2207.08815.
12. Erickson, N., et al. (2025). TabArena: a living benchmark for machine learning on tabular data. *NeurIPS 2025*, Datasets and Benchmarks Track. arXiv 2506.16791.
13. Gorishniy, Y., Kotelnikov, A., Babenko, A. (2025). TabM: advancing tabular deep learning with parameter-efficient ensembling. *ICLR 2025*. arXiv 2410.24210.
14. Cho, K., van Merrienboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., Bengio, Y. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. *EMNLP 2014*, pp. 1724-1734. DOI 10.3115/v1/D14-1179.
15. Hidasi, B., Karatzoglou, A., Baltrunas, L., Tikk, D. (2016). Session-based recommendations with recurrent neural networks. *ICLR 2016*. arXiv 1511.06939.
16. Kang, W.-C., McAuley, J. (2018). Self-attentive sequential recommendation. *ICDM 2018*, pp. 197-206. arXiv 1808.09781.
17. Park, C., Kim, T., Choi, T., et al. (2023). Cracking the code of negative transfer: a cooperative game theoretic approach for cross-domain sequential recommendation (SyNCRec). *CIKM 2023*. arXiv 2311.13188.
18. Bian, Q., de Carvalho, M. V., Li, T., Xu, J., Fang, H., Ke, Y. (2025). ABXI: invariant interest adaptation for task-guided cross-domain sequential recommendation. *WWW '25*. arXiv 2501.15118.
19. Samra, A., Sukhorukov, N., Grishanov, A., Vasilev, A., Frolov, E. (2026). Cross-domain sequential recommendation with representation-level user transfer (FLADRec). *CIKM '26*. arXiv 2610.35550.
20. de Vries, K. J., Radha, M., de Jong, M. (2026). SOHET: sequence of heterogeneous events transformer with self-supervised pre-training. arXiv 2606.21356.
21. Babkin, A., Nikiforova, A., Liakhnovich, K., Kurdun, M., Lashinin, O., Ananyeva, M. (2026). Perseus: a demo of modular personalization over heterogeneous event sequences. *RecSys '26* (demo). DOI 10.1145/3773078.3841295. Code: github.com/perseus2026/perseus (Apache-2.0).
22. Liakhnovich, et al. (2026). T-ECD. KDD '26, pp. 9382-9391. DOI 10.1145/3770855.3817588.
23. Wolpert, D. H. (1992). Stacked generalization. *Neural Networks* 5(2), 241-259. DOI 10.1016/S0893-6080(05)80023-1.
24. van der Laan, M. J., Polley, E. C., Hubbard, A. E. (2007). Super learner. *Statistical Applications in Genetics and Molecular Biology* 6(1). DOI 10.2202/1544-6115.1309.
25. Braithwaite, D. T., et al. (2025). Your spending needs attention: modeling financial habits with transformers (nuFormer). Presented at the Machine Learning in Finance workshop at KDD 2026. arXiv 2507.23267.
26. Relvas, C. E. M., Bernardo, G. di G. (2026). How much do foundation models add to gradient boosting on financial event sequences? (TBS). arXiv 2611.18914.
27. Hollmann, N., et al. (2025). Accurate predictions on small data with a tabular foundation model. *Nature* 637, 319-326. DOI 10.1038/s41586-024-08328-6.
28. Qu, J., Holzmüller, D., Varoquaux, G., Le Morvan, M. (2025). TabICL: a tabular foundation model for in-context learning on large data. *ICML 2025*. arXiv 2502.05564.
29. Osin, D., Udovichenko, I., Moskvoretskii, V., Shvetsov, E., Burnaev, E. (2024). EBES: easy benchmarking for event sequences. arXiv 2410.03399.
30. Mollaev, D., Kostin, A., Postnova, M., Karpukhin, I., Kireev, I., Gusev, G., Savchenko, A. (2025). Multimodal banking dataset: understanding client needs through event sequences. *KDD 2025*. arXiv 2409.17587.
31. Davis, J., Goadrich, M. (2006). The relationship between precision-recall and ROC curves. *ICML 2006*, pp. 233-240. DOI 10.1145/1143844.1143874.
32. Saito, T., Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE* 10(3), e0118432. DOI 10.1371/journal.pone.0118432.
33. Efron, B., Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman and Hall.
34. Field, C. A., Welsh, A. H. (2007). Bootstrapping clustered data. *Journal of the Royal Statistical Society, Series B* 69(3), 369-390. DOI 10.1111/j.1467-9868.2007.00593.x.
35. Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6(2), 65-70.
36. Lakens, D. (2017). Equivalence tests: a practical primer for t tests, correlations, and meta-analyses. *Social Psychological and Personality Science* 8(4), 355-362. DOI 10.1177/1948550617697177.
37. Nosek, B. A., Ebersole, C. R., DeHaven, A. C., Mellor, D. T. (2018). The preregistration revolution. *PNAS* 115(11), 2600-2606. DOI 10.1073/pnas.1708274114.
38. Akiba, T., Sano, S., Yanase, T., Ohta, T., Koyama, M. (2019). Optuna: a next-generation hyperparameter optimization framework. *KDD '19*, pp. 2623-2631. DOI 10.1145/3292500.3330701.
39. Shevchenko, V., et al. (2024). From variability to stability: advancing RecSys benchmarking practices (Zvuk and MegaMarket datasets). KDD '24, arXiv 2402.09766.
