# Pre-registration addendum X4 — non-sequential learner classes (val only)

**Status: registered 2026-12-04, before any X4 result exists.** Frozen means: this file and the dependency changes are committed, the annotated tag `a1-x4-prereg` is put on that commit, and only then can any X4 arm be run on real data. After the tag only dated entries under "Deviations" may be added. `docs/prereg/a1_signal.md` is frozen at `a1-prereg` and is **not edited** by this addendum.

- Parent: `docs/prereg/a1_signal.md` (tag `a1-prereg`), section 8 (X1 implementation record, commit a6feb09). Plan sections 35 and 36.
- X4 cannot change the primary comparison, the locked test, or any claim of the core v1.0. It is a val-only extension.
- Data touched: T-ECD Small, train origins 1150 to 1220, inner-val {1213, 1220}, val {1235, 1242, 1249}. **The locked test (1264 to 1292) is not read.** The gap origin 1256 is read only under section 8.
- Before the tag, the only things run were feasibility probes on **synthetic data** (section 9): device, VRAM, host RSS and wall time. No AP, AUC, loss or any other metric was computed, printed or saved, and no val, gap or test origin was read.

## 1. Purpose and the two readings

The core shows that cross-domain behaviour adds to target-domain history inside LightGBM. X4 asks the same question of learners with a different inductive bias, and measures how far the best tabular learner can go. These are two readings and they are never merged:

1. **Robustness of the gain (r_L).** For a learner L, `r_L = AP_Q5(L) / AP_Q2(L) - 1`. If r_L is positive for MLP ensembles and in-context learners as well, the claim "the signal is in the data, not in LightGBM" is stronger. Each arm L is trained twice, once on Q2 and once on Q5 features (the registry sets of the core), with the same protocol and tuning budget.
2. **Ceiling for article 2.** `c_L = AP_Q5(L) / AP_Q5(LGBM) - 1`, the Q5 scorer against the LightGBM Q5 of the main val run. It selects the scorer used in article 2 (Decide); it says nothing about whether the cross-domain signal exists.

Expectation, written before any result: after tuning and ensembling, MLP-class learners and GBDT variants are near LightGBM (|c_L| of a few percent, below the MME of +5%). The main value of X4 is to answer "were newer model classes tried" and to choose a scorer for article 2.

## 2. Arms, devices, and what is explicitly dropped

All devices are GPU. Anything that must run on the CPU (parquet reads, polars feature joins, the ensemble weights) runs with `POLARS_MAX_THREADS=6 OMP_NUM_THREADS=6 nice -n 19`. **No LightGBM and no CatBoost is run on any device for X4.**

| # | Arm | Class | Device / library | Status after the feasibility probes |
| --- | --- | --- | --- | --- |
| P1 | **TabM** (Q2, Q5; Q6 is the X1 study) | parameter-efficient MLP ensemble | torch, X1 spec | kept |
| P1 | **XGBoost** (Q2, Q5) | GBDT | `device="cuda"`, `tree_method="hist"`, xgboost 3.4.1 | kept; sm_120 verified |
| P2 | **RealMLP** (Q2, Q5) | MLP with strong defaults | pytabkit 1.8.0, `device="cuda"` | kept; needs NaN imputation + flags |
| P3 | **TabICLv2** (Q2, Q5) | tabular foundation model, in-context | tabicl 2.2.1, checkpoint `tabicl-classifier-v2-20260212.ckpt`, BSD-3 | kept with a **50k-row** context, not 100k (section 9) |
| P3 | XGBoost variants (Q5 only, reading 2 only): per-cohort model; `rank:map` with group = origin; focal-weighted objective; k-means cluster features | GBDT variants | XGBoost GPU; k-means in torch on GPU | kept |
| P2 | **Ensemble** of the arms above | ensemble | CPU, seconds | kept; **LightGBM and CatBoost are not members** (section 5) |
| X1 | SASRec and the rest of X1 | sequence | torch | runs last, after X4 (section 10) |

Out of scope, with reasons: **TabPFN-2.5 / 3.x** (weights are non-commercial; the model is designed for about 50k rows; the newer versions need more than the 16 GB of VRAM available); **CatBoost GPU** (a different model from the locked CPU CatBoost, not needed for X4); any CPU LightGBM variant (plan 36.1).

### Arm definitions

- **TabM.** Exactly the X1 implementation record (TabM-mini, k = 32 members, per-member input scaling, quantile preprocessing with NaN flags; search space and probe configuration as in `a1_signal.md` section 8). It is run **before SASRec** inside the X1 stream. The X1 study (Q6, 3 outcomes) is unchanged; X4 adds Q2 and Q5 studies (3 outcomes each) with the same code, space and trial rule, because r_TabM needs both.
- **XGBoost.** Binary logistic, `device="cuda"`, `tree_method="hist"`, `QuantileDMatrix`, early stopping by macro AP of the inner-val origins (checkpoint every 25 rounds, patience 6 checkpoints, at most 2,000 rounds). Missing values are native.
- **RealMLP (RealMLP_TD_S_Classifier).** pytabkit 1.8.0 refuses NaN in continuous columns (verified in the probe). Preprocessing: impute with the train median of each column and add one NaN flag per column (330 input columns for Q5), fitted on train rows only. The train table is already negative-subsampled by the pipeline (`neg_w = 0.1`, before the joins), so no sample weights are needed by any arm.
- **TabICLv2.** `TabICLClassifier(device="cuda", n_estimators=4, batch_size=1, kv_cache="kv")`. Context: **all positives of the S2 train table plus randomly sampled negatives (seeded), at most 50,000 rows.** Query rows are scored in chunks of at most 5,000 (one call with 50k query rows needs 23 GB of host RAM: section 9). No gradient training. Because scores are used only inside (target, origin) rankings, the context prior does not matter for AP.
- **XGBoost variants** (Q5 features only; each is compared with XGBoost Q5 as its base and with LightGBM Q5 for reading 2):
  - *per-cohort*: separate models for the `naive` cohort and the aware cohort (cohort definition of the core), trained on the rows of the cohort, hyperparameters of the tuned XGBoost Q5 of the same outcome, number of rounds re-chosen per cohort on inner-val;
  - *rank:map*: objective `rank:map`, `group = origin` (rows sorted by origin; one group per (target, origin) in train); own parameters `lambdarank_pair_method` in {topk, mean}, `lambdarank_num_pair_per_sample` in {1, 2, 4, 8}; other parameters from the tuned XGBoost Q5;
  - *focal-weighted objective*: custom objective with gradient `(1 - p_t)^g * (p - y)` and Hessian `max((1 - p_t)^g * p * (1 - p), 1e-6)`, a focal-weighted logistic **surrogate** and not the exact focal-loss derivatives; g in {0.5, 1, 2, 3};
  - *k-means features*: k-means in torch on the GPU (seeded `torch.Generator`, 20 iterations, k in {16, 64}) on standardised Q5 feature vectors (train median, NaN to 0, clipped at the train 0.1% / 99.9% quantiles), fitted on train rows only; cluster id and the distance to the nearest centroid are appended to Q5.
  - Variants inherit the tuned XGBoost Q5 hyperparameters; only the variant's own parameters (listed) are chosen on inner-val, each variant within 0.25 GPU-hours. This is a declared exception to tuning parity (section 3).
- **Ensemble.** Section 5.

## 3. Search spaces, budgets and tuning parity

Tuning protocol for every tuned arm (as in the core and X1): Optuna TPE, **seed 17**, objective = macro AP over the inner-val origins {1213, 1220}, models fitted on inner-train (origins 1150 to 1192) of the S2 train table, **trial 0 = the probe configuration** (the configuration used in the synthetic feasibility probe, `scripts/x4_probe.py`). One study per (arm, outcome, feature set), outcomes A1, B1, B2, feature sets Q2 and Q5.

**Tuning parity (declared up front).** Every tuned arm gets **50 TPE trials or 0.5 GPU-hours per study, whichever is reached first**; the same rule for all arms. The LightGBM reference used 50 trials per study (275 to 331 s of CPU per Q2 or Q5 study). The number of completed trials and any cap hit are reported per study.

| Arm | Search space (log = log scale) | Trial 0 (probe configuration) | Budget |
| --- | --- | --- | --- |
| XGBoost | eta log [0.02, 0.2]; max_depth int [3, 10]; min_child_weight log [1, 500]; subsample [0.4, 1.0]; colsample_bytree [0.3, 1.0]; reg_lambda log [1e-3, 100]; reg_alpha log [1e-4, 10]; gamma log [1e-3, 10]; max_bin {128, 256} | eta 0.1, depth 8, min_child_weight 5, subsample 0.8, colsample_bytree 0.8, lambda 1, alpha 0, max_bin 256, 200 rounds | 6 studies; at most 3 GPU-h in total |
| TabM | as X1: lr log [3e-4, 3e-3]; width {128, 256, 512}; blocks {1, 2, 3}; dropout [0, 0.4]; batch {1024, 2048}; patience 3, at most 20 epochs | lr 1e-3, width 256, 2 blocks, dropout 0.1, batch 1024 | 6 studies (Q2, Q5); at most 3 GPU-h in total, on top of the X1 Q6 budget |
| RealMLP | lr log [0.005, 0.15]; wd log [1e-4, 0.1]; p_drop [0, 0.4]; hidden_width {128, 256, 512}; n_hidden_layers {2, 3, 4}; batch_size {512, 1024, 2048}; num_emb_type {none, pbld}; ls_eps [0, 0.1]; n_epochs at most 256, early stopping on inner-val | pytabkit `RealMLP_TD_S` defaults with batch_size 1024 (the configuration of the probe) | 6 studies; at most 3 GPU-h in total |
| TabICLv2 | no Optuna: scoring the inner-val is too expensive (about 11 min per full pass). A fixed grid of 4 configurations: context in {25k, 50k} x n_estimators in {4, 8}, scored on a **25% user sample of inner-val** (users with `uhash_v1` bucket in the lowest quarter), objective macro AP | context 50k, n_estimators 4, kv cache, chunk 5,000 | 6 studies x 4 configs; at most 2 GPU-h for the grid |
| Variants | own parameters only (section 2) | defaults of the base | 0.25 GPU-h per variant per outcome |

Declared cost estimates (from section 9, to be compared with the measured cost, which is reported): XGBoost about 0.5 GPU-h in total, TabM 3, RealMLP 1 to 3, TabICL grid under 2 and final scorings about 4.6 (cap 7 in total), variants about 1 to 2, bootstrap under 0.5. The total is below 20 GPU-hours.

## 4. Final fits, reference, and the bootstrap

- **Final fits.** Seeds **17, 23 and 42**, trained on the S2 train table with all train origins 1150 to 1220 and the number of rounds or epochs chosen on inner-val (as in the core and in X1), scored on the val origins **1235, 1242 and 1249**. Tier: **S3 (all users, about 4.2 M rows for A1)**. If a scoring would exceed the cap of its stage, the arm is scored on the S2 users (`uhash_v1 < 20`) and the LightGBM reference is the **same rows** of the existing S3 predictions, restricted to the same users; the tier used is stated next to every number. Seed 17 is the headline; seeds 23 and 42 are robustness only (as in the core). TabICL "seeds" are context samples.
- **LightGBM reference.** The existing predictions of the main val run `20261129-140148_a1-ladder-s3_96808d5` (`preds.parquet`: models `lightgbm` = Q5 and `lightgbm_act_tgt` = Q2, seed 17, val origins 1235, 1242, 1249). **No retraining.** Every arm must score exactly the same (user, target, origin) rows as the reference (a hard assertion on the key set before any comparison). The LightGBM reference exists for seed 17 only, so seeds 23 and 42 of the arms are compared with the same seed-17 reference.
- **Metric and inference.** Macro PR-AUC over (target, origin) with weights = number of positives; 1,000 paired user-cluster bootstrap replicates; percentile 95% CI; classification as in `a1_signal.md` section 1 (MME = +5% relative; for reading 2, "better than LightGBM" additionally needs `c_L >= delta_min = 6.4%` as in X1). Also reported: r_L and c_L in the naive cohort, and `r_L - r_LGBM` in percentage points with its CI (descriptive, outside Holm).
- **GPU bootstrap, a reimplementation.** For X4 the bootstrap runs in torch on the GPU (plan 36.2): replicate multiplicities from `torch.Generator(device="cuda")` with a fixed seed (17), AP computed by weighted cumulative sums on the per-group sorted scores (ties as one threshold, as in `core/eval/boot.py`), all columns and masks on the same resamples. It is a **reimplementation, not the CPU code**, and its random numbers differ from the CPU replicates, so it can agree only within Monte-Carlo error. **Validation gate (run before any X4 arm result is read):** reproduce the existing CPU result of the val comparison A1 Q2 -> Q5 of the main run (`metrics.json`, `effects.steps.primary`: point r = +0.076729, 95% CI [+0.038658, +0.108985], 1,000 replicates, seed 17) from the same `preds.parquet`. Pass if (a) the point estimate equals the CPU value to a relative 1e-6, and (b) each CI endpoint is within 0.10 x the CI width (here 0.0070) of the CPU endpoint. The 0.10 comes from the Monte-Carlo error of a percentile from 1,000 replicates: standard error of the 2.5% or 97.5% quantile about 0.0845 sigma, sigma about width / 3.92, so a difference of two independent estimates has a standard error of about 0.031 width and three of them are about 0.10 width. The check is repeated for 5 GPU seeds, and the spread of the endpoints is reported. If the gate fails, the CPU bootstrap of the core (`core/eval/boot.py`, 8 threads, `nice`) is used instead and the failure is recorded in Deviations.

## 5. Ensemble

- **Members:** the final XGBoost, TabM, RealMLP and TabICL models (Q2 and Q5 separately; Q6 is not used). **LightGBM and CatBoost are not members:** the existing runs hold no inner-val predictions, and retraining them would need the CPU (plan 36.1). The ensemble is therefore a GPU-arm ensemble, and its comparison with LightGBM is a genuine out-of-family comparison.
- **Weights:** non-negative, sum to 1, simplex grid of step 0.1, chosen on the macro AP of the **inner-val {1213, 1220}** with the members fitted on inner-train, then kept fixed for val. Scores are standardised within (target, origin) before the weighted mean (rank average is reported as a fixed alternative with equal weights; it is not selected).
- Dropped members (section 6) are removed from the grid before the weights are chosen.

## 6. Holm families and early stopping

- **Reading 1 (r_L).** Family: arm x outcome for the arms {TabM, XGBoost, RealMLP, TabICL, ensemble} x {A1, B1, B2}, 15 tests of `r_L = 0` (two-sided bootstrap p, Holm). Arms dropped before reading are removed from the family and listed.
- **Reading 2 (c_L).** Family: arm x outcome for {TabM, XGBoost, RealMLP, TabICL, ensemble, 4 XGBoost variants} x {A1, B1, B2}, up to 27 tests of `c_L = 0`, every comparison against LightGBM Q5 of the main run. The variants are in this family only; they have no Q2 counterpart, so they have no r_L.
- **Early stop.** If a **P1** arm has `AP_Q5` more than **10% below** LightGBM Q5 on A1 (point estimate, seed 17, val), the **P2 and P3 arms of the same class are not run** and are removed from the families: TabM (MLP class) -> RealMLP; XGBoost (GBDT class) -> the four XGBoost variants. TabICL and the ensemble have no P1 arm of their own class and are not subject to this rule. The rule is evaluated once, when the P1 arm's final scores exist, and the decision is recorded before the P2 arm starts.
- The reading rule for the classes of r_L and c_L is the classification table of `a1_signal.md` section 1; X4 never states a claim from a CI that contains 0.

## 7. Cost and device reporting

Every stage records wall time, peak RSS and, for GPU stages, peak VRAM and the device in its `manifest.json` (`concurrent = false`: X4 stages run alone, see section 10). Reported per arm: GPU-hours of tuning and of final fits, scoring throughput in rows per second, completed trials. Calibration (ECE and slope) is reported for the XGBoost, TabM and RealMLP arms.

## 8. The gap origin 1256: declared use

Origin 1256 has not been read by anyone. X4 **declares that it may be used once as a small confirmatory holdout**, for **the single best X4 arm against LightGBM Q5**, as a **descriptive** statement only:

- The arm is chosen on val **before** 1256 is touched: the arm with the largest `c_L` on A1 (seed 17, val, among the arms still in the families, the ensemble included). The choice, with the sha256 of the val scores, is committed to the repository before the 1256 features are built.
- One origin only: low power, no Holm, no classification, no claim; the point estimate and the bootstrap CI of `c_L` on A1, B1 and B2 are reported with the sentence "single origin, descriptive".
- **Prerequisite:** the LightGBM Q5 reference at origin 1256 does not exist (the main run scored val only). It is obtained by the **locked retraining of the core** (train 1150 to 1220, the locked tuned parameters of `locked_artifacts.sha256`, seed 17, CPU, same thread count), and the 1256 features need the usual pipeline. That is a CPU LightGBM run, outside the GPU-first rule of plan 36.1, so it runs **only with the explicit decision of the user**, alone, with `run_guarded` limits. Without it, section 8 is dropped and recorded in Deviations; X4 then has no confirmatory holdout.
- If 1256 is not used, nothing else is read at 1256, and the test stays untouched.

## 9. Feasibility probes, measured 2026-12-04 on synthetic data (before the tag)

Machine: WSL2, RTX 5070 Ti 16 GB (sm_120, driver CUDA 13.5), torch 2.11.0+cu128, 40 GB RAM, no swap. Data: **synthetic**, 165 float32 columns (half heavy-tailed counts, about 15% NaN), about 0.5% positives, 1,000,000 training rows for the timing. **No metric of any kind was computed or saved**; the numbers below are device, VRAM, host RSS and time. Script: `scripts/x4_probe.py`; raw output: `docs/prereg/a1_x4_feasibility.json`. All probes ran one at a time under `scripts/run_guarded.py`.

Dependencies added: extra `signal` += `xgboost` (resolved 3.4.1, CUDA 13.3 build; pulls `nvidia-nccl-cu13`) and `pytabkit` (1.8.0); extra `seq` += `tabicl` (2.2.1). `uv lock` and `uv sync --extra signal --extra seq` succeed; torch stays 2.11.0+cu128 (no other package changed version). `uv run pytest -q`: 170 passed, 6 skipped.

| Check | Result |
| --- | --- |
| **XGBoost `device="cuda"` on sm_120** | works; booster device `cuda:0`, GPU utilisation 65 to 95% while training. 1M x 165, depth 8, eta 0.1: **0.024 s per round** (200 rounds in 4.9 s), VRAM 0.7 GB, host RSS 1.9 GB; `QuantileDMatrix` build 4.6 s; predict 300k rows 0.57 s (**522k rows/s**) |
| XGBoost `rank:map`, group = origin | works on GPU; 0.115 s per round (5 times slower than logistic), VRAM 0.5 GB |
| XGBoost focal-weighted custom objective | works; 0.032 s per round (the gradient is computed on the host), VRAM 0.6 GB |
| XGBoost per-cohort model (1/3 of the rows) | 0.010 s per round |
| k-means in torch on GPU (k = 64, 20 iterations, 1M x 165) | 4.0 s, torch peak 1.9 GB (nvidia-smi 0.65 GB over baseline) |
| **RealMLP (pytabkit) on GPU** | works with `device="cuda"`; **refuses NaN**, so inputs are imputed plus one flag per column (330 columns). 1M rows, batch 1024: setup about 17 s (CPU preprocessing), **2.2 s per epoch**; VRAM 4.3 to 8.0 GB, host RSS 7.7 GB (11.5 GB summed with children); predict 200k rows 0.55 s (**360k rows/s**) |
| **TabICLv2, no KV cache, query chunk 5,000** | context 25k: 738 rows/s, VRAM 13.1 GB. Context 50k: 437 rows/s, VRAM 15.5 GB. Context 75k (chunk 1,000): 45 rows/s, VRAM 15.6 GB. **Context 100k: infeasible**, host RSS above the limit (CPU offload of the embeddings; one earlier run reached 46 GB before the guard fired) |
| **TabICLv2, KV cache `"kv"`, chunk 5,000** | context 10k: 5.3k rows/s; 25k: 4.6k rows/s; **50k: 4.2k rows/s, fit VRAM 11.5 GB, predict VRAM +1.1 GB, host RSS 2.0 GB, fit 16 s**; 75k: 3.6k rows/s, fit VRAM 15.9 GB of 16.3 GB, host RSS 13.3 GB (the edge); **100k: infeasible**, host RSS above 20 GB |
| TabICLv2, a single predict call of 50k query rows (context 10k) | host RSS 23 GB, so query chunks of at most 5,000 are mandatory |
| TabICLv2 weights | HuggingFace repo `jingang/TabICL`, license `bsd-3-clause` (metadata read 2026-12-04) |

**Decisions from the probes.**

- **No arm is dropped.** XGBoost, RealMLP, TabM and the variants are feasible on the GPU.
- **TabICLv2 is kept with context 50,000 rows** (VRAM headroom of 5 GB, host 2 GB, 4.2k rows/s). The 100k context of plan 35.3 is infeasible on 16 GB with 40 GB of host RAM and is replaced by a 50k cap; 75k fits only at the edge and is not used. Scoring a full val pass at 4.2k rows/s costs about 17 min for A1 (4.2 M rows), 16 min for B1 and 13 min for B2, so one scoring of the three outcomes is about 46 min, **one seed with Q2 and Q5 about 1.5 GPU-h, three seeds about 4.6 GPU-h**, plus the grid (under 2 GPU-h, section 3). TabICL has a total cap of 7 GPU-h (grid plus final scorings); if seeds 23 and 42 do not fit under it, they are dropped and recorded.
- Cost scales with the real rows: the S2 train table has about 154k rows per study (negatives subsampled), not 1M, so XGBoost trials and RealMLP epochs are several times cheaper than the numbers above; the inner-val scoring (2.7 M rows for A1, 5 s with XGBoost) dominates a trial.
- RAM limits for `run_guarded` (no swap; the poll interval is 0.1 s for TabICL, because its host memory can jump by tens of GB within a second): XGBoost and variants 16 GB, TabM 20 GB (X1: 10 GB for the token stream), RealMLP 20 GB, TabICL 16 GB, bootstrap 12 GB, ensemble 8 GB.

## 10. Run order

One stage at a time, never in parallel with a CPU job while a cost or RSS is being measured (plan 33), each under `scripts/run_guarded.py` with the limit above:

0. GPU bootstrap validation gate (section 4), on existing val predictions, seconds.
1. **TabM** (X1 Q6 study first, then the X4 Q2 and Q5 studies, then final fits), before SASRec.
2. **XGBoost** Q2 and Q5 (tuning, final fits, val scores).
3. **RealMLP** Q2 and Q5. Early-stop rule for the MLP class evaluated after step 1.
4. **TabICL**: the probe configuration (trial 0) and the grid on the 25% inner-val sample, then the final scorings. Dropped if the cap is hit.
5. **Variants** of XGBoost (per-cohort, `rank:map`, focal, k-means), unless the GBDT early-stop rule applies after step 2.
6. **Ensemble** (weights on inner-val), then the Holm families and the report.
7. **SASRec and the rest of X1**.
8. Section 8 (origin 1256), only after the report is written and only with the user's decision on the CPU LightGBM retraining.

Results go to `docs/results/x4_val_report.md`; the report states the tier, the number of trials and cost per arm, both readings with their families, the dropped arms with their reason, and which scorer is proposed for article 2.

## 11. What X4 does not do

No test origin is read. No LightGBM or CatBoost is trained. No tuning on val origins (tuning uses inner-val only). No arm outside the table of section 2. No claim from a CI that contains 0, and no claim about sequence models (X1) from X4.

## Deviations
(append dated entries only)

- **05/12/2026, X4 ran with branch STOP of amendment 1 (b).** Arms run: TabM, XGBoost-GPU and the ensemble of the arms that exist (z-score weighted and rank average), all on val only, tuned on inner-val; the futility check (`x4_s3_futility`, 04/12 22:40) found no P1 arm with c_L >= 0 on any outcome (best c_L = -1.76%, B2), so **RealMLP, TabICLv2 and the XGBoost variants were skipped** (futility; recorded in `artifacts/x4/queue_x4.log` and `artifacts/x4/futility.json`) and the remaining X1 (SASRec, hybrid, GRU-L, Q6 TabM) was skipped as well. Families (section 6) were shrunk to the arms that ran. **Section 8 (gap origin 1256) is deferred** (amendment 1 (a)), so X4 has no confirmatory holdout. No other deviation: the queue log shows every stage on attempt 1, no failure (`lane_x4.failures` is empty), 20:45 to 22:43 on 04/12, and no test origin was read. The report stage was run twice with the same code path (the second time only to add notes to the generator: Holm-floor note, per-cell labels of the cost table, review notes); every number was identical.
