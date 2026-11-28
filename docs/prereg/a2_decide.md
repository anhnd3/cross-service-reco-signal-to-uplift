# Preregistration: Article 2 (Decide)

Commit this file before `csr decision e2-2 --stage test` (the CLI refuses otherwise).
Everything below is fixed on validation origins; test origins 182, 189, 196 are scored once.

## Inputs (frozen)

| Item | Value |
| --- | --- |
| Scores | `artifacts/runs/<a1_run_id>/preds.parquet` from tag `a1-signal-v1.0`, primary model of article 1, seed 0 |
| Label | `label_strict`, H = 14 days |
| Origins | val 154/161/168, gap 175, test 182/189/196 |
| Score scale | logit (raw_score=True), corrected by `ln(neg_w)` |
| Criteo (E2.8) | `configs/datasets/criteo.yaml`: split 60/20/20 stratified by (treatment, visit), seed 20261128 shared with article 3, sha256 checked first |

## Hypotheses

| ID | Estimand | Claim rule |
| --- | --- | --- |
| H-D1 (primary) | NU-area(D2) - NU-area(D0*), 20 log-spaced r in [0.01, 0.5], test origins averaged equally | 95% CI (paired cluster bootstrap by user, B = 1000) above 0. Practically meaningful if the point estimate is at least 0.01 |
| H-D1b | NU-area(D2) - NU-area(D1t) | Reported with CI and Holm-adjusted p; no directional claim (prior: near 0 without drift) |
| H-D2 | (a) ECE of D2 vs raw per test origin; (b) NU-area(D2r) - NU-area(D2) | (b) CI above 0 after Holm. A CI below 0 is reported as "recalibration hurt" |
| H-D3 | RLCD-style head vs CE head, both temperature-scaled, 3 seeds, same early stopping | "RLCD helps" only if NU-area and log loss both improve with CI above 0 after Holm; "no difference" if the NU-area CI sits inside +-0.005 |
| H-D4 | Realised FDP of conformal selection per (target, test origin), alpha in {0.1, 0.2, 0.3} and break-even | "Holds under time shift" if the upper CI of mean(FDP - alpha) is at most 0.02 |

Holm family: H-D1b, H-D2(b), H-D3, and the E2.9 contrast. The primary H-D1 is tested alone.

## Fixed choices

- Calibrator anchor: chosen among platt, temperature, beta, isotonic by leave-one-origin-out log loss on val; per target, pooled when a target has fewer than 200 positives on val.
- D0*: the best of top-K per user (K = 1, 3) and top-q per target (q = 1, 5, 10%) by NU-area on val.
- D1t: one raw-score cut per (target, r), tuned on val.
- D2r: refit on the latest origin with t + H <= decision origin.
- D3: capacity 5% of users per (target, origin).
- D5: alpha = 1 - p*(r), calibration set = val rows of the same target.
- Track M promotion needs PG1-PG5 on val (deep-dive doc, section 6.3) before test opens.

## Gate G-D

If the CI of H-D1 contains 0 across the whole r grid and H-D3 is "no difference", article 2
becomes a section "From scores to decisions" of article 1, and the tau threshold moves to article 3.

## Deviations

Log any change after commit here, with date and reason. Results on test are reported either way.
