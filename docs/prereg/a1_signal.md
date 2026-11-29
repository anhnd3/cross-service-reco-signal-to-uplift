# Pre-registration — Article 1 (Signal)

Commit this file BEFORE any run with `--split test`. Fill every `TODO`; do not edit after the
test run except to append a dated "Deviations" entry.

- Commit sha at registration: TODO
- Date: TODO

## 1. Primary comparison (H1a)
- Primary model: TODO (LightGBM unless a Track M model passed PG1–PG5 on val, section 6)
- Arms: F_act + F_tgt  vs  F_all, same model, same tuning budget
- Metric: PR-AUC per (target, origin), macro-averaged with weights = #positives, test origins
- Test: paired cluster bootstrap by user, 1,000 replicates; Holm within the ladder; α = 0.05

## 2. Data, label, windows
- Dataset / commit sha / manifest: TODO
- Target level and targets: TODO
- Label: strict; eligibility label: lenient
- W = 60d, B = 60d, H = 14d, g = 12h; origins every 7 days (closed at M1b: docs/protocol/a1_protocol.md)
- Train / val / test origins: calendar `main` in docs/protocol/a1_protocol.md (passes `validate_calendar`)

## 3. Features
- Feature registry hash (F_act, F_tgt, F_src): TODO
- Sequence spec: max_len 200, tokens (domain, action, Δt bucket), same slice [t − W, t − g]

## 4. Promotion gates (Track M, decided on VAL only)
Thresholds must equal `csr.core.eval.gates.GateThresholds`.

| Gate | Threshold |
| --- | --- |
| PG1 correct | leakage suite green incl. sequence canary; ≥ 0.90 × oracle PR-AUC on synthetic; public number reproduced within ±10% relative |
| PG2 fair | same events ≤ t − 12h, eligibility, label, splits; GBDT 50 Optuna trials; DL ≤ 24 GPU-hours incl. tuning; 3 seeds; early stop on val PR-AUC |
| PG3 effective | ΔPR-AUC vs LightGBM F_all ≥ δ_min; 95% CI excludes 0 after Holm in pool |
| PG4 stable | wins ≥ 2/3 val origins; same sign under `confirmed`; no activity decile with Δ < 0 and CI excluding 0; seed SD < Δ/2 |
| PG5 usable | after temperature scaling (fit 1 val origin, eval other 2): ECE and Brier ≤ 1.10 × LightGBM; ≤ 24 GPU-h train; score one origin < 1 h; fits .wslconfig RAM |

- δ_min = max(0.02 × AP(LightGBM F_all, val), 2 × SD over seeds of LightGBM): TODO value
- Promotion result on val (per model, per gate): TODO
- Primary model chosen for H1a: TODO

## 5. Secondary analyses (reported, not used for the headline)
E1.2–E1.11 as in the deep-dive doc, section 7.2. Holm groups: ladder, transfer matrix, pool, family.

## 6. Headline rules (G2)
- CI of ΔPR-AUC excludes 0 and Δ > 0 → "cross-domain behaviour adds X points of PR-AUC beyond activity and target history".
- Otherwise → negative result headline; article still published.

## Deviations
(append dated entries only)
