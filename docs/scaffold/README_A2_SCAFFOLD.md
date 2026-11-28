# Article 2 scaffold (core/calibration, core/decision, modules/decision)

Overlay on top of a1-scaffold. Only new or changed files are in the archive.

```bash
cd /workspaces/cross-service-reco-signal-to-uplift
tar -xzf /path/to/a2-scaffold.tar.gz --strip-components=1   # src/, tests/, configs/, docs/
uv sync --extra signal                # no new extra: numpy, scipy, scikit-learn, polars, lightgbm are base deps
uv run pytest -q                      # 30 article-2 tests + article 1's (58 in total on the 2026-11-28 a1-scaffold)
uv run csr decision smoke             # E2.0, E2.2, E2.5, E2.6 on synthetic data, ~16 s, writes artifacts/runs/<run_id>/
```

scikit-uplift is not needed: its Criteo bucket returned 404 when checked on 2026-11-28, so
`modules/decision/sources/criteo.py` reads the raw file that article 3 downloads into
`data/raw/uplift/criteo/`.

## Files shared with a1-scaffold

The archive does not ship `src/csr/cli.py` or `src/csr/core/eval/bootstrap.py`, so applying it never
reverts article 1's later changes. Both already contain the article-2 pieces in the a1-scaffold of
2026-11-28 or later. On an older a1-scaffold, add:

- `src/csr/cli.py`, after `app.add_typer(adoption, name="adoption")`:
  `from csr.modules.decision.cli import decision` and `app.add_typer(decision, name="decision")`.
- `src/csr/core/eval/bootstrap.py`: the functions `user_multiplicities` and `paired_from_replicates`
  (append-only; copy them from the current a1-scaffold).

## What is real vs stub

| Part | State |
| --- | --- |
| core/eval/calibration (log loss, Brier, ECE equal-mass, smooth ECE, PAV reliability, CORP MCB/DSC/UNC) | done, tested |
| core/calibration (identity, Platt, temperature, beta, isotonic, per-target with pooled fallback, leave-one-origin-out selection, rolling refit under label delay) | done; Platt matches sklearn to 1e-10 |
| core/decision (net_value, threshold_sweep, NU-area with user-cluster bootstrap, rules D0-D3, conformal selection + BH, IPW attributed / incremental utility) | done, tested; score-agnostic so article 3 passes tau |
| core/causal/design.stratified_split | done; shared Criteo split with article 3 |
| modules/decision/sources/a1_scores (contract check, negative-sampling correction) | done; runs on the real export after M3 |
| modules/decision/sources/criteo | written, not run here (raw file not downloaded in this sandbox) |
| heads/rlcd (numpy MLP: ce, rlcd, pg_loo, rlcd_cost) | done; gradient-checked; rlcd_cost only run for 3 epochs |
| experiments e2_0, e2_2, e2_5, e2_6 | done, smoke-tested on synthetic |
| E2.1 audit table, E2.3 waste table, E2.4 per-origin ECE, E2.7, E2.8, E2.9, E2.10 (Venn-Abers, MCGrad, online Platt) | not yet |

## Smoke results (synthetic, 8,000 users x 4 targets, B = 1000)

The synthetic export plants overconfident raw scores (slope 1.6) with a per-target offset.

- E2.0: all checks pass. Per-target Platt takes test ECE from 0.0178 (raw) to 0.0014 (true p: 0.0009).
- E2.2 NU-area: D0* (top-1% per target) 0.027, D1 0.160, D1t 0.224, D2 0.226, D2r 0.226, D3 0.100,
  D5 0.061, isotonic ceiling 0.234, oracle 0.276. Primary D2 - D0* = +0.200, 95% CI [0.188, 0.211].
  D2 - D1t = +0.0024 [0.0008, 0.0040]: almost nothing without drift, as the doc predicts.
- E2.3: under D2 at r = 0.096, 84.6% of (user, origin) pairs get K = 0.
- Drift (test odds x1.8, then x0.5): D2r - D2 = +0.012 [0.010, 0.014] and +0.013 [0.007, 0.018].
- E2.5 (2 seeds, trained to early stopping, temperature-scaled): NU-area CE 0.566, RLCD 0.564,
  PG-LOO 0.566. At a fixed 8 epochs RLCD looked better (AP 0.31 vs 0.27) only because it was
  less undertrained; compare objectives at convergence.
- E2.6 over 8 synthetic seeds, FDR with empty selections counted as 0: break-even alpha 0.833 gives
  +0.016 +- 0.010 over alpha without drift and +0.079 +- 0.010 when test odds halve. Fixed alpha <= 0.3
  is mostly empty selections at 1-4% base rates.

## Commands on real data (after a1-signal-v1.0)

```bash
uv run csr decision check-inputs <a1_run_id>       # schema, logit, neg_w, val/test (+ gap) origins
uv run csr decision e2-2 <a1_run_id> --stage val   # last val origin plays test
git add docs/prereg/a2_decide.md && git commit -m "prereg a2"
uv run csr decision e2-2 <a1_run_id> --stage test  # refused until the prereg is committed
```
