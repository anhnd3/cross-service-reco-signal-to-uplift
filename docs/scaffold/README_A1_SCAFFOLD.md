# Article 1 scaffold (core/ + modules/adoption)

Overlay on top of the repo created by `scripts/wsl/bootstrap.sh`. Already includes the article-2 overlay (a2-scaffold), so applying it again changes nothing.

```bash
cd /workspaces/cross-service-reco-signal-to-uplift
tar -xzf /path/to/a1-scaffold.tar.gz --strip-components=1   # copies src/, tests/, configs/
rm -rf src/csr/signal src/csr/decide src/csr/cause src/csr/allocate src/csr/core/metrics  # empty dirs from bootstrap
uv sync --extra signal
uv run pytest -q                      # 58 tests (articles 1 + 2): unit, leakage, smoke
uv run csr adoption smoke             # E1.1 end-to-end on synthetic data, writes artifacts/runs/<run_id>/
```

What is real vs stub:

| Part | State |
| --- | --- |
| core/schema, core/time (Windows, TemporalSplit with purge check) | done, tested |
| core/features/base (point-in-time slice, enforced in core) | done, canary-tested |
| core/eval (AP, lift@k, weighted macro, paired cluster bootstrap, Holm) | done, tested vs sklearn |
| core/runs (run_id, manifest, append-only) | done |
| adoption/labels (eligibility, strict / lenient / confirmed) | done, tested |
| adoption/features (F_act, per-domain block -> F_tgt / F_src split per target) | done |
| adoption/experiments/e1_1_ladder (LightGBM, 3 arms, bootstrap, Holm) | done, smoke-tested |
| adoption/sources/tecd.py | stub: timestamp column/unit unknown until profiling P1 |
| core/features/sequence (point-in-time token sequences, same slice as tabular; canary-tested) | done |
| core/eval/gates (PG1-PG5, δ_min; PG5 uses article 2's shared Temperature + ECE) | done, tested |
| synthetic oracle (true hazard) for PG1 | done; LightGBM reaches 0.76 × oracle AP at 2,500 users |
| adoption/export: preds.parquet (logit, neg_w, label_strict/confirmed, val/gap/test) + value_ref.parquet | done; passes `csr decision check-inputs`, E2.2 runs on it |
| configs e1_10_bakeoff, e1_11_family_gain; docs/prereg/a1_signal.md template | written |
| Optuna tuning parity, LR, cohort popularity, E1.2-E1.11 runners, GRU/SASRec/TabM models | not yet |

Smoke result on synthetic data (2,500 users, planted retail->marketplace signal, none for offers):
marketplace AP 0.061 (act+tgt) -> 0.110 (all); offers 0.065 -> 0.068; primary delta +0.026, 95% CI [0.006, 0.053].

## Export for article 2

```bash
uv run csr adoption smoke                       # writes preds.parquet + value_ref.parquet
uv run csr decision check-inputs <run_id>       # -> OK
uv run csr decision e2-2 <run_id> --stage val --seed 17
```

`TemporalSplit(gap=...)` holds gap origins (175 in the default calendar): scored and exported,
never used for training or tuning in article 1.
