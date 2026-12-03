#!/usr/bin/env bash
# GPU lane, part 2 (plan 30.2 / 31.3 / 32.3), extension X1 on VAL ONLY: re-tune SASRec(+head) and TabM-mini (the first tuned parameters were lost with the deleted worktree), then the final
# runs of SASRec, TabM, hybrid LightGBM Q6 + SASRec and the diagnostic GRU-L, then the report. Tuning follows exactly the protocol of prereg section 8 (commit a6feb09): same search spaces,
# Optuna TPE seed 17, trial count derived from the probe, budgets SASRec 4.5 GPU-h and TabM 3 GPU-h. No budget is raised: SASRec gets about 8 trials per study (cost rule).
# One GPU job at a time. Scoring of S3 is chunked (peak under 8 GB); a stage killed at the 10 GB limit (exit 137) is re-queued for the 28 GB pass after the CPU lane.
# Run through scripts/lane_gpu.sh (which owns the 5-minute GPU utilisation log and the ALERT file). Everything here is val-only: no tag is needed and nothing reads test.
cd "$(dirname "$0")/.." || exit 1
LANE=gpu; LIM=10
D=artifacts/m2b
T=$D/trackm
source "$(dirname "$0")/lane_lib.sh"
mkdir -p "$D" "$T/x1"
echo "$(date +%T) x1 stream start" | tee -a "$LOG"
G=$D/trackm_tuned/gru_tuned_params.json   # (Track M) locked

# ---- tuning first (the final runs need the parameter files), SASRec then TabM
stage x1_tune_sasrec "" -- uv run csr adoption x1-tune --kind sasrec --tier S2 --outcomes A1,B1,B2 --variants all,target,shuffle --budget-h 4.5 --concurrent
stage x1_tune_tabm "" -- uv run csr adoption x1-tab-tune --tier S2 --outcomes A1,B1,B2 --budget-h 3 --concurrent

# ---- final runs on val. They run while the CPU lane is busy, so they are labelled concurrent (the official cost is measured later, alone).
stage x1_run_sasrec "x1_tune_sasrec" -- uv run csr adoption x1-run --kind sasrec --tier-train S2 --tier-eval S3 --outcomes A1,B1,B2 --variants all,target,shuffle \
  --seeds 17,23,42 --params $T/x1_params_sasrec.json --concurrent
stage x1_run_tabm "x1_tune_tabm" -- uv run csr adoption x1-tab-run --tier-train S2 --tier-eval S3 --outcomes A1,B1,B2 --seeds 17,23,42 --params $T/x1_params_tabm.json --concurrent
stage x1_hybrid_sasrec "x1_tune_sasrec" -- uv run csr adoption x1-hybrid --kind sasrec --tier-train S2 --tier-eval S3 --outcome A1 --seed 17 \
  --params $T/x1_params_sasrec.json --lgbm-params $D/tuned_params.json --concurrent
# diagnostic GRU-L (2 layers, hidden 512, not tuned), seed 17
stage x1_run_gru_l "" -- uv run csr adoption x1-run --kind gru_l --tier-train S2 --tier-eval S3 --outcomes A1,B1,B2 --variants all --seeds 17 --concurrent

# ---- report (small CPU work; reads whatever exists, and is run again by the lane after the 28 GB pass if a stage was re-queued)
stage x1_report "" -- uv run csr adoption x1-report
echo "$(date +%T) x1 stream end" | tee -a "$LOG"
