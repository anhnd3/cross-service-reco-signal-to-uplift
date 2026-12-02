#!/usr/bin/env bash
# GPU stream (plan 30.2), extension X1 on val: tune + final runs of SASRec(+head), TabM-mini on Q6, hybrid LightGBM Q6 + SASRec, diagnostic GRU-L.
# One GPU job at a time. Everything is val-only (no tag needed). The Track M scoring on the locked test is a separate script (trackm_test_gpu.sh, after the tag).
# Budget <= 8 GPU-h per model including tuning (SASRec: 4.5 h tuning + ~2.8 h final runs by the S1 smoke extrapolation x4; TabM: <= 3 h, trials are cheap).
# Log: artifacts/m2b/queue_gpu.log; GPU utilisation every 5 min: artifacts/m2b/gpu_util.log; a failed stage skips only its dependents.
cd "$(dirname "$0")/.." || exit 1
D=artifacts/m2b
T=$D/trackm
LOG=$D/queue_gpu.log
UTIL=$D/gpu_util.log
LIM=10
mkdir -p "$D" "$T/x1"
echo "$(date +%T) gpu stream start" | tee -a "$LOG"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a "$LOG"

# ---- GPU utilisation logger (every 5 min); "active" = a GPU stage is running
rm -f "$D/gpu_stage_active"
( while true; do
    echo "$(date +%F_%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | tr -d ' ') active=$([[ -f $D/gpu_stage_active ]] && echo 1 || echo 0)" >> "$UTIL"
    sleep 300
  done ) &
LOGGER=$!
trap 'kill $LOGGER 2>/dev/null' EXIT

stage() {
  local name=$1 deps=$2; shift 3
  [[ -f $D/$name.done ]] && return 0
  for d in $deps; do
    if [[ -f $D/$d.failed || ! -f $D/$d.done ]]; then
      echo "skip $name: dependency $d not done" | tee -a "$LOG"; echo "dependency $d" > "$D/$name.failed"; return 0
    fi
  done
  rm -f "$D/$name.failed"
  local rc
  for attempt in 1 2; do
    echo "$(date +%T) start $name (attempt $attempt)" | tee -a "$LOG"
    touch "$D/gpu_stage_active"
    /usr/bin/time -v -o "$D/$name.time" python3 scripts/run_guarded.py --limit-gb $LIM -- "$@" > "$D/$name.log" 2>&1
    rc=$?
    rm -f "$D/gpu_stage_active"
    if [[ $rc -eq 0 ]]; then touch "$D/$name.done"; echo "$(date +%T) done $name" | tee -a "$LOG"; return 0; fi
    echo "$(date +%T) $name exit $rc" | tee -a "$LOG"
    [[ $rc -eq 137 ]] && break
  done
  echo "exit $rc, see $D/$name.log: $(grep -E '^[A-Za-z]*(Error|Exception)|Error:' "$D/$name.log" | tail -1)" > "$D/$name.failed"
}

# ---- SASRec + head (arms all / target only / shuffled, tuned separately)
stage x1_tune_sasrec "" -- uv run csr adoption x1-tune --kind sasrec --tier S2 --outcomes A1,B1,B2 --variants all,target,shuffle --budget-h 4.5 --concurrent
stage x1_run_sasrec "x1_tune_sasrec" -- uv run csr adoption x1-run --kind sasrec --tier-train S2 --tier-eval S3 --outcomes A1,B1,B2 --variants all,target,shuffle \
  --seeds 17,23,42 --params $T/x1_params_sasrec.json --no-concurrent

# ---- TabM-mini on the Q6 features
stage x1_tune_tabm "" -- uv run csr adoption x1-tab-tune --tier S2 --outcomes A1,B1,B2 --budget-h 3 --concurrent
stage x1_run_tabm "x1_tune_tabm" -- uv run csr adoption x1-tab-run --tier-train S2 --tier-eval S3 --outcomes A1,B1,B2 --seeds 17,23,42 --params $T/x1_params_tabm.json --no-concurrent

# ---- hybrid LightGBM Q6 + SASRec representation (A1), needs the tuned SASRec parameters
stage x1_hybrid_sasrec "x1_tune_sasrec" -- uv run csr adoption x1-hybrid --kind sasrec --tier-train S2 --tier-eval S3 --outcome A1 --seed 17 \
  --params $T/x1_params_sasrec.json --lgbm-params $D/tuned_params.json --no-concurrent

# ---- diagnostic GRU-L (2 layers, hidden 512, not tuned), seed 17
stage x1_run_gru_l "" -- uv run csr adoption x1-run --kind gru_l --tier-train S2 --tier-eval S3 --outcomes A1,B1,B2 --variants all --seeds 17 --no-concurrent

# ---- report (CPU work, small)
stage x1_report "" -- uv run csr adoption x1-report

# ---- GPU idle check: >15 min at 0% while a GPU stage was active = operational error
python3 - "$UTIL" <<'PY' | tee -a "$LOG"
import sys
run, worst = 0, 0
for ln in open(sys.argv[1]):
    p = ln.split()
    if len(p) < 4: continue
    if p[1].startswith("0%") and p[3] == "active=1": run += 1; worst = max(worst, run)
    else: run = 0
print(f"gpu idle check: longest run of 0% samples while a stage was active = {worst} samples (5 min each){' -> OPERATIONAL ERROR (> 15 min)' if worst >= 4 else ''}")
PY
echo "$(date +%T) gpu stream end" | tee -a "$LOG"
touch "$D/queue_gpu.done"
