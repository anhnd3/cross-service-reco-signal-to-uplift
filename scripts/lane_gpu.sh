#!/usr/bin/env bash
# GPU lane (plan 30.2 / 31.5 / 32.3), started detached by scripts/launch_lanes.sh after the tag a1-prereg. run_guarded 10 GB per stage (28 GB for the re-queued pass).
#   1. Track M scored on the test, descriptive (waits for the S2 test features of the CPU lane)
#   2. X1 re-tune SASRec, TabM; X1 runs SASRec, TabM, hybrid, GRU-L on VAL ONLY; X1 report
#   3. stages killed by the memory guard (exit 137) run again after the CPU lane has finished, with 28 GB; the X1 report is regenerated
# Every GPU stage asserts CUDA (no silent CPU fallback). GPU utilisation every 5 minutes in artifacts/m2b/gpu_util.log. ALERT_gpu.md at the end if anything failed.
cd "$(dirname "$0")/.." || exit 1
LANE=gpu; LIM=10
source "$(dirname "$0")/lane_lib.sh"
UTIL=$D/gpu_util.log
lane_start
git tag --list a1-prereg | grep -q a1-prereg || { lane_fail gate "tag a1-prereg missing: lane not started"; lane_finish; exit 2; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a "$LOG"
rm -f "$D/gpu_stage_active"
( while true; do
    echo "$(date +%F_%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | tr -d ' ') active=$([[ -f $D/gpu_stage_active ]] && echo 1 || echo 0)" >> "$UTIL"
    sleep 300
  done ) &
LOGGER=$!
trap 'kill $LOGGER 2>/dev/null' EXIT
run() { bash "$@"; local rc=$?; [[ $rc -eq 0 ]] || lane_fail "$*" "script exit $rc"; }
run scripts/trackm_test_gpu.sh
run scripts/x1_stream_gpu.sh
if [[ -s $REQ_LIST ]]; then
  lane_requeue_pass
  rm -f "$D/x1_report.done"; stage x1_report "" -- uv run csr adoption x1-report
fi
# idle check: more than 15 minutes at 0% while a GPU stage was active is an operational error
python3 - "$UTIL" <<'PY' | tee -a "$LOG" > "$D/gpu_idle_check.txt"
import sys
run, worst = 0, 0
for ln in open(sys.argv[1]):
    p = ln.split()
    if len(p) < 4: continue
    if p[1].startswith("0%") and p[3] == "active=1": run += 1; worst = max(worst, run)
    else: run = 0
print(f"gpu idle check: longest run of 0% samples while a stage was active = {worst} samples (5 min each){' -> OPERATIONAL ERROR (> 15 min)' if worst >= 4 else ''}")
PY
grep -q "OPERATIONAL ERROR" "$D/gpu_idle_check.txt" && lane_fail "gpu-idle" "$(cat "$D/gpu_idle_check.txt")"
lane_finish
