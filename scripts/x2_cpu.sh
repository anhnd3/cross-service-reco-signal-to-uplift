#!/usr/bin/env bash
# X2 (descriptive), CPU. Usage: scripts/x2_cpu.sh val | scripts/x2_cpu.sh test (after the tag and after the core test run: reads its preds for the re-ranking).
# Retrains Q5 identically to the ladder (tier S2, tuned parameters), scores 25% of the users of tier S3. Log: artifacts/m2b/queue_cpu.log; run_guarded 26 GB.
cd "$(dirname "$0")/.." || exit 1
SPLIT=${1:-val}
D=artifacts/m2b
LOG=$D/queue_cpu.log
LIM=26
LANE=cpu
source "$(dirname "$0")/lane_lib.sh"
if [[ $SPLIT == test ]]; then
  git tag --list a1-prereg | grep -q a1-prereg || { echo "tag a1-prereg missing: x2 test not starting" | tee -a "$LOG"; exit 2; }
  sha256sum -c docs/prereg/locked_artifacts.sha256 > "$D/x2_locked_artifacts.log" 2>&1 || { echo "locked artifact hash mismatch: x2 test not starting" | tee -a "$LOG"; exit 2; }
  [[ -f $D/t04_main_test.done ]] || { echo "core test run missing: x2 test not starting" | tee -a "$LOG"; exit 3; }
fi
name=x2_$SPLIT
[[ -f $D/$name.done ]] && exit 0
echo "$(date +%T) start $name" | tee -a "$LOG"
/usr/bin/time -v -o "$D/$name.time" python3 scripts/run_guarded.py --limit-gb $LIM -- uv run csr adoption x2 --split $SPLIT --outcomes A1,B1,B2 --n-boot 200 > "$D/$name.log" 2>&1
rc=$?
if [[ $rc -eq 0 ]]; then touch "$D/$name.done"; echo "$(date +%T) done $name" | tee -a "$LOG"
else echo "exit $rc, see $D/$name.log: $(grep -E '^[A-Za-z]*(Error|Exception)|Error:' "$D/$name.log" | tail -1)" > "$D/$name.failed"; echo "$(date +%T) $name exit $rc" | tee -a "$LOG"; lane_fail "$name" "$(cat "$D/$name.failed")"; fi
