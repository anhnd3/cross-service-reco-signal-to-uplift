#!/usr/bin/env bash
# CPU lane (plan 30.2 / 31.5 / 32.3), started detached by scripts/launch_lanes.sh after the tag a1-prereg. run_guarded 26 GB per stage.
#   1. S2 test samples + features (the Track M scoring on the GPU lane waits for them) and the full index
#   2. core locked test M3b: T-ECD ladder, transfer, CatBoost; replication Zvuk -> MegaMarket origins 96/103; test report   (the test runs ONCE, retrained identically on the CPU, amendment A3)
#   3. E1.7 on the test (skips the stages of step 1)
#   4. E1.7 val re-run + its report, X2 val re-run + its report (both were lost with the deleted worktree)
# A failed stage skips only its dependents; ALERT_cpu.md is written at the end if anything failed. Never a GPU LightGBM or CatBoost here.
cd "$(dirname "$0")/.." || exit 1
LANE=cpu; LIM=26
source "$(dirname "$0")/lane_lib.sh"
lane_start
git tag --list a1-prereg | grep -q a1-prereg || { lane_fail gate "tag a1-prereg missing: lane not started"; lane_finish; exit 2; }
sha256sum -c docs/prereg/locked_artifacts.sha256 > "$D/lane_cpu_locked_artifacts.log" 2>&1 || { lane_fail gate "locked artifact hash mismatch (see $D/lane_cpu_locked_artifacts.log): lane not started"; lane_finish; exit 2; }
echo "$(date +%T) tag present, locked artifacts verified" | tee -a "$LOG"
run() { bash "$@"; local rc=$?; [[ $rc -eq 0 ]] || lane_fail "$*" "script exit $rc"; }
run scripts/e17_cpu.sh test prep
run scripts/test_stream_cpu.sh
run scripts/e17_cpu.sh test
run scripts/e17_cpu.sh val
run scripts/x2_cpu.sh val
lane_finish
