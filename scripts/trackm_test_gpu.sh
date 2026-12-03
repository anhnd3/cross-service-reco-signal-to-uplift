#!/usr/bin/env bash
# GPU stream, Track M on the locked test (prereg section 5): the tuned GRU (seed 17) and the late fusion / hybrid on A1 are scored ONCE, descriptively
# (under 1 GPU-hour); the LightGBM reference (Q2/Q5/Q6, pilot protocol) runs on the CPU as in the val run. Parameters: gru_tuned_params.json (locked hash).
# Needs the tag a1-prereg and the S2 test samples/features (`scripts/e17_cpu.sh test prep`, stage e17_test_main_features). Log: queue_gpu.log. run_guarded 10 GB.
cd "$(dirname "$0")/.." || exit 1
D=artifacts/m2b
T=$D/trackm_test
LOG=$D/queue_gpu.log
LIM=10
mkdir -p "$T"
echo "$(date +%T) trackm test start" | tee -a "$LOG"
git tag --list a1-prereg | grep -q a1-prereg || { echo "tag a1-prereg missing: trackm test not starting" | tee -a "$LOG"; exit 2; }
sha256sum -c docs/prereg/locked_artifacts.sha256 > "$D/m00_locked_artifacts.log" 2>&1 || { echo "locked artifact hash mismatch: trackm test not starting" | tee -a "$LOG"; exit 2; }
# wait (up to 6 h) for the S2 test features of the CPU side
for i in $(seq 1 720); do
  [[ -f $D/e17_test_main_features.done || -f $D/e17_test_main_features.failed ]] && break
  sleep 30
done
[[ -f $D/e17_test_main_features.done ]] || { echo "S2 test features missing: trackm test not starting" | tee -a "$LOG"; exit 3; }

LANE=gpu; LIM=10
source "$(dirname "$0")/lane_lib.sh"
G=$D/trackm_tuned/gru_tuned_params.json   # the file whose sha256 is locked at the tag
stage m01_lgbm_ref_test "" -- uv run csr adoption trackm-lgbm --tier S2 --outcomes A1,B1,B2 --seed 17 --split test --out $T
stage m02_gru_test "" -- uv run csr adoption trackm-gru --tier S2 --outcomes A1,B1,B2 --seeds 17 --variants gru --params $G --require-cuda --split test --out $T
stage m03_hybrid_test "m01_lgbm_ref_test" -- uv run csr adoption trackm-hybrid --tier S2 --outcome A1 --seed 17 --n-boot 1000 --params $G --require-cuda --split test --out $T
stage m04_report_test "m01_lgbm_ref_test m02_gru_test" -- uv run csr adoption trackm-report --outcomes A1,B1,B2 --seed 17 --n-boot 1000 --d $T --split test --report docs/results/trackm_test_report.md
echo "$(date +%T) trackm test end" | tee -a "$LOG"
