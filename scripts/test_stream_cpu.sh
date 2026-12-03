#!/usr/bin/env bash
# CPU stream, part 1 (plan 30.2): the locked test of the core. Starts only after the tag `a1-prereg` (the code refuses test origins before it).
# Every model is retrained identically on the CPU with the parameters locked at the tag (prereg 2b); nothing is tuned here.
#   t01 index full -> t02 samples S3 test -> t03 features S3 test -> t04 main ladder -> t05 transfer -> t06 CatBoost
#   -> t07..t10 replication (index full, samples, features, test) -> t11 test report
# Log: artifacts/m2b/queue_cpu.log. A failed stage skips only its dependents. run_guarded 26 GB (the GPU stream has 10 GB).
cd "$(dirname "$0")/.." || exit 1
D=artifacts/m2b
LOG=$D/queue_cpu.log
LIM=26
mkdir -p "$D"
echo "$(date +%T) cpu stream part 1 start" | tee -a "$LOG"
git tag --list a1-prereg | grep -q a1-prereg || { echo "tag a1-prereg missing: not starting" | tee -a "$LOG"; exit 2; }
sha256sum -c docs/prereg/locked_artifacts.sha256 > "$D/t00_locked_artifacts.log" 2>&1 || { echo "locked artifact hash mismatch: not starting (see $D/t00_locked_artifacts.log)" | tee -a "$LOG"; exit 2; }
echo "$(date +%T) tag present, locked artifacts verified" | tee -a "$LOG"

LANE=cpu; LIM=26
source "$(dirname "$0")/lane_lib.sh"

A=q1_act,q2_act_tgt,q3_act_tgt_ntv,q4_act_tgt_srcvol,q5_all_tab,q6_all_tab_trans
TR=q2_act_tgt,q5_all_tab,t_add_retail,t_add_marketplace,t_add_offers,t_loo_retail,t_loo_marketplace,t_loo_offers

# ---- T-ECD core
stage t01_index_full "" -- uv run csr adoption index --scope full
stage t02_samples_test "t01_index_full" -- uv run csr adoption samples --tier S3 --scope full --split test
stage t03_features_test "t02_samples_test" -- uv run csr adoption features --tier S3 --scope full --split test
stage t04_main_test "t03_features_test" -- uv run csr adoption run --tier S3 --arms $A --split test --neg-w 0.1 --seed 17 --n-boot 1000 \
  --params $D/tuned_params.json --new-user-day 1196
stage t05_transfer_test "t03_features_test" -- uv run csr adoption run --tier S3 --arms $TR --split test --neg-w 0.1 --seed 17 --n-boot 1000 --no-strata \
  --params $D/tuned_params_m2c.json
stage t06_catboost_test "t03_features_test" -- uv run csr adoption run --model catboost --tier S3 --arms q2_act_tgt,q5_all_tab --split test --neg-w 0.1 --seed 17 \
  --n-boot 1000 --params $D/tuned_params_cb.json

# ---- replication Zvuk -> MegaMarket, origins 96 and 103
stage t07_rep_index_full "" -- uv run csr replication index --scope full
stage t08_rep_samples_test "t07_rep_index_full" -- uv run csr replication samples --split test --scope full
stage t09_rep_features_test "t08_rep_samples_test" -- uv run csr replication features --split test
stage t10_rep_test "t09_rep_features_test" -- uv run csr replication test --split test --params $D/sber_params.json --out $D/sber_test.json

# ---- report (reads the runs; a bug here is fixed without recomputing anything)
stage t11_test_report "t04_main_test" -- uv run csr adoption test-report

echo "$(date +%T) cpu stream part 1 finished" | tee -a "$LOG"
touch "$D/queue_cpu_part1.done"
