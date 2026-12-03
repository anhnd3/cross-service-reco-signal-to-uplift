#!/usr/bin/env bash
# Continuation of scripts/queue_serial.sh (plan 33), started by scripts/queue_watch.sh ONLY if the serial queue stopped at a failed core test stage (ALERT_queue.md says QUEUE STOPPED).
# Same stage list, same order, same limits (32 GB for the CPU stages, GPU stages 10 GB with one retry at 28 GB for X1, 28 GB without retry for Track M on the test), one stage at a time.
# Policy (user, 03/12 21:45: the queue runs all night, no approval): a test stage that carries a .failed marker is NEVER rerun, and neither are its dependents (the stage runner skips them);
#   every independent stage runs: the other core test stages, (b) Track M, the val parts of (c), all of (d). A core test stage that fails here is also not retried and does not stop the run.
#   At the end ALERT_queue_cont.md is written (the earlier stop block of ALERT_queue.md is copied into it). Stages with .done are skipped.
# Dry run: QUEUE_MOCK_DIR=<dir> bash scripts/queue_serial_cont.sh (fake uv, markers in <dir>/m2b).
cd "$(dirname "$0")/.." || exit 1
LANE=queue_cont; LIM=32
D=artifacts/m2b
ALERT_OUT=ALERT_queue_cont.md
UTIL_INT=300
if [[ -n ${QUEUE_MOCK_DIR:-} ]]; then
  D=$QUEUE_MOCK_DIR/m2b; ALERT_OUT=$QUEUE_MOCK_DIR/ALERT_queue_cont.md; UTIL_INT=1
  mkdir -p "$QUEUE_MOCK_DIR/bin" "$D"
  cat > "$QUEUE_MOCK_DIR/bin/uv" <<'MOCK'
#!/usr/bin/env bash
# fake uv: records the command; fails with 1 when it matches $MOCK_FAIL, with 137 on the first call when it matches $MOCK_137
echo "mock uv $*"
key=$(printf '%s' "$*" | md5sum | cut -c1-12)
if [[ -n ${MOCK_137:-} && "$*" =~ $MOCK_137 && ! -f $QUEUE_MOCK_DIR/seen_$key ]]; then touch "$QUEUE_MOCK_DIR/seen_$key"; echo "run_guarded: killed at 10.3 GB > 10.0 GB" >&2; exit 137; fi
if [[ -n ${MOCK_FAIL:-} && "$*" =~ $MOCK_FAIL ]]; then echo "RuntimeError: mock failure" >&2; exit 1; fi
exit 0
MOCK
  chmod +x "$QUEUE_MOCK_DIR/bin/uv"; export PATH=$QUEUE_MOCK_DIR/bin:$PATH
fi
LOG=$D/queue_serial_cont.log
source "$(dirname "$0")/lane_lib.sh"
UTIL=$D/gpu_util_queue.log
NOTES=$D/queue_serial_cont.notes
lane_start
rm -f "$D"/queue_serial_cont.testfail.md; : > "$NOTES"; rm -f "$D/queue_serial_cont.finished" "$D/gpu_stage_active" "$ALERT_OUT"
echo $$ > "$D/queue_serial_cont.pid"

( while true; do
    echo "$(date +%F_%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | tr -d ' ') active=$([[ -f $D/gpu_stage_active ]] && echo 1 || echo 0)" >> "$UTIL"
    sleep "$UTIL_INT"
  done ) &
LOGGER=$!
trap 'kill $LOGGER 2>/dev/null' EXIT

RUNS=artifacts/runs
TESTFAIL=$D/queue_serial_cont.testfail.md   # one block per failed core test stage; included at the top of every ALERT_queue_cont.md

write_alert() {   # $1 = title, $2 = optional extra detail block file
  {
    echo "# ALERT: $1 ($(date '+%F %T'))"
    echo
    echo "Read this first. Stage logs are \`$D/<stage>.log\`, reasons \`$D/<stage>.failed\`."
    [[ -s $TESTFAIL ]] && { echo; cat "$TESTFAIL"; }
    [[ -n ${2:-} && -s ${2:-/nonexistent} ]] && { echo; cat "$2"; }
    echo
    echo "Stages that failed or were skipped and are still not done:"
    local line n
    while IFS= read -r line; do
      n=$(awk '{print $3}' <<< "$line")
      [[ -f $D/$n.done ]] || echo "- $line"
    done < "$D/lane_${LANE}.failures"
    [[ -s $NOTES ]] && { echo; echo "Notes (retries that succeeded etc.):"; sed 's/^/- /' "$NOTES"; }
  } > "$ALERT_OUT"
  [[ -n ${QUEUE_MOCK_DIR:-} ]] || cp "$ALERT_OUT" "$D/ALERT_queue_cont.md"
}

# A core test stage failed (any exit code): record it, write ALERT_queue_cont.md now, never retry, and CARRY ON (dependents are skipped by the stage runner).
test_failed() {   # $1 = stage, $2 = marker file touched just before the stage started
  local n=$1 res
  res=$(find "$RUNS" -type f \( -name 'metrics*.json' -o -name '*pred*' -o -name '*.parquet' \) -newer "$2" 2>/dev/null | head -5)
  [[ -z $res && $n == t10_rep_test && -f $D/sber_test.json ]] && [[ $D/sber_test.json -nt $2 ]] && res=$D/sber_test.json
  {
    if [[ -n $res ]]; then
      echo "## !!! WARNING: failed test stage \`$n\` ALREADY WROTE results (metrics/preds). The one-shot test may have been seen: do NOT rerun before a review !!!"
      echo '```'; echo "$res"; echo '```'; echo
    fi
    echo "## TEST STAGE FAILED: \`$n\`. It is NOT retried; the queue carried on with every independent stage. Rerun after review."
    echo
    echo "- stage: $n"
    echo "- time: $(date '+%F %T')"
    echo "- reason: $(cat "$D/$n.failed" 2>/dev/null)"
    echo "- peak memory (run_guarded, summed RSS): $(grep -h 'run_guarded:' "$D/$n.log" 2>/dev/null | tail -1)"
    echo "- limit: ${LIM} GB"
    echo "- results written by the failed stage: $([[ -n $res ]] && echo YES || echo none)"
    echo
    echo "Log tail (\`$D/$n.log\`):"; echo '```'; tail -n 30 "$D/$n.log" 2>/dev/null; echo '```'
  } > "$TESTFAIL.new"
  if [[ -n $res ]]; then { cat "$TESTFAIL.new"; echo; cat "$TESTFAIL" 2>/dev/null; } > "$TESTFAIL.tmp"; else { cat "$TESTFAIL" 2>/dev/null; echo; cat "$TESTFAIL.new"; } > "$TESTFAIL.tmp"; fi
  mv "$TESTFAIL.tmp" "$TESTFAIL"; rm -f "$TESTFAIL.new"
  write_alert "core test stage $n failed, queue continues"
  echo "$(date +%T) TEST STAGE $n FAILED (not retried), queue continues: see ALERT_queue_cont.md" | tee -a "$LOG"
}

# test-split stage of group (a): no automatic second attempt; on failure write the alert and carry on (dependents are skipped)
cstage() {
  local n=$1 mk="$D/.start_$1"
  [[ -f $D/$n.failed && ! -f $D/$n.done ]] && { echo "$(date +%T) skip $n: carries a .failed marker from the serial queue (test stage, never rerun automatically)" | tee -a "$LOG"; return 0; }
  touch "$mk"
  NO_RETRY=1 stage "$@"
  [[ -f $D/$n.done || ! -f $D/$n.failed ]] || test_failed "$n" "$mk"
  rm -f "$mk"
}
# test-split stage elsewhere: no automatic second attempt, only dependents are skipped
tstage() { [[ -f $D/$1.failed && ! -f $D/$1.done ]] && { echo "$(date +%T) skip $1: carries a .failed marker (test stage)" | tee -a "$LOG"; return 0; }; NO_RETRY=1 stage "$@"; }
# GPU stage on val: limit 10 GB, exit 137 -> one retry with 28 GB
gstage() {
  local n=$1
  GPU_STAGE=1 LIM=10 stage "$@"
  if [[ ! -f $D/$n.done ]] && grep -q '^exit 137' "$D/$n.failed" 2>/dev/null; then
    echo "$(date +%T) $n killed at 10 GB: one retry with 28 GB" | tee -a "$LOG"; echo "$n: exit 137 at 10 GB, retried once with 28 GB" >> "$NOTES"
    GPU_STAGE=1 LIM=28 stage "$@"
    [[ -f $D/$n.done ]] && echo "$n: retry at 28 GB succeeded" >> "$NOTES"
  fi
}

# ---- gates (same as the lanes)
git tag --list a1-prereg | grep -q a1-prereg || { lane_fail gate "tag a1-prereg missing: queue not started"; write_alert "queue not started: tag a1-prereg missing"; touch "$D/queue_serial_cont.finished"; exit 2; }
sha256sum -c docs/prereg/locked_artifacts.sha256 > "$D/queue_serial_locked_artifacts.log" 2>&1 || { lane_fail gate "locked artifact hash mismatch (see $D/queue_serial_locked_artifacts.log)"; write_alert "queue not started: locked artifact hash mismatch"; touch "$D/queue_serial_cont.finished"; exit 2; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | tee -a "$LOG"
echo "$(date +%T) tag present, locked artifacts verified" | tee -a "$LOG"

# what stopped the serial queue: copy its block, and look for results written by the failed stage (runs newer than the start of the serial queue)
STOP_ALERT=$D/ALERT_queue.md; [[ -n ${QUEUE_MOCK_DIR:-} ]] && STOP_ALERT=$QUEUE_MOCK_DIR/ALERT_queue.md
if [[ -f $STOP_ALERT ]]; then
  {
    res=$(find "$RUNS" -type f \( -name 'metrics*.json' -o -name '*pred*' -o -name '*.parquet' \) -newer "$D/queue_serial.pid" 2>/dev/null | head -10)
    if [[ -n $res ]]; then
      echo "## CHECK: result files newer than the start of the serial queue (they may belong to stages that finished, or to the failed stage: check before any test rerun)"
      echo '```'; echo "$res"; echo '```'; echo
    fi
    echo "## The serial queue had stopped earlier (copy of ALERT_queue.md):"; echo; sed 's/^/> /' "$STOP_ALERT"
  } > "$TESTFAIL"
fi

# ======================= (a) core test, 32 GB, CPU =======================
LIM=32
A=q1_act,q2_act_tgt,q3_act_tgt_ntv,q4_act_tgt_srcvol,q5_all_tab,q6_all_tab_trans
TR=q2_act_tgt,q5_all_tab,t_add_retail,t_add_marketplace,t_add_offers,t_loo_retail,t_loo_marketplace,t_loo_offers
cstage t01_index_full "" -- uv run csr adoption index --scope full
cstage t02_samples_test "t01_index_full" -- uv run csr adoption samples --tier S3 --scope full --split test
cstage t03_features_test "t02_samples_test" -- uv run csr adoption features --tier S3 --scope full --split test
cstage t04_main_test "t03_features_test" -- uv run csr adoption run --tier S3 --arms $A --split test --neg-w 0.1 --seed 17 --n-boot 1000 \
  --params $D/tuned_params.json --new-user-day 1196
cstage t05_transfer_test "t03_features_test" -- uv run csr adoption run --tier S3 --arms $TR --split test --neg-w 0.1 --seed 17 --n-boot 1000 --no-strata \
  --params $D/tuned_params_m2c.json
cstage t06_catboost_test "t03_features_test" -- uv run csr adoption run --model catboost --tier S3 --arms q2_act_tgt,q5_all_tab --split test --neg-w 0.1 --seed 17 \
  --n-boot 1000 --params $D/tuned_params_cb.json
cstage t07_rep_index_full "" -- uv run csr replication index --scope full
cstage t08_rep_samples_test "t07_rep_index_full" -- uv run csr replication samples --split test --scope full
cstage t09_rep_features_test "t08_rep_samples_test" -- uv run csr replication features --split test
cstage t10_rep_test "t09_rep_features_test" -- uv run csr replication test --split test --params $D/sber_params.json --out $D/sber_test.json
stage t11_test_report "t04_main_test" -- uv run csr adoption test-report    # reads the runs; a failure here does not stop the queue

# ======================= (b) Track M on the test, descriptive, GPU =======================
# m01 (CPU LightGBM reference) and m02 (GRU) are done and skipped. Nothing else runs now, so the GPU stages get 28 GB and no retry (test split).
T=$D/trackm_test
G=$D/trackm_tuned/gru_tuned_params.json   # the file whose sha256 is locked at the tag
mkdir -p "$T"
LIM=32 tstage m01_lgbm_ref_test "" -- uv run csr adoption trackm-lgbm --tier S2 --outcomes A1,B1,B2 --seed 17 --split test --out $T
GPU_STAGE=1 LIM=28 tstage m02_gru_test "" -- uv run csr adoption trackm-gru --tier S2 --outcomes A1,B1,B2 --seeds 17 --variants gru --params $G --require-cuda --split test --out $T
GPU_STAGE=1 LIM=28 tstage m03_hybrid_test "m01_lgbm_ref_test" -- uv run csr adoption trackm-hybrid --tier S2 --outcome A1 --seed 17 --n-boot 1000 --params $G --require-cuda --split test --out $T
LIM=32 stage m04_report_test "m01_lgbm_ref_test m02_gru_test" -- uv run csr adoption trackm-report --outcomes A1,B1,B2 --seed 17 --n-boot 1000 --d $T --split test --report docs/results/trackm_test_report.md

# ======================= (c) E1.7 test, E1.7 val, its report, X2 val =======================
LIM=32
e17() {   # $1 = test|val, as scripts/e17_cpu.sh
  local SPLIT=$1 P=$D/tuned_params.json SPL DEP="" C CFG nr=""
  if [[ $SPLIT == test ]]; then SPL="--split test --scope full"; DEP="t01_index_full"; nr=1; else SPL="--split train,val"; fi
  local RUNARGS="--tier S2 --outcomes A1,B1,B2 --arms q2_act_tgt,q5_all_tab --split $SPLIT --neg-w 0.1 --seed 17 --n-boot 1000 --params $P"
  NO_RETRY=$nr stage e17_${SPLIT}_main_samples "$DEP" -- uv run csr adoption samples --tier S2 $SPL
  NO_RETRY=$nr stage e17_${SPLIT}_main_features "e17_${SPLIT}_main_samples" -- uv run csr adoption features --tier S2 $SPL
  NO_RETRY=$nr stage e17_${SPLIT}_main_run "e17_${SPLIT}_main_features" -- uv run csr adoption run $RUNARGS
  for C in main_v1 B30 B90 W90 H28 g48; do
    CFG=configs/experiments/a1/e1_7_$C.yaml; [[ $C == g48 ]] && CFG=configs/experiments/a1/e1_1_ladder_g48.yaml
    NO_RETRY=$nr stage e17_${SPLIT}_${C}_samples "$DEP" -- env CSR_A1_CONFIG=$PWD/$CFG uv run csr adoption samples --tier S2 $SPL
    NO_RETRY=$nr stage e17_${SPLIT}_${C}_features "e17_${SPLIT}_${C}_samples" -- env CSR_A1_CONFIG=$PWD/$CFG uv run csr adoption features --tier S2 $SPL
    NO_RETRY=$nr stage e17_${SPLIT}_${C}_run "e17_${SPLIT}_${C}_features" -- env CSR_A1_CONFIG=$PWD/$CFG uv run csr adoption run $RUNARGS
  done
  if [[ $SPLIT == test ]]; then   # refit with the val origins (same parameters and rounds), main calendar, tier S3 like the headline
    NO_RETRY=1 stage e17_test_refitval_s3 "t03_features_test" -- uv run csr adoption run --tier S3 --outcomes A1,B1,B2 --arms q2_act_tgt,q5_all_tab --split test --neg-w 0.1 --seed 17 \
      --n-boot 1000 --params $P --refit-val
  fi
  stage e17_${SPLIT}_report "" -- uv run csr adoption e17-report --split $SPLIT --report docs/results/e17_${SPLIT}_report.md
}
e17 test
e17 val
stage x2_val "" -- uv run csr adoption x2 --split val --outcomes A1,B1,B2 --n-boot 200   # also writes its report

# ======================= (d) X1 on val (GPU, one job at a time, nothing concurrent) =======================
X=$D/trackm
mkdir -p "$X/x1"
gstage x1_tune_sasrec "" -- uv run csr adoption x1-tune --kind sasrec --tier S2 --outcomes A1,B1,B2 --variants all,target,shuffle --budget-h 4.5 --no-concurrent
gstage x1_tune_tabm "" -- uv run csr adoption x1-tab-tune --tier S2 --outcomes A1,B1,B2 --budget-h 3 --no-concurrent
gstage x1_run_sasrec "x1_tune_sasrec" -- uv run csr adoption x1-run --kind sasrec --tier-train S2 --tier-eval S3 --outcomes A1,B1,B2 --variants all,target,shuffle \
  --seeds 17,23,42 --params $X/x1_params_sasrec.json
gstage x1_run_tabm "x1_tune_tabm" -- uv run csr adoption x1-tab-run --tier-train S2 --tier-eval S3 --outcomes A1,B1,B2 --seeds 17,23,42 --params $X/x1_params_tabm.json
gstage x1_hybrid_sasrec "x1_tune_sasrec" -- uv run csr adoption x1-hybrid --kind sasrec --tier-train S2 --tier-eval S3 --outcome A1 --seed 17 \
  --params $X/x1_params_sasrec.json --lgbm-params $D/tuned_params.json
gstage x1_run_gru_l "" -- uv run csr adoption x1-run --kind gru_l --tier-train S2 --tier-eval S3 --outcomes A1,B1,B2 --variants all --seeds 17
LIM=32 stage x1_report "" -- uv run csr adoption x1-report

# ======================= end =======================
python3 - "$UTIL" <<'PY' > "$D/gpu_idle_check_queue.txt"
import sys
run, worst = 0, 0
for ln in open(sys.argv[1]):
    p = ln.split()
    if len(p) < 4: continue
    if p[1].startswith("0%") and p[3] == "active=1": run += 1; worst = max(worst, run)
    else: run = 0
print(f"gpu idle check: longest run of 0% samples while a GPU stage was active = {worst} samples{' -> OPERATIONAL ERROR (> 15 min)' if worst >= 4 else ''}")
PY
tee -a "$LOG" < "$D/gpu_idle_check_queue.txt"
grep -q "OPERATIONAL ERROR" "$D/gpu_idle_check_queue.txt" && echo "gpu-idle: $(cat "$D/gpu_idle_check_queue.txt")" >> "$NOTES"
nfail=0
while IFS= read -r l; do n=$(awk '{print $3}' <<< "$l"); [[ -f $D/$n.done ]] || nfail=$((nfail+1)); done < "$D/lane_${LANE}.failures"
if [[ $nfail -gt 0 || -s $NOTES ]]; then
  write_alert "queue finished: $nfail stage(s) failed or skipped"
  echo "$(date +%T) queue finished, $nfail stage(s) not done: see ALERT_queue_cont.md" | tee -a "$LOG"
else
  echo "$(date +%T) queue finished, no failures" | tee -a "$LOG"
fi
touch "$D/queue_serial_cont.finished"
