#!/usr/bin/env bash
# ONE serial queue (plan 33): every remaining stage of the A1 night, one stage at a time, no parallel lanes. Replaces scripts/lane_cpu.sh and lane_gpu.sh.
#   bash scripts/queue_serial.sh        (launch detached: setsid nohup bash scripts/queue_serial.sh > artifacts/m2b/queue_serial.stdout 2>&1 &)
# Uses scripts/lane_lib.sh (stage runner with .done skip, run_guarded, markers, failure list). Stages with a .done marker are skipped.
#   (a) core test, run_guarded 32 GB: t04 core ladder -> t05 transfer -> t06 CatBoost -> replication 96/103 (t07..t10) -> t11 test report
#   (b) Track M on the test, descriptive, GPU (m03 hybrid, m04 report; m01 LightGBM reference and m02 GRU are done)
#   (c) E1.7 test -> E1.7 val -> e17 val report -> X2 val
#   (d) X1: re-tune SASRec, TabM -> val runs SASRec, TabM, hybrid, GRU-L (GPU, chunked scoring, 10 GB; exit 137 -> one retry with 28 GB) -> X1 report
# Failure policy: any failure of a stage in (a) except the report (the test split is one-shot) stops the whole queue at once, writes ALERT_queue.md (stage, time, peak memory,
#   log tail), and is NEVER retried. Any other failure skips only its dependents; ALERT_queue.md is written at the end if something failed.
# Every test stage trains on the CPU exactly as on val (amendment A3): no GPU LightGBM or CatBoost anywhere; every GPU stage asserts CUDA (--require-cuda / G.require_cuda()).
# Dry run: QUEUE_MOCK_DIR=<dir> bash scripts/queue_serial.sh  runs every stage against a fake `uv` (markers and logs go to <dir>/m2b); MOCK_FAIL / MOCK_137 are regexes on the stage command line.
cd "$(dirname "$0")/.." || exit 1
LANE=queue; LIM=32
D=artifacts/m2b
ALERT_OUT=ALERT_queue.md
UTIL_INT=300
if [[ -n ${QUEUE_MOCK_DIR:-} ]]; then
  D=$QUEUE_MOCK_DIR/m2b; ALERT_OUT=$QUEUE_MOCK_DIR/ALERT_queue.md; UTIL_INT=1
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
LOG=$D/queue_serial.log
source "$(dirname "$0")/lane_lib.sh"
UTIL=$D/gpu_util_queue.log
NOTES=$D/queue_serial.notes
lane_start
: > "$NOTES"; rm -f "$D/queue_serial.finished" "$D/gpu_stage_active" "$ALERT_OUT"
echo $$ > "$D/queue_serial.pid"

( while true; do
    echo "$(date +%F_%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | tr -d ' ') active=$([[ -f $D/gpu_stage_active ]] && echo 1 || echo 0)" >> "$UTIL"
    sleep "$UTIL_INT"
  done ) &
LOGGER=$!
trap 'kill $LOGGER 2>/dev/null' EXIT

write_alert() {   # $1 = title, $2 = optional detail block file
  {
    echo "# ALERT: $1 ($(date '+%F %T'))"
    echo
    echo "Read this first. Stage logs are \`$D/<stage>.log\`, reasons \`$D/<stage>.failed\`."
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
  [[ -n ${QUEUE_MOCK_DIR:-} ]] || cp "$ALERT_OUT" "$D/ALERT_queue.md"
}

stop_queue() {    # $1 = stage whose failure stops the queue
  local n=$1 tmp; tmp=$(mktemp)
  {
    echo "## QUEUE STOPPED: test stage \`$n\` failed. It is NOT retried (the test split is one-shot)."
    echo
    echo "- stage: $n"
    echo "- time: $(date '+%F %T')"
    echo "- reason: $(cat "$D/$n.failed" 2>/dev/null)"
    echo "- peak memory (run_guarded, summed RSS): $(grep -h 'run_guarded:' "$D/$n.log" 2>/dev/null | tail -1)"
    echo "- limit: ${LIM} GB"
    echo
    echo "Log tail (\`$D/$n.log\`):"; echo '```'; tail -n 30 "$D/$n.log" 2>/dev/null; echo '```'
  } > "$tmp"
  write_alert "queue STOPPED at test stage $n" "$tmp"; rm -f "$tmp"
  echo "$(date +%T) QUEUE STOPPED at test stage $n: see ALERT_queue.md" | tee -a "$LOG"
  touch "$D/queue_serial.finished"; exit 1
}

# test-split stage of group (a): no automatic second attempt, any failure stops the queue
cstage() { local n=$1; NO_RETRY=1 stage "$@"; [[ -f $D/$n.done ]] || stop_queue "$n"; }
# test-split stage elsewhere: no automatic second attempt, only dependents are skipped
tstage() { NO_RETRY=1 stage "$@"; }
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
git tag --list a1-prereg | grep -q a1-prereg || { lane_fail gate "tag a1-prereg missing: queue not started"; write_alert "queue not started: tag a1-prereg missing"; touch "$D/queue_serial.finished"; exit 2; }
sha256sum -c docs/prereg/locked_artifacts.sha256 > "$D/queue_serial_locked_artifacts.log" 2>&1 || { lane_fail gate "locked artifact hash mismatch (see $D/queue_serial_locked_artifacts.log)"; write_alert "queue not started: locked artifact hash mismatch"; touch "$D/queue_serial.finished"; exit 2; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | tee -a "$LOG"
echo "$(date +%T) tag present, locked artifacts verified" | tee -a "$LOG"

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
  echo "$(date +%T) queue finished, $nfail stage(s) not done: see ALERT_queue.md" | tee -a "$LOG"
else
  echo "$(date +%T) queue finished, no failures" | tee -a "$LOG"
fi
touch "$D/queue_serial.finished"
