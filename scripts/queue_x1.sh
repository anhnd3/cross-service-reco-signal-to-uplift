#!/usr/bin/env bash
# X1 queue (docs/prereg/a1_signal.md section 8 + the dated deviation of 05/12/2026): GPU only, serial, one stage at a time, detached from the terminal.
#   setsid nohup bash scripts/queue_x1.sh > artifacts/x1/queue_x1.stdout 2>&1 < /dev/null &
# Uses scripts/lane_lib.sh (stage runner with .done skip, run_guarded, markers, failure list). Stages with a .done marker are skipped on a restart, and the stage commands
# themselves resume at the first unfinished cell (tuning: the finished studies of the .partial.json checkpoint; final fits: the cells whose json and preds exist).
# Order:  s0 preflight -> s1 SASRec tuning (9 studies, 4.5 GPU-h) -> s2 SASRec final fits (3 outcomes x 3 variants x 3 seeds) -> s3 TabM Q6 tuning (3 studies, 3 GPU-h)
#   -> s4 TabM final fits (3 seeds) -> s5 GRU-L (untuned, seed 17) -> s6 hybrid XGBoost-GPU Q6 +/- SASRec (A1, cross-fitted, in-sample control) and late fusion
#   -> s7 val report (docs/results/x1_val_report.md; GPU bootstrap, 1000 replicates, seed 17, Holm, r >= 6.4% and CI lower bound > 0)
#   -> t0 test preflight -> t1..t5 the same arms scored once on the test origins (no retuning; the val parameters) -> t6 test report -> GPU-idle check -> queue_x1.finished.
# The test stages start only after the val report is written. Compute rule: GPU only; no LightGBM, no CatBoost training. CPU steps run with 6 threads and nice 19.
# Memory: every stage runs under run_guarded (summed RSS limit, no swap): 10 GB for the GPU stages of X1 (prereg), exit 137 -> one retry with 28 GB (the stage resumes at its
#   first unfinished cell, so no cell is computed twice). Test stages never get a second automatic attempt except that 137 retry. A failure skips only the dependents of the stage.
# ALERT_x1.md is (re)written as soon as a stage fails or is skipped, and at the end.
# Dry run: QUEUE_MOCK_DIR=<dir> bash scripts/queue_x1.sh  runs every stage against a fake `uv` (markers and logs go to <dir>/x1); MOCK_FAIL / MOCK_137 are regexes on the stage command line.
cd "$(dirname "$0")/.." || exit 1
export POLARS_MAX_THREADS=6 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 NUMEXPR_NUM_THREADS=6
renice -n 19 -p $$ > /dev/null 2>&1
LANE=x1; LIM=10
D=artifacts/x1
ALERT_OUT=ALERT_x1.md
UTIL_INT=300
if [[ -n ${QUEUE_MOCK_DIR:-} ]]; then
  D=$QUEUE_MOCK_DIR/x1; ALERT_OUT=$QUEUE_MOCK_DIR/ALERT_x1.md; UTIL_INT=1
  mkdir -p "$QUEUE_MOCK_DIR/bin" "$D"
  cat > "$QUEUE_MOCK_DIR/bin/uv" <<'MOCK'
#!/usr/bin/env bash
echo "mock uv $*"
key=$(printf '%s' "$*" | md5sum | cut -c1-12)
if [[ -n ${MOCK_137:-} && "$*" =~ $MOCK_137 && ! -f $QUEUE_MOCK_DIR/seen_$key ]]; then touch "$QUEUE_MOCK_DIR/seen_$key"; echo "run_guarded: killed at 10.3 GB > 10.0 GB" >&2; exit 137; fi
if [[ -n ${MOCK_FAIL:-} && "$*" =~ $MOCK_FAIL ]]; then echo "RuntimeError: mock failure" >&2; exit 1; fi
exit 0
MOCK
  chmod +x "$QUEUE_MOCK_DIR/bin/uv"; export PATH=$QUEUE_MOCK_DIR/bin:$PATH
fi
mkdir -p "$D"
LOG=$D/queue_x1.log
source "$(dirname "$0")/lane_lib.sh"
UTIL=$D/gpu_util_queue.log
NOTES=$D/queue_x1.notes
lane_start
echo "----- queue start $(date '+%F %T') (commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)) -----" >> "$NOTES"; rm -f "$D/queue_x1.finished" "$D/gpu_stage_active" "$ALERT_OUT"
echo $$ > "$D/queue_x1.pid"
date '+%F %T' > "$D/queue_x1.started"

bash scripts/x1_gpu_watch.sh "$D" "$UTIL_INT" &
LOGGER=$!
trap 'kill $LOGGER 2>/dev/null' EXIT

write_alert() {   # $1 = title
  {
    echo "# ALERT: $1 ($(date '+%F %T'))"
    echo
    echo "Read this first. Stage logs are \`$D/<stage>.log\`, reasons \`$D/<stage>.failed\`. The queue keeps going: only the dependents of a failed stage are skipped."
    echo
    echo "Stages that failed or were skipped and are still not done:"
    local line n
    while IFS= read -r line; do
      n=$(awk '{print $3}' <<< "$line")
      [[ -f $D/$n.done ]] || echo "- $line"
    done < "$D/lane_${LANE}.failures"
    [[ -s $NOTES ]] && { echo; echo "Notes:"; sed 's/^/- /' "$NOTES"; }
  } > "$ALERT_OUT"
  [[ -n ${QUEUE_MOCK_DIR:-} ]] || cp "$ALERT_OUT" "$D/ALERT_x1.md"
}

# GPU stage: gstage NAME LIMIT_GB "DEPS" -- command...  (exit 137 -> one retry with 28 GB; the command resumes at its first unfinished cell)
gstage() {
  local n=$1 lim=$2; shift 2
  GPU_STAGE=1 LIM=$lim stage "$n" "$@"
  if [[ ! -f $D/$n.done ]] && grep -q '^exit 137' "$D/$n.failed" 2>/dev/null && [[ $lim -lt 28 ]]; then
    echo "$(date +%T) $n killed at $lim GB: one retry with 28 GB" | tee -a "$LOG"; echo "$n: exit 137 at $lim GB, retried once with 28 GB" >> "$NOTES"
    GPU_STAGE=1 LIM=28 stage "$n" "$@"
    [[ -f $D/$n.done ]] && echo "$n: retry at 28 GB succeeded" >> "$NOTES"
  fi
  [[ -f $D/$n.done ]] || { write_alert "stage $n failed or was skipped (independent stages continue)"; echo "$(date +%T) $n not done: ALERT_x1.md updated" | tee -a "$LOG"; }
}
# test-split GPU stage: no second automatic attempt other than the 137 retry (cells already scored are not scored again)
tgstage() { NO_RETRY=1 gstage "$@"; }

# ---- gates
sha256sum -c docs/prereg/locked_artifacts.sha256 > "$D/queue_x1_locked_artifacts_start.log" 2>&1 || { lane_fail gate "locked artifact hash mismatch (see $D/queue_x1_locked_artifacts_start.log)"; write_alert "queue not started: locked artifact hash mismatch"; touch "$D/queue_x1.finished"; exit 2; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | tee -a "$LOG"
echo "$(date +%T) locked artifacts verified (6 OK); thread caps 6, nice 19; commit $(git rev-parse --short HEAD)" | tee -a "$LOG"

X=artifacts/m2b/trackm
XT=$X/x1_test
PS=$X/x1_params_sasrec.json
PT=$X/x1_params_tabm.json
REF_VAL=artifacts/runs/20261129-140148_a1-ladder-s3_96808d5/preds.parquet
REF_TEST=artifacts/runs/20261203-144104_a1-ladder-s3_90717d3/preds.parquet
mkdir -p "$X/x1" "$XT"

# ======================= s0 preflight (CUDA, tag, deviation commit, thread caps, inputs) =======================
GPU_STAGE= LIM=8 stage x1_s0_preflight "" -- uv run python scripts/x1_preflight.py
[[ -f $D/x1_s0_preflight.done ]] || { write_alert "preflight FAILED: no X1 stage runs"; echo "$(date +%T) preflight failed: queue ends" | tee -a "$LOG"; touch "$D/queue_x1.finished"; exit 2; }

# ======================= val: SASRec, TabM, GRU-L, hybrid =======================
gstage x1_s1_tune_sasrec 10 "x1_s0_preflight" -- uv run csr adoption x1-tune --kind sasrec --tier S2 --outcomes A1,B1,B2 --variants all,target,shuffle --budget-h 4.5 --no-concurrent
gstage x1_s2_run_sasrec 10 "x1_s1_tune_sasrec" -- uv run csr adoption x1-run --kind sasrec --tier-train S2 --tier-eval S3 --outcomes A1,B1,B2 --variants all,target,shuffle \
  --seeds 17,23,42 --params $PS
gstage x1_s3_tune_tabm 10 "x1_s0_preflight" -- uv run csr adoption x1-tab-tune --tier S2 --outcomes A1,B1,B2 --budget-h 3 --no-concurrent
gstage x1_s4_run_tabm 10 "x1_s3_tune_tabm" -- uv run csr adoption x1-tab-run --tier-train S2 --tier-eval S3 --outcomes A1,B1,B2 --seeds 17,23,42 --params $PT
gstage x1_s5_run_gru_l 10 "x1_s0_preflight" -- uv run csr adoption x1-run --kind gru_l --tier-train S2 --tier-eval S3 --outcomes A1,B1,B2 --variants all --seeds 17
gstage x1_s6_hybrid_xgb 10 "x1_s1_tune_sasrec" -- uv run csr adoption x1-hybrid-xgb --tier-train S2 --tier-eval S3 --outcome A1 --seed 17 --params $PS \
  --xgb-params artifacts/x4/params/xgb.json --ref-preds $REF_VAL

# ======================= s7 val report (GPU bootstrap, 1000 replicates, seed 17; arms that exist) =======================
GPU_STAGE=1 LIM=20 stage x1_s7_val_report "x1_s0_preflight" -- uv run csr adoption x1-report --split val --seed 17 --seeds 17,23,42 --n-boot 1000 --report docs/results/x1_val_report.md
for a in x1_s2_run_sasrec x1_s4_run_tabm x1_s5_run_gru_l x1_s6_hybrid_xgb; do [[ -f $D/$a.done ]] || echo "val report written without the arm of $a (stage not done)" >> "$NOTES"; done
[[ -f $D/x1_s7_val_report.done ]] || write_alert "val report failed: the test stages are skipped"

# ======================= test: each arm scored once, after the val report, with the val parameters (no retuning) =======================
GPU_STAGE= LIM=8 stage x1_t0_preflight_test "x1_s7_val_report" -- uv run python scripts/x1_preflight.py --test --out artifacts/x1/preflight_test.json
tgstage x1_t1_sasrec_all 10 "x1_t0_preflight_test x1_s2_run_sasrec" -- uv run csr adoption x1-run --kind sasrec --tier-train S2 --tier-eval S3 --outcomes A1,B1,B2 --variants all \
  --seeds 17,23,42 --params $PS --split test --out $XT
tgstage x1_t2_sasrec_variants 10 "x1_t0_preflight_test x1_s2_run_sasrec" -- uv run csr adoption x1-run --kind sasrec --tier-train S2 --tier-eval S3 --outcomes A1,B1,B2 \
  --variants target,shuffle --seeds 17 --params $PS --split test --out $XT
tgstage x1_t3_tabm 10 "x1_t0_preflight_test x1_s4_run_tabm" -- uv run csr adoption x1-tab-run --tier-train S2 --tier-eval S3 --outcomes A1,B1,B2 --seeds 17,23,42 --params $PT --split test --out $XT
tgstage x1_t4_gru_l 10 "x1_t0_preflight_test x1_s5_run_gru_l" -- uv run csr adoption x1-run --kind gru_l --tier-train S2 --tier-eval S3 --outcomes A1,B1,B2 --variants all --seeds 17 --split test --out $XT
tgstage x1_t5_hybrid_xgb 10 "x1_t0_preflight_test x1_s6_hybrid_xgb" -- uv run csr adoption x1-hybrid-xgb --tier-train S2 --tier-eval S3 --outcome A1 --seed 17 --params $PS \
  --xgb-params artifacts/x4/params/xgb.json --ref-preds $REF_TEST --split test --out $XT
GPU_STAGE=1 LIM=20 NO_RETRY=1 stage x1_t6_test_report "x1_t0_preflight_test" -- uv run csr adoption x1-report --split test --seed 17 --seeds 17,23,42 --n-boot 1000 --report docs/results/x1_test_report.md
for a in x1_t1_sasrec_all x1_t2_sasrec_variants x1_t3_tabm x1_t4_gru_l x1_t5_hybrid_xgb; do [[ -f $D/$a.done ]] || echo "test report written without the arm of $a (stage not done)" >> "$NOTES"; done
[[ -f $D/x1_t6_test_report.done ]] || write_alert "test report failed (the test scores are on disk; the report may be re-run, nothing is re-fitted)"

# ======================= end: locked artifacts, GPU-idle check, finish marker =======================
sha256sum -c docs/prereg/locked_artifacts.sha256 > "$D/queue_x1_locked_artifacts_end.log" 2>&1 && echo "$(date +%T) locked artifacts verified at the end (6 OK)" | tee -a "$LOG" || { lane_fail gate "locked artifact hash mismatch at the end"; echo "locked artifacts MISMATCH at the end" >> "$NOTES"; }
python3 - "$UTIL" <<'PY' > "$D/gpu_idle_check_queue.txt"
import re, sys
run, worst, n_active, n_zero = 0, 0, 0, 0
for ln in open(sys.argv[1]):
    m = re.search(r"util=(\d+).*active=(\d)", ln)
    if not m: continue
    if m.group(2) == "1":
        n_active += 1
        if int(m.group(1)) == 0: run += 1; n_zero += 1; worst = max(worst, run)
        else: run = 0
    else: run = 0
print(f"gpu idle check: samples while a GPU stage was active = {n_active}, of which 0% = {n_zero}, longest run of 0% samples = {worst} (5-minute samples)")
PY
tee -a "$LOG" < "$D/gpu_idle_check_queue.txt"
nfail=0
while IFS= read -r l; do n=$(awk '{print $3}' <<< "$l"); [[ -f $D/$n.done ]] || nfail=$((nfail+1)); done < "$D/lane_${LANE}.failures"
if [[ $nfail -gt 0 ]]; then
  write_alert "queue finished: $nfail stage(s) failed or skipped"
  echo "$(date +%T) queue finished, $nfail stage(s) not done: see ALERT_x1.md" | tee -a "$LOG"
else
  echo "$(date +%T) queue finished, no failures" | tee -a "$LOG"
fi
touch "$D/queue_x1.finished"
