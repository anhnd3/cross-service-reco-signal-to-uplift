#!/usr/bin/env bash
# X5 queue (docs/prereg/a1_x5_payments.md, tag a1-x5-prereg; docs/prereg/a1_x5_amendment_1.md, tag a1-x5-amend1): payments as a source domain. Serial, detached, resumable.
#   setsid nohup bash scripts/queue_x5.sh > artifacts/x5/queue_x5.stdout 2>&1 < /dev/null &
# s1 (download + filter, network-bound, nice 19, ionice idle, ~1 GB RSS, 4 threads) runs IMMEDIATELY after the gates, concurrently with X1 (user decision); every later stage
# WAITS (poll every 5 min) until artifacts/x1/queue_x1.finished exists, i.e. until the X1 GPU queue is over; X1 failures do not matter (the queues are independent).
#   Fallbacks, noted in queue_x5.notes: the X1 pid file names a dead process and no marker appeared for 30 min -> X1 is treated as ended; no X1 pid file for 72 h -> go.
# Order: gates -> s1 download + filter to the Small users (CPU 4 threads, nice 19, ionice idle, >= 100 GB free disk checked before each day) -> wait for X1
#   -> amendment 1, BEFORE any feature or tuning: s1b retail-brand leakage diagnostic (train origins, CPU) -> s1c decision (writes artifacts/x5/primary_block.txt = P or P_noretail and docs/results/x5_leak_diagnostic.md;
#      P if the diagnostic failed) -> s1d COMMIT of the diagnostic report (every later command refuses to run unless it is committed)
#   -> s2 top brands (P and P_noretail) -> s3 / s3n block P / P_noretail train (S2) -> s4 / s4n block P / P_noretail val (S3)
#   -> GPU: s5 tune (q5, q5p, q5pn x 3 outcomes) -> s6 final fits (boosters saved) -> s7 val report (both blocks, primary labelled) -> s8 COMMIT of the val report -> s9 / s9n blocks P / P_noretail test (S3)
#   -> s10 test scoring (once, saved boosters) -> s11 test report -> GPU-idle check -> queue_x5.finished.
# The test stages start only after the val report is committed (the code refuses otherwise). Compute rule: GPU only; XGBoost cuda; no LightGBM. CPU steps: 6 threads (download 4), nice 19.
# Memory: every stage under run_guarded (summed RSS, no swap). Exit 137 on a GPU stage -> one retry with 28 GB (the stage resumes at its first unfinished cell). A failure skips only its dependents.
# ALERT_x5.md is (re)written when a stage fails or is skipped and at the end. Restart = rerun the same command: stages with a .done marker are skipped, ingest resumes at the first missing day.
# Dry run: QUEUE_MOCK_DIR=<dir> bash scripts/queue_x5.sh  runs every stage against a fake `uv` and a fake commit (markers and logs go to <dir>/x5); MOCK_FAIL / MOCK_137 are regexes on the command line.
cd "$(dirname "$0")/.." || exit 1
export POLARS_MAX_THREADS=6 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 NUMEXPR_NUM_THREADS=6
renice -n 19 -p $$ > /dev/null 2>&1
LANE=x5; LIM=12
D=artifacts/x5
ALERT_OUT=ALERT_x5.md
X1_DONE=artifacts/x1/queue_x1.finished
X1_PID=artifacts/x1/queue_x1.pid
X1_NOTES=artifacts/x1/queue_x1.notes
POLL=300
COMMIT_CMD=(bash scripts/x5_commit_val.sh)
COMMIT_DIAG_CMD=(bash scripts/x5_commit_diag.sh)
CLI="python -m csr.modules.adoption.cli_x5"
if [[ -n ${QUEUE_MOCK_DIR:-} ]]; then
  D=$QUEUE_MOCK_DIR/x5; ALERT_OUT=$QUEUE_MOCK_DIR/ALERT_x5.md; POLL=1
  X1_DONE=$QUEUE_MOCK_DIR/x1_done; X1_PID=$QUEUE_MOCK_DIR/x1.pid; X1_NOTES=$QUEUE_MOCK_DIR/x1.notes
  COMMIT_CMD=(echo mock-commit); COMMIT_DIAG_CMD=(echo mock-commit-diag)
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
LOG=$D/queue_x5.log
source "$(dirname "$0")/lane_lib.sh"
UTIL=$D/gpu_util_queue.log
NOTES=$D/queue_x5.notes
lane_start
echo "----- queue start $(date '+%F %T') (commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)) -----" >> "$NOTES"; rm -f "$D/queue_x5.finished" "$D/gpu_stage_active" "$ALERT_OUT"
echo $$ > "$D/queue_x5.pid"
date '+%F %T' > "$D/queue_x5.started"

( while true; do
    echo "$(date +%F_%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | tr -d ' ') active=$([[ -f $D/gpu_stage_active ]] && echo 1 || echo 0) loadavg=$(cut -d' ' -f1 /proc/loadavg) mem_avail_gb=$(awk '/MemAvailable/ {printf "%.1f", $2/1048576}' /proc/meminfo) free_disk_gb=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)" >> "$UTIL"
    sleep 300
  done ) &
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
  [[ -n ${QUEUE_MOCK_DIR:-} ]] || cp "$ALERT_OUT" "$D/ALERT_x5.md"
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
  [[ -f $D/$n.done ]] || { write_alert "stage $n failed or was skipped (independent stages continue)"; echo "$(date +%T) $n not done: ALERT_x5.md updated" | tee -a "$LOG"; }
}

# ---- gates (before waiting: a missing registration must not wait for X1)
for tg in a1-x5-prereg a1-x5-amend1; do
  git tag --list "$tg" | grep -qx "$tg" || { lane_fail gate "tag $tg missing: queue not started"; write_alert "queue not started: tag $tg missing"; touch "$D/queue_x5.finished"; exit 2; }
done
sha256sum -c docs/prereg/locked_artifacts.sha256 > "$D/queue_x5_locked_artifacts_start.log" 2>&1 || { lane_fail gate "locked artifact hash mismatch"; write_alert "queue not started: locked artifact hash mismatch"; touch "$D/queue_x5.finished"; exit 2; }
echo "$(date +%T) prereg tags (a1-x5-prereg, a1-x5-amend1) present, locked artifacts verified; thread caps 6 (download 4), nice 19" | tee -a "$LOG"

echo "$(date +%T) stages: x5_s1_ingest -> x5_s1b_leak_diag -> x5_s1c_decide -> x5_s1d_commit_diag -> x5_s2_topk -> x5_s3_feat_train, x5_s3n_feat_train_nr, x5_s4_feat_val, x5_s4n_feat_val_nr -> x5_s5_tune -> x5_s6_run -> x5_s7_report_val -> x5_s8_commit_val -> x5_s9_feat_test, x5_s9n_feat_test_nr -> x5_s10_test -> x5_s11_test_report" | tee -a "$LOG"

# ======================= s1: download + filter (serial, 4 threads, nice 19, ionice idle, resumable; >= 100 GB free disk before each day) =======================
# Runs now, concurrently with X1 (network-bound, ~1 GB RSS); the heavy stages below wait for X1.
ING_T0=$(date '+%F %T')
echo "X5 payments download started concurrently with X1 at $ING_T0 (network-bound, nice 19, ionice idle, ~1 GB RSS)" | tee -a "$NOTES" >> "$LOG"
POLARS_MAX_THREADS=4 OMP_NUM_THREADS=4 LIM=10 NO_RETRY= stage x5_s1_ingest "" -- ionice -c3 nice -n 19 uv run $CLI ingest
ING_T1=$(date '+%F %T')
ING_STATE=$([[ -f $D/x5_s1_ingest.done ]] && echo finished || echo FAILED)
echo "X5 payments download $ING_STATE at $ING_T1" | tee -a "$NOTES" >> "$LOG"
echo "$(date '+%F %T') X5 payments download ran concurrently with X1 from $ING_T0 to $ING_T1 ($ING_STATE; network-bound, nice 19, ionice idle, ~1 GB RSS); X1 wall times in this window are flagged concurrent" >> "$X1_NOTES"
[[ -f $D/x5_s1_ingest.done ]] || { write_alert "stage x5_s1_ingest failed: dependents are skipped (X1 untouched)"; echo "$(date +%T) x5_s1_ingest not done: ALERT_x5.md written, dependents will be skipped" | tee -a "$LOG"; }

# ---- wait for the X1 queue (skipped when ingest failed: every later stage depends on it and is skipped at once)
waited=0; dead=0
while [[ -f $D/x5_s1_ingest.done && ! -f $X1_DONE ]]; do
  if [[ -f $X1_PID ]] && ! kill -0 "$(cat "$X1_PID")" 2>/dev/null; then dead=$((dead+1)); else dead=0; fi
  if [[ $dead -ge 6 ]]; then echo "X1 pid $(cat "$X1_PID") is dead without a finished marker for 30 min: treated as ended" | tee -a "$LOG"; echo "X1 queue ended without queue_x1.finished (dead pid): started anyway" >> "$NOTES"; break; fi
  if [[ ! -f $X1_PID && $waited -ge $((72*3600)) ]]; then echo "no X1 pid file after 72 h: starting anyway" | tee -a "$LOG"; echo "no X1 queue seen for 72 h: started anyway" >> "$NOTES"; break; fi
  [[ $((waited % 3600)) -eq 0 ]] && echo "$(date +%T) waiting for $X1_DONE (${waited}s)" | tee -a "$LOG"
  sleep "$POLL"; waited=$((waited + POLL))
done
if [[ -f $D/x5_s1_ingest.done ]]; then echo "$(date +%T) X1 is over (waited ${waited}s): X5 continues with the leak diagnostic" | tee -a "$LOG"; else echo "$(date +%T) ingest not done: not waiting for X1, dependents are skipped" | tee -a "$LOG"; fi
[[ -f artifacts/x1/ALERT_x1.md ]] && echo "X1 finished with an ALERT (see artifacts/x1/ALERT_x1.md); X5 is independent and ran anyway" >> "$NOTES"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | tee -a "$LOG"

# ---- amendment 1 (before ANY feature build or tuning): leakage diagnostic at the train origins (CPU, no model), the decision, and the commit of its report
POLARS_MAX_THREADS=4 OMP_NUM_THREADS=4 LIM=10 stage x5_s1b_leak_diag "x5_s1_ingest" -- uv run $CLI leak-diag
LIM=4 stage x5_s1c_decide "x5_s1_ingest" -- uv run $CLI decide --reason-file "$D/x5_s1b_leak_diag.failed"
[[ -f $D/x5_s1c_decide.done && ! -f $D/x5_s1b_leak_diag.done ]] && echo "leakage diagnostic not computed: P stays primary (amendment 1 section 4, fallback), P_noretail is the sensitivity arm; see docs/results/x5_leak_diagnostic.md" >> "$NOTES"
LIM=2 stage x5_s1d_commit_diag "x5_s1c_decide" -- "${COMMIT_DIAG_CMD[@]}"
[[ -f $D/primary_block.txt ]] && echo "primary block: $(cat "$D/primary_block.txt")" | tee -a "$LOG"
# s2: top brands (point in time; P and P_noretail); s3, s4: blocks P and P_noretail for the train origins (tier S2) and the val origins (tier S3)
LIM=8 stage x5_s2_topk "x5_s1_ingest x5_s1d_commit_diag" -- uv run $CLI topk
LIM=20 stage x5_s3_feat_train "x5_s2_topk" -- uv run $CLI features --split train --block P
LIM=20 stage x5_s3n_feat_train_nr "x5_s2_topk" -- uv run $CLI features --split train --block P_noretail
LIM=20 stage x5_s4_feat_val "x5_s2_topk" -- uv run $CLI features --split val --block P
LIM=20 stage x5_s4n_feat_val_nr "x5_s2_topk" -- uv run $CLI features --split val --block P_noretail
for s in x5_s1_ingest x5_s1c_decide x5_s1d_commit_diag x5_s2_topk x5_s3_feat_train x5_s3n_feat_train_nr x5_s4_feat_val x5_s4n_feat_val_nr; do [[ -f $D/$s.done ]] || { write_alert "stage $s failed or was skipped: X5 cannot continue to the GPU stages"; break; }; done

# ======================= GPU: s5 tune, s6 final fits, s7 val report =======================
gstage x5_s5_tune 16 "x5_s3_feat_train x5_s3n_feat_train_nr x5_s4_feat_val x5_s4n_feat_val_nr" -- uv run $CLI tune
gstage x5_s6_run 20 "x5_s5_tune" -- uv run $CLI run
gstage x5_s7_report_val 12 "x5_s6_run" -- uv run $CLI report

# ======================= s8: commit the val report (the test guard needs it committed), then the test =======================
LIM=2 stage x5_s8_commit_val "x5_s7_report_val" -- "${COMMIT_CMD[@]}"
LIM=20 stage x5_s9_feat_test "x5_s8_commit_val" -- uv run $CLI features --split test --block P
LIM=20 stage x5_s9n_feat_test_nr "x5_s8_commit_val" -- uv run $CLI features --split test --block P_noretail
NO_RETRY=1 gstage x5_s10_test 20 "x5_s8_commit_val x5_s9_feat_test x5_s9n_feat_test_nr" -- uv run $CLI test
NO_RETRY=1 gstage x5_s11_test_report 12 "x5_s10_test" -- uv run $CLI test-report

# ======================= end =======================
python3 - "$UTIL" <<'PY' > "$D/gpu_idle_check_queue.txt"
import sys
run, worst = 0, 0
for ln in open(sys.argv[1]):
    p = ln.split()
    if len(p) < 4: continue
    if p[1].startswith("0%") and p[3] == "active=1": run += 1; worst = max(worst, run)
    else: run = 0
print(f"gpu idle check: longest run of 0% samples while a GPU stage was active = {worst} samples")
PY
tee -a "$LOG" < "$D/gpu_idle_check_queue.txt"
sha256sum -c docs/prereg/locked_artifacts.sha256 > "$D/queue_x5_locked_artifacts_end.log" 2>&1 && echo "$(date +%T) locked artifacts verified at the end (6 OK)" | tee -a "$LOG" || { lane_fail gate "locked artifact hash mismatch at the end"; echo "locked artifacts MISMATCH at the end" >> "$NOTES"; }
nfail=0
while IFS= read -r l; do n=$(awk '{print $3}' <<< "$l"); [[ -f $D/$n.done ]] || nfail=$((nfail+1)); done < "$D/lane_${LANE}.failures"
if [[ $nfail -gt 0 ]]; then
  write_alert "queue finished: $nfail stage(s) failed or skipped"
  echo "$(date +%T) queue finished, $nfail stage(s) not done: see ALERT_x5.md" | tee -a "$LOG"
else
  echo "$(date +%T) queue finished, no failures" | tee -a "$LOG"
fi
touch "$D/queue_x5.finished"
