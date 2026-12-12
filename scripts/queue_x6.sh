#!/usr/bin/env bash
# X6 queue (docs/prereg/a1_x6_signal_ext.md, tag a1-x6-prereg): long lookback, reviews, receipts, pseudo-sectors and a source lattice. Serial, detached, resumable. NOT started by the agent that wrote it.
#   setsid nohup bash scripts/queue_x6.sh >> artifacts/x6/queue_x6.stdout 2>&1 < /dev/null &
# Order (section 13): locked-artifacts and tag gates -> x6_s0 registry check, coverage check -> s1 history indexes (CPU) -> s1b E0a -> s1c COMMIT of the E0a report
#   -> s2 / s3 blocks V and L (train S2, val S3) -> s4 receipts leakage diagnostic (train origins, CPU) -> s4b decide -> s4c COMMIT of the diagnostic report (every receipts stage refuses without it)
#   -> s5 / s6 blocks R and R_nocat (train, val) -> s7 k-means (GPU, stored assignment + sha256) -> s7b / s7c block S (train, val) -> s8 X5 reuse identity checks
#   -> GPU: s9 tuning (groups e1, ref, rcpt, s, top) -> s10 final fits (boosters saved) -> s11 lattice (32 subsets x 3 targets) -> s12 val report -> s13 COMMIT of the val report
#   -> s14 blocks (test) -> s15 test scoring once (saved boosters) -> s16 full-scope index and E0b -> s17 test report -> GPU-idle check -> queue_x6.finished.
# The test stages start only after the val report is committed (the code refuses otherwise). Compute rule: GPU only for models, k-means and the bootstrap; XGBoost cuda; no LightGBM.
# CPU steps: 6 threads, nice 19. Every stage runs under run_guarded (summed RSS, no swap): indexes 12 GB, features 20, receipts features 20, tuning 16, final fits / lattice / test 20, reports 12;
# one retry with 28 GB after an exit 137 (every stage except the git commits; cstage for CPU stages, gstage for GPU stages). A failure skips only its dependents; the val report never waits for the optional arms and states which arms are missing.
# Timed stages run alone (this queue is serial): the receipts build wall time and peak RSS are in artifacts/x6/stage_*.json and the .time files, and are reported in the val report.
# ALERT_x6.md is (re)written when a stage fails or is skipped and at the end. Restart = rerun the same command: stages with a .done marker are skipped. The notes file is appended, never truncated.
# Dry run: QUEUE_MOCK_DIR=<dir> bash scripts/queue_x6.sh  runs against a fake `uv` and fake commits (markers and logs go to <dir>/x6); MOCK_FAIL / MOCK_137 are regexes on the command line.
cd "$(dirname "$0")/.." || exit 1
export POLARS_MAX_THREADS=6 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 NUMEXPR_NUM_THREADS=6
renice -n 19 -p $$ > /dev/null 2>&1
LANE=x6; LIM=12
D=artifacts/x6
ALERT_OUT=ALERT_x6.md
COMMIT_VAL=(bash scripts/x6_commit_val.sh)
COMMIT_DIAG=(bash scripts/x6_commit_diag.sh)
COMMIT_E0A=(bash scripts/x6_commit_e0a.sh)
CLI="python -m csr.modules.adoption.cli_x6"
if [[ -n ${QUEUE_MOCK_DIR:-} ]]; then
  D=$QUEUE_MOCK_DIR/x6; ALERT_OUT=$QUEUE_MOCK_DIR/ALERT_x6.md
  COMMIT_VAL=(echo mock-commit-val); COMMIT_DIAG=(echo mock-commit-diag); COMMIT_E0A=(echo mock-commit-e0a)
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
LOG=$D/queue_x6.log
source "$(dirname "$0")/lane_lib.sh"
UTIL=$D/gpu_util_queue.log
NOTES=$D/queue_x6.notes
lane_start
echo "----- queue start $(date '+%F %T') (commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)) -----" >> "$NOTES"; rm -f "$D/queue_x6.finished" "$D/gpu_stage_active" "$ALERT_OUT"
echo $$ > "$D/queue_x6.pid"
date '+%F %T' >> "$D/queue_x6.started"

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
  [[ -n ${QUEUE_MOCK_DIR:-} ]] || cp "$ALERT_OUT" "$D/ALERT_x6.md"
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
  [[ -f $D/$n.done ]] || { write_alert "stage $n failed or was skipped (independent stages continue)"; echo "$(date +%T) $n not done: ALERT_x6.md updated" | tee -a "$LOG"; }
}

# CPU stage with the same exit-137 rule as a GPU stage (prereg section 13: "one retry at 28 GB after an exit 137" applies to every stage): cstage NAME LIMIT_GB "DEPS" -- command...
# (no ALERT of its own: a CPU failure is reported by the dependents check, the end-of-queue alert and the notes). Env assignments in front of the call (thread caps) are kept for the retry.
cstage() {
  local n=$1 lim=$2; shift 2
  LIM=$lim stage "$n" "$@"
  if [[ ! -f $D/$n.done ]] && grep -q '^exit 137' "$D/$n.failed" 2>/dev/null && [[ $lim -lt 28 ]]; then
    echo "$(date +%T) $n killed at $lim GB: one retry with 28 GB" | tee -a "$LOG"; echo "$n: exit 137 at $lim GB, retried once with 28 GB" >> "$NOTES"
    LIM=28 stage "$n" "$@"
    [[ -f $D/$n.done ]] && echo "$n: retry at 28 GB succeeded" >> "$NOTES"
  fi
}

# ---- gates (before anything else)
git tag --list a1-x6-prereg | grep -qx a1-x6-prereg || { lane_fail gate "tag a1-x6-prereg missing: queue not started"; write_alert "queue not started: tag a1-x6-prereg missing"; touch "$D/queue_x6.finished"; exit 2; }
sha256sum -c docs/prereg/locked_artifacts.sha256 > "$D/queue_x6_locked_artifacts_start.log" 2>&1 || { lane_fail gate "locked artifact hash mismatch"; write_alert "queue not started: locked artifact hash mismatch"; touch "$D/queue_x6.finished"; exit 2; }
echo "$(date +%T) prereg tag (a1-x6-prereg) present, locked artifacts verified; thread caps 6, nice 19" | tee -a "$LOG"
[[ -f artifacts/x4/gate_boot.json ]] && grep -q '"pass": true' artifacts/x4/gate_boot.json || echo "bootstrap gate artifacts/x4/gate_boot.json missing or not passed: the reports will refuse (no CI)" >> "$NOTES"
echo "$(date +%T) stages: x6_s0_registry_check, x6_s0b_coverage -> x6_s1_index -> x6_s1b_e0a -> x6_s1c_commit_e0a -> x6_s2_v_train, x6_s2b_l_train, x6_s3_v_val, x6_s3b_l_val -> x6_s4_leak_diag -> x6_s4b_decide -> x6_s4c_commit_diag -> x6_s5_r_train, x6_s5n_rn_train, x6_s6_r_val, x6_s6n_rn_val -> x6_s7_kmeans -> x6_s7b_s_train, x6_s7c_s_val -> x6_s8_check_reuse -> x6_s9_tune_{e1,ref,rcpt,s,top} -> x6_s10_run_{e1,ref,rcpt,s,top} -> x6_s11_lattice -> x6_s12_report_val -> x6_s13_commit_val -> x6_s14_*_test -> x6_s15_test_* -> x6_s16_index_full, x6_s16b_e0b -> x6_s17_test_report" | tee -a "$LOG"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | tee -a "$LOG"

# ======================= s0 to s1: checks, indexes, E0a (CPU) =======================
cstage x6_s0_registry_check 4 "" -- uv run $CLI registry-check
cstage x6_s0b_coverage 6 "" -- uv run $CLI coverage-check
cstage x6_s1_index 12 "x6_s0b_coverage" -- uv run $CLI index --scope dev
cstage x6_s1b_e0a 12 "x6_s1_index" -- uv run $CLI e0a
LIM=2 stage x6_s1c_commit_e0a "x6_s1b_e0a" -- "${COMMIT_E0A[@]}"

# ======================= s2 / s3: blocks V and L (train S2, val S3) =======================
cstage x6_s2_v_train 20 "x6_s0b_coverage x6_s1c_commit_e0a" -- uv run $CLI features --block V --split train
cstage x6_s2b_l_train 20 "x6_s0b_coverage x6_s1c_commit_e0a" -- uv run $CLI features --block L --split train
cstage x6_s3_v_val 20 "x6_s2_v_train" -- uv run $CLI features --block V --split val
cstage x6_s3b_l_val 20 "x6_s2b_l_train" -- uv run $CLI features --block L --split val

# ======================= s4: receipts leakage diagnostic (before any receipts feature), decision, commit =======================
POLARS_MAX_THREADS=4 OMP_NUM_THREADS=4 cstage x6_s4_leak_diag 10 "x6_s0b_coverage" -- uv run $CLI leak-diag
LIM=4 stage x6_s4b_decide "x6_s0b_coverage" -- uv run $CLI decide --reason-file "$D/x6_s4_leak_diag.failed"
[[ -f $D/x6_s4b_decide.done && ! -f $D/x6_s4_leak_diag.done ]] && echo "leakage diagnostic not computed: R stays primary (section 7.1), R_nocat is the sensitivity arm; see docs/results/x6_leak_diagnostic.md" >> "$NOTES"
LIM=2 stage x6_s4c_commit_diag "x6_s4b_decide" -- "${COMMIT_DIAG[@]}"
[[ -f $D/primary_receipts_block.txt ]] && echo "primary receipts block: $(cat "$D/primary_receipts_block.txt")" | tee -a "$LOG"

# ======================= s5 / s6: receipts blocks R and R_nocat (train, val) =======================
cstage x6_s5_r_train 20 "x6_s4c_commit_diag" -- uv run $CLI features --block R --split train
cstage x6_s5n_rn_train 20 "x6_s4c_commit_diag" -- uv run $CLI features --block R_nocat --split train
cstage x6_s6_r_val 20 "x6_s5_r_train" -- uv run $CLI features --block R --split val
cstage x6_s6n_rn_val 20 "x6_s5n_rn_train" -- uv run $CLI features --block R_nocat --split val

# ======================= s7: pseudo-sectors (k-means on the GPU, stored assignment), block S =======================
gstage x6_s7_kmeans 8 "x6_s0b_coverage" -- uv run $CLI kmeans
cstage x6_s7b_s_train 20 "x6_s7_kmeans" -- uv run $CLI features --block S --split train
cstage x6_s7c_s_val 20 "x6_s7b_s_train" -- uv run $CLI features --block S --split val
for s in x6_s0b_coverage x6_s1c_commit_e0a x6_s3_v_val x6_s3b_l_val x6_s4c_commit_diag x6_s6_r_val x6_s6n_rn_val x6_s7c_s_val; do [[ -f $D/$s.done ]] || { write_alert "stage $s failed or was skipped: dependent arms wait (independent arms continue)"; break; }; done

# ======================= GPU: s8 reuse check, s9 tune, s10 final fits, s11 lattice, s12 val report =======================
gstage x6_s8_check_reuse 16 "x6_s0b_coverage" -- uv run $CLI check-reuse
gstage x6_s9_tune_e1 16 "x6_s8_check_reuse x6_s3_v_val x6_s3b_l_val" -- uv run $CLI tune --group e1
gstage x6_s9_tune_ref 16 "x6_s8_check_reuse" -- uv run $CLI tune --group ref
gstage x6_s9_tune_rcpt 16 "x6_s8_check_reuse x6_s6_r_val x6_s6n_rn_val" -- uv run $CLI tune --group rcpt
gstage x6_s9_tune_s 16 "x6_s8_check_reuse x6_s7c_s_val" -- uv run $CLI tune --group s
gstage x6_s9_tune_top 16 "x6_s8_check_reuse x6_s3_v_val x6_s3b_l_val x6_s6_r_val x6_s6n_rn_val" -- uv run $CLI tune --group top
gstage x6_s10_run_e1 20 "x6_s9_tune_e1" -- uv run $CLI run --group e1
gstage x6_s10_run_ref 20 "x6_s9_tune_ref" -- uv run $CLI run --group ref
gstage x6_s10_run_rcpt 20 "x6_s9_tune_rcpt" -- uv run $CLI run --group rcpt
gstage x6_s10_run_s 20 "x6_s9_tune_s" -- uv run $CLI run --group s
gstage x6_s10_run_top 20 "x6_s9_tune_top" -- uv run $CLI run --group top
gstage x6_s11_lattice 20 "x6_s9_tune_top x6_s0_registry_check" -- uv run $CLI lattice
gstage x6_s12_report_val 12 "x6_s10_run_e1" -- uv run $CLI report

# ======================= s13: commit the val report (the test guard needs it committed), then the test =======================
LIM=2 stage x6_s13_commit_val "x6_s12_report_val" -- "${COMMIT_VAL[@]}"
cstage x6_s14_v_test 20 "x6_s13_commit_val" -- uv run $CLI features --block V --split test
cstage x6_s14b_l_test 20 "x6_s13_commit_val" -- uv run $CLI features --block L --split test
cstage x6_s14c_r_test 20 "x6_s13_commit_val x6_s6_r_val" -- uv run $CLI features --block R --split test
cstage x6_s14d_rn_test 20 "x6_s13_commit_val x6_s6n_rn_val" -- uv run $CLI features --block R_nocat --split test
cstage x6_s14e_s_test 20 "x6_s13_commit_val x6_s7c_s_val" -- uv run $CLI features --block S --split test
NO_RETRY=1 gstage x6_s15_test_e1 20 "x6_s13_commit_val x6_s14_v_test x6_s14b_l_test x6_s10_run_e1" -- uv run $CLI test --group e1
NO_RETRY=1 gstage x6_s15_test_ref 20 "x6_s13_commit_val x6_s10_run_ref" -- uv run $CLI test --group ref
NO_RETRY=1 gstage x6_s15_test_rcpt 20 "x6_s13_commit_val x6_s14c_r_test x6_s14d_rn_test x6_s10_run_rcpt" -- uv run $CLI test --group rcpt
NO_RETRY=1 gstage x6_s15_test_s 20 "x6_s13_commit_val x6_s14e_s_test x6_s10_run_s" -- uv run $CLI test --group s
NO_RETRY=1 gstage x6_s15_test_top 20 "x6_s13_commit_val x6_s14_v_test x6_s14b_l_test x6_s14c_r_test x6_s14d_rn_test x6_s10_run_top" -- uv run $CLI test --group top
NO_RETRY=1 gstage x6_s15_test_lattice 20 "x6_s15_test_top x6_s11_lattice" -- uv run $CLI test-lattice
cstage x6_s16_index_full 12 "x6_s13_commit_val x6_s1_index" -- uv run $CLI index --scope full
cstage x6_s16b_e0b 12 "x6_s16_index_full" -- uv run $CLI e0b
NO_RETRY=1 gstage x6_s17_test_report 12 "x6_s15_test_e1" -- uv run $CLI test-report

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
sha256sum -c docs/prereg/locked_artifacts.sha256 > "$D/queue_x6_locked_artifacts_end.log" 2>&1 && echo "$(date +%T) locked artifacts verified at the end" | tee -a "$LOG" || { lane_fail gate "locked artifact hash mismatch at the end"; echo "locked artifacts MISMATCH at the end" >> "$NOTES"; }
nfail=0
while IFS= read -r l; do n=$(awk '{print $3}' <<< "$l"); [[ -f $D/$n.done ]] || nfail=$((nfail+1)); done < "$D/lane_${LANE}.failures"
if [[ $nfail -gt 0 ]]; then
  write_alert "queue finished: $nfail stage(s) failed or skipped"
  echo "$(date +%T) queue finished, $nfail stage(s) not done: see ALERT_x6.md" | tee -a "$LOG"
else
  echo "$(date +%T) queue finished, no failures" | tee -a "$LOG"
fi
touch "$D/queue_x6.finished"
