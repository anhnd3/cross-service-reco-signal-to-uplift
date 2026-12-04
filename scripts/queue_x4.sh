#!/usr/bin/env bash
# X4 queue (docs/prereg/a1_x4_learners.md + a1_x4_amendment_1.md): GPU only, serial, one stage at a time, detached from the terminal.
#   setsid nohup bash scripts/queue_x4.sh > artifacts/x4/queue_x4.stdout 2>&1 < /dev/null &
# Uses scripts/lane_lib.sh (stage runner with .done skip, run_guarded, markers, failure list). Stages with a .done marker are skipped on a restart.
# Order (amendment 1, c):  s0 GPU bootstrap validation gate -> s1 TabM -> s2 XGBoost-GPU -> s3 futility check (its own stage, writes artifacts/x4/futility.json)
#   -> s4 RealMLP -> s5 TabICLv2 -> s6 XGBoost variants -> s7 ensemble -> s8 X4 report -> s9 remaining X1 (Q6 TabM, SASRec, hybrid, GRU-L, X1 report).
#   Branch STOP of the futility rule: s4, s5, s6 and s9 are skipped; s7 and s8 still run.  The early-stop rule (a P1 arm > 10% below LGBM on A1) removes RealMLP / the variants.
# Compute rule: GPU only. No LightGBM and no CatBoost. CPU steps run with 6 threads and nice 19. Every GPU stage asserts CUDA.
# Memory: every stage runs under run_guarded (summed RSS limit, no swap). Exit 137 -> one retry with 28 GB. A failure skips only the dependents of the stage.
# Gate failure: ALERT_x4.md is written at once, GPU stages still save predictions, and no stage that reports a CI (s8) runs.
# Dry run: QUEUE_MOCK_DIR=<dir> bash scripts/queue_x4.sh  runs every stage against a fake `uv` (markers and logs go to <dir>/x4);
#   MOCK_FAIL / MOCK_137 are regexes on the stage command line; MOCK_FUT='{"branch": "STOP", ...}' is what the fake x4-futility writes.
cd "$(dirname "$0")/.." || exit 1
export POLARS_MAX_THREADS=6 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 NUMEXPR_NUM_THREADS=6
renice -n 19 -p $$ > /dev/null 2>&1
LANE=x4; LIM=20
D=artifacts/x4
ALERT_OUT=ALERT_x4.md
UTIL_INT=60
if [[ -n ${QUEUE_MOCK_DIR:-} ]]; then
  D=$QUEUE_MOCK_DIR/x4; ALERT_OUT=$QUEUE_MOCK_DIR/ALERT_x4.md; UTIL_INT=1
  mkdir -p "$QUEUE_MOCK_DIR/bin" "$D"
  cat > "$QUEUE_MOCK_DIR/bin/uv" <<'MOCK'
#!/usr/bin/env bash
echo "mock uv $*"
key=$(printf '%s' "$*" | md5sum | cut -c1-12)
if [[ -n ${MOCK_137:-} && "$*" =~ $MOCK_137 && ! -f $QUEUE_MOCK_DIR/seen_$key ]]; then touch "$QUEUE_MOCK_DIR/seen_$key"; echo "run_guarded: killed at 20.3 GB > 20.0 GB" >&2; exit 137; fi
if [[ -n ${MOCK_FAIL:-} && "$*" =~ $MOCK_FAIL ]]; then echo "RuntimeError: mock failure" >&2; exit 1; fi
if [[ "$*" == *x4-futility* && -n ${MOCK_FUT:-} ]]; then echo "$MOCK_FUT" > "$QUEUE_MOCK_DIR/x4/futility.json"; fi
exit 0
MOCK
  chmod +x "$QUEUE_MOCK_DIR/bin/uv"; export PATH=$QUEUE_MOCK_DIR/bin:$PATH
fi
mkdir -p "$D"
LOG=$D/queue_x4.log
source "$(dirname "$0")/lane_lib.sh"
UTIL=$D/gpu_util_queue.log
NOTES=$D/queue_x4.notes
lane_start
: > "$NOTES"; rm -f "$D/queue_x4.finished" "$D/gpu_stage_active" "$ALERT_OUT"
echo $$ > "$D/queue_x4.pid"

( while true; do
    echo "$(date +%F_%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | tr -d ' ') active=$([[ -f $D/gpu_stage_active ]] && echo 1 || echo 0) loadavg=$(cut -d' ' -f1 /proc/loadavg) mem_avail_gb=$(awk '/MemAvailable/ {printf "%.1f", $2/1048576}' /proc/meminfo)" >> "$UTIL"
    sleep "$UTIL_INT"
  done ) &
LOGGER=$!
trap 'kill $LOGGER 2>/dev/null' EXIT

write_alert() {   # $1 = title
  {
    echo "# ALERT: $1 ($(date '+%F %T'))"
    echo
    echo "Read this first. Stage logs are \`$D/<stage>.log\`, reasons \`$D/<stage>.failed\`."
    echo
    echo "Stages that failed or were skipped and are still not done:"
    local line n
    while IFS= read -r line; do
      n=$(awk '{print $3}' <<< "$line")
      [[ -f $D/$n.done ]] || echo "- $line"
    done < "$D/lane_${LANE}.failures"
    [[ -s $NOTES ]] && { echo; echo "Notes:"; sed 's/^/- /' "$NOTES"; }
  } > "$ALERT_OUT"
  [[ -n ${QUEUE_MOCK_DIR:-} ]] || cp "$ALERT_OUT" "$D/ALERT_x4.md"
}

# GPU stage: gstage NAME LIMIT_GB "DEPS" -- command...  (exit 137 -> one retry with 28 GB)
gstage() {
  local n=$1 lim=$2; shift 2
  GPU_STAGE=1 LIM=$lim stage "$n" "$@"
  if [[ ! -f $D/$n.done ]] && grep -q '^exit 137' "$D/$n.failed" 2>/dev/null && [[ $lim -lt 28 ]]; then
    echo "$(date +%T) $n killed at $lim GB: one retry with 28 GB" | tee -a "$LOG"; echo "$n: exit 137 at $lim GB, retried once with 28 GB" >> "$NOTES"
    GPU_STAGE=1 LIM=28 stage "$n" "$@"
    [[ -f $D/$n.done ]] && echo "$n: retry at 28 GB succeeded" >> "$NOTES"
  fi
}
# value of a flag of futility.json ("true" / "false"; false when the file or the key is missing)
fut() { python3 -c "import json,sys; print(str(json.load(open('$D/futility.json')).get(sys.argv[1], False)).lower())" "$1" 2>/dev/null || echo false; }
skip_note() { echo "$(date +%T) skipped: $1" | tee -a "$LOG"; echo "skipped: $1" >> "$NOTES"; }

# ---- gates
git tag --list a1-x4-prereg | grep -q a1-x4-prereg || { lane_fail gate "tag a1-x4-prereg missing: queue not started"; write_alert "queue not started: tag a1-x4-prereg missing"; touch "$D/queue_x4.finished"; exit 2; }
[[ -f docs/prereg/a1_x4_amendment_1.md ]] || { lane_fail gate "amendment 1 missing"; write_alert "queue not started: amendment 1 missing"; touch "$D/queue_x4.finished"; exit 2; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | tee -a "$LOG"
echo "$(date +%T) prereg tag and amendment present; thread caps 6, nice 19" | tee -a "$LOG"

# ======================= s0: GPU bootstrap validation gate =======================
gstage x4_s0_gate 12 "" -- uv run csr adoption x4-gate
[[ -f $D/x4_s0_gate.done ]] || { write_alert "GPU bootstrap validation gate FAILED: no stage that reports a CI will run (GPU stages still save predictions)"; echo "$(date +%T) gate failed: ALERT_x4.md written" | tee -a "$LOG"; }

# ======================= s1 TabM, s2 XGBoost (P1 arms) =======================
gstage x4_s1_tabm_tune 20 "" -- uv run csr adoption x4-tune tabm
gstage x4_s1_tabm_run 20 "x4_s1_tabm_tune" -- uv run csr adoption x4-run tabm
gstage x4_s2_xgb_tune 16 "" -- uv run csr adoption x4-tune xgb
gstage x4_s2_xgb_run 16 "x4_s2_xgb_tune" -- uv run csr adoption x4-run xgb

# ======================= s3: futility check (own stage; reads the P1 scores, writes futility.json) =======================
GPU_STAGE= LIM=8 stage x4_s3_futility "" -- uv run csr adoption x4-futility
BR=unknown; [[ -f $D/futility.json ]] && BR=$(python3 -c "import json; print(json.load(open('$D/futility.json')).get('branch','unknown'))" 2>/dev/null)
echo "$(date +%T) futility branch: $BR" | tee -a "$LOG"; echo "futility branch: $BR" >> "$NOTES"

# ======================= s4 RealMLP =======================
if [[ $(fut run_realmlp) == true ]]; then
  gstage x4_s4_realmlp_tune 20 "x4_s3_futility" -- uv run csr adoption x4-tune realmlp
  gstage x4_s4_realmlp_run 20 "x4_s4_realmlp_tune" -- uv run csr adoption x4-run realmlp
else skip_note "RealMLP (futility branch $BR, or TabM > 10% below LightGBM on A1)"; fi

# ======================= s5 TabICLv2 (poll 0.1 s: host memory can jump by tens of GB in a second) =======================
if [[ $(fut run_tabicl) == true ]]; then
  GUARD_POLL=0.1 gstage x4_s5_tabicl_grid 20 "x4_s3_futility" -- uv run csr adoption x4-tabicl-grid
  GUARD_POLL=0.1 gstage x4_s5_tabicl_run 20 "x4_s5_tabicl_grid" -- uv run csr adoption x4-tabicl-run
else skip_note "TabICLv2 (futility branch $BR)"; fi

# ======================= s6 XGBoost variants (Q5) =======================
if [[ $(fut run_variants) == true ]]; then
  for v in cohort rankmap focal kmeans; do
    gstage x4_s6_var_$v 16 "x4_s3_futility x4_s2_xgb_tune" -- uv run csr adoption x4-variant $v
  done
else skip_note "XGBoost variants (futility branch $BR, or XGBoost > 10% below LightGBM on A1)"; fi

# ======================= s7 ensemble (arms that exist), s8 report =======================
gstage x4_s7_ensemble 8 "" -- uv run csr adoption x4-ensemble
gstage x4_s8_report 12 "x4_s0_gate x4_s7_ensemble" -- uv run csr adoption x4-report

# ======================= s9 remaining X1 (only in branch CONTINUE; GPU, chunked scoring, 10 GB; 137 -> one retry with 28 GB) =======================
if [[ $(fut run_x1_rest) == true ]]; then
  X=artifacts/m2b/trackm
  mkdir -p "$X/x1"
  gstage x4_s9_x1_tune_tabm 10 "" -- uv run csr adoption x1-tab-tune --tier S2 --outcomes A1,B1,B2 --budget-h 3 --no-concurrent
  gstage x4_s9_x1_run_tabm 10 "x4_s9_x1_tune_tabm" -- uv run csr adoption x1-tab-run --tier-train S2 --tier-eval S3 --outcomes A1,B1,B2 --seeds 17,23,42 --params $X/x1_params_tabm.json
  gstage x4_s9_x1_tune_sasrec 10 "" -- uv run csr adoption x1-tune --kind sasrec --tier S2 --outcomes A1,B1,B2 --variants all,target,shuffle --budget-h 4.5 --no-concurrent
  gstage x4_s9_x1_run_sasrec 10 "x4_s9_x1_tune_sasrec" -- uv run csr adoption x1-run --kind sasrec --tier-train S2 --tier-eval S3 --outcomes A1,B1,B2 --variants all,target,shuffle \
    --seeds 17,23,42 --params $X/x1_params_sasrec.json
  gstage x4_s9_x1_hybrid_sasrec 10 "x4_s9_x1_tune_sasrec" -- uv run csr adoption x1-hybrid --kind sasrec --tier-train S2 --tier-eval S3 --outcome A1 --seed 17 \
    --params $X/x1_params_sasrec.json --lgbm-params artifacts/m2b/tuned_params.json
  gstage x4_s9_x1_run_gru_l 10 "" -- uv run csr adoption x1-run --kind gru_l --tier-train S2 --tier-eval S3 --outcomes A1,B1,B2 --variants all --seeds 17
  GPU_STAGE= LIM=20 stage x4_s9_x1_report "" -- uv run csr adoption x1-report
else skip_note "remaining X1 (SASRec, hybrid, GRU-L, Q6 TabM; futility branch $BR)"; fi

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
nfail=0
while IFS= read -r l; do n=$(awk '{print $3}' <<< "$l"); [[ -f $D/$n.done ]] || nfail=$((nfail+1)); done < "$D/lane_${LANE}.failures"
if [[ $nfail -gt 0 ]]; then
  write_alert "queue finished: $nfail stage(s) failed or skipped"
  echo "$(date +%T) queue finished, $nfail stage(s) not done: see ALERT_x4.md" | tee -a "$LOG"
else
  echo "$(date +%T) queue finished, no failures (branch $BR)" | tee -a "$LOG"
fi
touch "$D/queue_x4.finished"
