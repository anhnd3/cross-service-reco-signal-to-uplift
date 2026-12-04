#!/usr/bin/env bash
# Shared by the lane scripts (sourced, never executed). Plan 31.3 / 32: per-stage markers, a lane-wide failure list, ALERT_<lane>.md, and the GPU re-queue of exit 137.
# Needs (set by the caller): LANE (cpu|gpu), LIM (summed-RSS limit in GB for run_guarded), cwd = repository root. Optional: D (marker dir, default artifacts/m2b), LOG.
#   stage NAME "DEP1 DEP2" -- command...   writes $D/NAME.{done,failed,time,log}; a failed stage skips only its dependents
#   Optional per call: GPU_STAGE=1 (maintain the gpu_stage_active flag outside the gpu lane), NO_RETRY=1 (no automatic second attempt), GUARD_POLL=<s> (run_guarded poll interval, default 0.5).
#   lane_start / lane_finish               failure list, ALERT file, finish marker
: "${LANE:=adhoc}"
: "${LIM:=26}"
: "${D:=artifacts/m2b}"
: "${LOG:=$D/queue_${LANE}.log}"
REQ_LIST="$D/gpu_requeue.list"

lane_fail() { printf '%s %s :: %s\n' "$(date '+%F %T')" "$1" "$2" >> "$D/lane_${LANE}.failures"; }

_requeue() { printf '%q ' "$@" >> "$REQ_LIST"; echo >> "$REQ_LIST"; }   # name deps -- cmd...

stage() {
  local name=$1 deps=$2; shift 3
  [[ -f $D/$name.done ]] && return 0
  local d
  for d in $deps; do
    if [[ -f $D/$d.requeue ]]; then   # the dependency waits for the 28 GB re-run after the CPU lane: this stage waits with it
      echo "$(date +%T) requeue $name (dependency $d is re-queued)" | tee -a "$LOG"
      touch "$D/$name.requeue"; _requeue "$name" "$deps" -- "$@"; return 0
    fi
    if [[ -f $D/$d.failed || ! -f $D/$d.done ]]; then
      echo "skip $name: dependency $d not done" | tee -a "$LOG"; echo "dependency $d" > "$D/$name.failed"
      lane_fail "$name" "skipped, dependency $d not done"; return 0
    fi
  done
  rm -f "$D/$name.failed" "$D/$name.requeue"
  local rc attempt
  for attempt in 1 2; do
    echo "$(date +%T) start $name (attempt $attempt, limit ${LIM} GB)" | tee -a "$LOG"
    [[ $LANE == gpu || -n ${GPU_STAGE:-} ]] && touch "$D/gpu_stage_active"
    /usr/bin/time -v -o "$D/$name.time" python3 scripts/run_guarded.py --limit-gb "$LIM" --poll "${GUARD_POLL:-0.5}" -- "$@" > "$D/$name.log" 2>&1
    rc=$?
    [[ $LANE == gpu || -n ${GPU_STAGE:-} ]] && rm -f "$D/gpu_stage_active"
    if [[ $rc -eq 0 ]]; then touch "$D/$name.done"; echo "$(date +%T) done $name" | tee -a "$LOG"; return 0; fi
    echo "$(date +%T) $name exit $rc" | tee -a "$LOG"
    if [[ $rc -eq 137 && $LANE == gpu && -z ${REQUEUE_PASS:-} ]]; then
      # killed by the memory guard: re-run after the CPU lane has finished, with 28 GB (plan 31.3.1)
      echo "$(date +%T) $name re-queued for the 28 GB pass after the CPU lane" | tee -a "$LOG"
      touch "$D/$name.requeue"; _requeue "$name" "$deps" -- "$@"
      lane_fail "$name" "exit 137 at ${LIM} GB, re-queued for the 28 GB pass"; return 0
    fi
    [[ $rc -eq 137 || -n ${NO_RETRY:-} ]] && break   # NO_RETRY=1 (test-split stages in the serial queue): a failed run is never run a second time automatically
  done
  echo "exit $rc, see $D/$name.log: $(grep -E '^[A-Za-z]*(Error|Exception)|Error:' "$D/$name.log" | tail -1)" > "$D/$name.failed"
  lane_fail "$name" "exit $rc: $(cat "$D/$name.failed")"
}

lane_start() {
  mkdir -p "$D"
  : > "$D/lane_${LANE}.failures"; rm -f "$D/lane_${LANE}.finished" "ALERT_${LANE}.md" "$D/ALERT_${LANE}.md"
  [[ $LANE == gpu ]] && rm -f "$REQ_LIST"
  echo "$(date +%T) lane $LANE start (limit ${LIM} GB, pid $$)" | tee -a "$LOG"
}

# GPU lane only: stages killed at the 10 GB limit run again, one at a time, after the CPU lane has finished (waits up to 24 h), with 28 GB.
lane_requeue_pass() {
  [[ -s $REQ_LIST ]] || return 0
  echo "$(date +%T) $(wc -l < "$REQ_LIST") stage(s) re-queued; waiting for the CPU lane" | tee -a "$LOG"
  local i
  for i in $(seq 1 1440); do [[ -f $D/lane_cpu.finished ]] && break; sleep 60; done
  [[ -f $D/lane_cpu.finished ]] || { lane_fail "requeue" "CPU lane did not finish within 24 h: re-queued stages not run"; return 0; }
  LIM=28; REQUEUE_PASS=1
  local line
  while read -r line; do
    local n; n=$(eval "set -- $line; echo \$1"); rm -f "$D/$n.requeue"
    eval "stage $line"
  done < "$REQ_LIST"
}

lane_finish() {
  if [[ -s $D/lane_${LANE}.failures ]]; then
    {
      echo "# ALERT: lane ${LANE} finished with failures ($(date '+%F %T'))"
      echo
      echo "Read this first. Each line is one failed (or skipped, or re-queued) stage with its time; the stage log is \`$D/<stage>.log\`, the reason \`$D/<stage>.failed\`."
      echo
      echo '```'; cat "$D/lane_${LANE}.failures"; echo '```'
      echo
      echo "Stages still carrying a .failed marker:"
      for f in "$D"/*.failed; do
        [[ -f $f ]] || continue
        n=$(basename "$f" .failed)
        grep -q "^[0-9-]* [0-9:]* $n ::" "$D/lane_${LANE}.failures" || continue
        echo "- $n: $(cat "$f")"
      done
    } > "ALERT_${LANE}.md"
    cp "ALERT_${LANE}.md" "$D/ALERT_${LANE}.md"
    echo "$(date +%T) lane $LANE finished WITH FAILURES: see ALERT_${LANE}.md" | tee -a "$LOG"
  else
    echo "$(date +%T) lane $LANE finished, no failures" | tee -a "$LOG"
  fi
  touch "$D/lane_${LANE}.finished"
}
