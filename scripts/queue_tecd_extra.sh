#!/usr/bin/env bash
# Download -> filter -> delete queue for T-ECD Full pre-window history (retail, marketplace, reviews < 1082; offers 1022..1081) and payments receipts (1082..1308), Small users only.
# Code: src/csr/modules/adoption/tecd_extra.py. Outputs: data/interim/history_small/<domain>/, data/interim/receipts_small/ (each with manifest.jsonl). Log and notes: ~/.cache/csr/tecd_extra/ (outside every mirrored tree).
#   nohup setsid bash scripts/queue_tecd_extra.sh > /dev/null 2>&1 < /dev/null &
# Idempotent and resumable: rerun the same command (e.g. after a reboot); finished days are skipped, failed days are retried (one extra pass per source at the end).
# One raw file on disk at a time, anonymous access, pinned revision, RSS cap 8 GB (no swap), >= 100 GB free disk checked before every file (exit 3 = stopped cleanly).
cd "$(dirname "$0")/.." || exit 1
export POLARS_MAX_THREADS=4 OMP_NUM_THREADS=4 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
S=${TECD_EXTRA_STATE:-$HOME/.cache/csr/tecd_extra}
mkdir -p "$S"
LOG=$S/queue.log; NOTES=$S/queue.notes
echo $$ > "$S/queue.pid"; rm -f "$S/queue.finished"
echo "----- queue start $(date '+%F %T') (commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)) -----" >> "$NOTES"
run() {   # run SOURCE -> exit code of the python process
  nice -n 19 ionice -c3 .venv/bin/python scripts/run_guarded.py --limit-gb 8 -- .venv/bin/python -m csr.modules.adoption.tecd_extra --source "$1" >> "$LOG" 2>&1
}
rc_all=0
for src in history receipts; do
  for pass in 1 2; do
    echo "$(date +%T) $src pass $pass start" | tee -a "$LOG" >> "$NOTES"
    run "$src"; rc=$?
    echo "$(date +%T) $src pass $pass exit $rc" | tee -a "$LOG" >> "$NOTES"
    [[ $rc -eq 0 ]] && break
    [[ $rc -eq 3 ]] && { echo "$(date +%T) STOPPED: free disk below 100 GB, rerun after freeing space" >> "$NOTES"; touch "$S/queue.finished"; exit 3; }
    rc_all=$rc
  done
  [[ $rc -eq 0 ]] && rc_all=0 || rc_all=$rc
  [[ $rc -ne 0 ]] && echo "$(date +%T) $src still has failed days after pass 2 (see FAILED DAYS in $LOG); rerun later" >> "$NOTES"
done
echo "$(date +%T) queue finished" | tee -a "$LOG" >> "$NOTES"
touch "$S/queue.finished"
