#!/usr/bin/env bash
# Wait for the X5 queue to finish, then run the backup once (with the keep list and the X1 token arrays) and verify the new includes.
#
# Launch (detached, lowest priority; log in ~/.cache/csr/backup_after_x5.log, OUTSIDE every mirrored tree: a growing log inside
# artifacts/ or the code mirror makes the final verification report "1 file(s) not yet on D"):
#   mkdir -p ~/.cache/csr && setsid nohup ionice -c3 nice -n 19 bash scripts/wsl/backup_after_x5.sh > ~/.cache/csr/backup_after_x5.log 2>&1 < /dev/null &
#
# Polls artifacts/x5/queue_x5.finished every 10 minutes (read-only: it never touches the queue files) and gives up after 48 hours with a
# note in the log and exit code 3 (no backup is made). When the marker exists it waits 60 s, then runs
#   CSR_SRC=<this worktree> CSR_DEST=<D>/exec-a1 scripts/wsl/backup_to_d.sh --with-tokens
# and compares file counts and bytes of the new includes (payments_small, feature tables, indexes, tokens: D must equal the source;
# artifacts/x1, artifacts/x5, artifacts/m2b/trackm: D must hold at least the source). Exit 0 only if everything matched.
# The whole body is a function called at the end, so editing this file while the waiter runs cannot change what it does.
# Overrides: WAIT_MARKER, POLL_S, MAX_WAIT_S, CSR_SRC, CSR_DEST.

main() {
  local ROOT; ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.." && pwd)"
  local MARKER="${WAIT_MARKER:-$ROOT/artifacts/x5/queue_x5.finished}"
  local POLL="${POLL_S:-600}" MAXW="${MAX_WAIT_S:-172800}"
  export CSR_SRC="${CSR_SRC:-$ROOT}"
  export CSR_DEST="${CSR_DEST:-/mnt/d/Workspace/Projects/cross-service-reco-signal-to-uplift/exec-a1}"
  local ts; ts() { date '+%F %T'; }
  echo "$(ts) backup_after_x5: pid $$, waiting for $MARKER (poll ${POLL}s, give up after ${MAXW}s); source $CSR_SRC, destination $CSR_DEST"

  local waited=0
  while [[ ! -f "$MARKER" ]]; do
    if (( waited >= MAXW )); then
      echo "$(ts) GAVE UP: $MARKER did not appear within $((MAXW / 3600)) h. No backup was made by this waiter; run scripts/wsl/backup_to_d.sh --with-tokens by hand when X5 is over."
      return 3
    fi
    sleep "$POLL"; waited=$(( waited + POLL ))
  done
  echo "$(ts) marker found after ${waited}s; settling 60 s, then backup"
  sleep 60

  cd "$CSR_SRC" || return 1
  local pay; pay=$(find data/interim/payments_small -maxdepth 1 -name '*.parquet' | wc -l)
  local man=0; [[ -f data/interim/payments_small/manifest.jsonl ]] && man=$(wc -l < data/interim/payments_small/manifest.jsonl)
  echo "$(ts) payments_small before backup: $pay parquet files, $man manifest lines (a complete range is 203 files, days 1089 to 1291)"
  (( pay == 203 )) || echo "$(ts) NOTE: payments_small is NOT complete; it is copied as it is"

  echo "$(ts) running backup_to_d.sh --with-tokens"
  local rc=0
  bash scripts/wsl/backup_to_d.sh --with-tokens || rc=$?
  if (( rc != 0 )); then
    echo "$(ts) BACKUP FAILED (exit $rc): see the lines above; run it again by hand"
    return 1
  fi

  echo "$(ts) verifying the new includes (files and GB, source vs D)"
  local bad=0 p s d sn sb dn db
  stats() { find "$1" -type f ! -name '*.tmp' ! -name 'backup_*.log*' -printf '%s\n' 2>/dev/null | awk '{n++; b+=$1} END{printf "%d %d", n, b}'; }
  # exact copies (no deletion on D, nothing else writes there): counts and bytes must be equal
  for p in interim/payments_small processed/a1/index processed/a1/S1/features processed/a1/S2/features processed/a1/S3/features \
           processed/a1/S1/samples processed/a1/S2/samples processed/a1/S3/samples processed/sber \
           processed/a1/S1/seq processed/a1/S2/seq processed/a1/S3/seq processed/a1/S1/seqmm processed/a1/S2/seqmm processed/a1/S3/seqmm; do
    s="data/$p"; d="$CSR_DEST/data-keep/$p"
    read -r sn sb <<< "$(stats "$s")"; read -r dn db <<< "$(stats "$d")"
    if [[ "$sn" == "$dn" && "$sb" == "$db" ]]; then
      echo "$(ts) OK    data/$p: $sn files, $(awk -v b="$sb" 'BEGIN{printf "%.2f", b/1e9}') GB"
    else
      echo "$(ts) FAIL  data/$p: source $sn files $sb B, D $dn files $db B"; bad=$(( bad + 1 ))
    fi
  done
  # append-only artifact trees: D must hold at least the source
  for p in artifacts/x1 artifacts/x5 artifacts/m2b/trackm artifacts/m2b/trackm_test artifacts/x4 artifacts/runs; do
    s="$p"; d="$CSR_DEST/$p"
    read -r sn sb <<< "$(stats "$s")"; read -r dn db <<< "$(stats "$d")"
    if [[ -n "$dn" ]] && (( dn >= sn && db >= sb )); then
      echo "$(ts) OK    $p: source $sn files $(awk -v b="$sb" 'BEGIN{printf "%.2f", b/1e9}') GB, D $dn files $(awk -v b="$db" 'BEGIN{printf "%.2f", b/1e9}') GB"
    else
      echo "$(ts) FAIL  $p: source $sn files $sb B, D ${dn:-0} files ${db:-0} B"; bad=$(( bad + 1 ))
    fi
  done
  # the saved X5 boosters, if any
  if [[ -d artifacts/x5/models ]]; then
    local nb; nb=$(find artifacts/x5/models -name '*.ubj' | wc -l)
    local nd; nd=$(find "$CSR_DEST/artifacts/x5/models" -name '*.ubj' 2>/dev/null | wc -l)
    [[ "$nb" == "$nd" ]] && echo "$(ts) OK    X5 boosters: $nb .ubj files on both sides" || { echo "$(ts) FAIL  X5 boosters: source $nb, D $nd"; bad=$(( bad + 1 )); }
  else
    echo "$(ts) NOTE  artifacts/x5/models does not exist (X5 saved no boosters)"
  fi
  tail -n 3 "$CSR_DEST/BACKUP_LOG.md"
  if (( bad == 0 )); then echo "$(ts) DONE: backup verified, all new includes match"; return 0; fi
  echo "$(ts) DONE WITH $bad MISMATCH(ES): see FAIL lines"; return 2
}

main "$@"
exit $?
