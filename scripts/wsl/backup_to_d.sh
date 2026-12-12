#!/usr/bin/env bash
# Back up code + results from the WSL2 workspace to drive D, then verify the copy.
#
# Usage: backup_to_d.sh [--milestone NAME] [--with-processed] [--with-tokens] [--no-keep] [--checksum]
#   --milestone NAME   also write an immutable snapshot to milestones/NAME-<timestamp>/
#   --with-processed   also copy ALL of data/processed/ (36 GB; superset of the keep list)
#   --with-tokens      also copy the X1 token arrays (data/processed/a1/S*/seq, seqmm; about 28 GB) into data-keep/
#   --no-keep          skip the keep list (below); default is to copy it
#   --checksum         verify by file content instead of size + mtime (slower)
#
# Keep list (docs/handoff/reuse_inventory.md, "Retention rules"): data that is costly or impossible to regenerate and that
# Articles 2 to 4 reuse. Copied append-only into data-keep/<same relative path under data/> and verified like artifacts/:
#   interim/payments_small (X5, about 12 GB; the raw download is about 351 GB and 4-7 h), processed/a1/{index,S1..S3/{features,samples}},
#   processed/sber, interim/m1a/{integrity,origin_stats}.parquet, the small raw T-ECD tables (users, brands, three items.pq) and the Full users.pq.
# artifacts/ (all of it, including x1/, x5/ and artifacts/m2b/trackm/x1*) is already copied by step 3.
#
# Layout on D:
#   repo.bundle        full git history (git bundle --all)
#   repo/              mirror of the working tree, incl. uncommitted edits (exact mirror)
#   artifacts/         results, models, reports (append-only, never deleted here)
#   data-processed/    optional, see --with-processed
#   data-keep/         keep list (payments_small, feature tables, indexes, small raw tables; tokens with --with-tokens)
#   milestones/        NAME-<timestamp>/{repo.bundle, snapshot.tar.zst, SHA256SUMS, MANIFEST.json}
#   BACKUP_LOG.md      one line per backup
source "$(dirname "$(readlink -f "$0")")/_common.sh"

MILESTONE=""; WITH_PROCESSED=0; CHECKSUM=0; WITH_TOKENS=0; KEEP=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --milestone) MILESTONE="${2:?--milestone needs a name}"; shift 2 ;;
    --with-processed) WITH_PROCESSED=1; shift ;;
    --with-tokens) WITH_TOKENS=1; shift ;;
    --no-keep) KEEP=0; shift ;;
    --checksum) CHECKSUM=1; shift ;;
    -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done

need rsync rsync
[[ -d "$CSR_SRC" ]] || die "workspace not found: $CSR_SRC"
# Guard for the exact code mirror (it uses --delete): never mirror an empty or wrong folder.
[[ -f "$CSR_SRC/pyproject.toml" || -d "$CSR_SRC/.git" ]] \
  || die "$CSR_SRC has no pyproject.toml or .git; refusing to mirror it"
mkdir -p "$CSR_DEST/repo" "$CSR_DEST/artifacts" "$CSR_DEST/milestones" \
  || die "cannot create $CSR_DEST (is drive D mounted at /mnt/d?)"

cd "$CSR_SRC"
STAMP="$(date '+%Y%m%d-%H%M%S')"
GIT_SHA="nogit"; DIRTY=""

# 1) Full git history as one file.
if is_git_repo "$CSR_SRC"; then
  GIT_SHA="$(git rev-parse --short HEAD)"
  if [[ -n "$(git status --porcelain)" ]]; then
    DIRTY="-dirty"
    warn "uncommitted changes: they go to repo/ but not into repo.bundle"
  fi
  log "git bundle -> $CSR_DEST/repo.bundle"
  git bundle create "$CSR_DEST/repo.bundle.tmp" --all >/dev/null 2>&1
  git bundle verify "$CSR_DEST/repo.bundle.tmp" >/dev/null 2>&1 || die "git bundle verify failed"
  mv -f "$CSR_DEST/repo.bundle.tmp" "$CSR_DEST/repo.bundle"
else
  warn "no git commits yet: only the working-tree mirror is backed up"
fi

# 2) Working tree mirror (exact: files deleted in WSL are deleted here too).
log "code mirror -> $CSR_DEST/repo/"
rsync "${RSYNC_BASE[@]}" --delete "${CODE_EXCLUDES[@]}" "$CSR_SRC/" "$CSR_DEST/repo/"

# 3) Results: append-only (a run deleted in WSL stays on D).
if [[ -d "$CSR_SRC/artifacts" ]]; then
  log "artifacts -> $CSR_DEST/artifacts/"
  rsync "${RSYNC_BASE[@]}" "$CSR_SRC/artifacts/" "$CSR_DEST/artifacts/"
fi

# 3b) Plan files live outside the repo (~/.claude/plans); keep a copy so a lost session does not lose the plan.
if [[ -d "$HOME/.claude/plans" ]]; then
  log "plans -> $CSR_DEST/plans/"
  mkdir -p "$CSR_DEST/plans"
  rsync "${RSYNC_BASE[@]}" "$HOME/.claude/plans/" "$CSR_DEST/plans/"
fi

# 4) Optional processed data.
if (( WITH_PROCESSED )) && [[ -d "$CSR_SRC/data/processed" ]]; then
  log "data/processed -> $CSR_DEST/data-processed/"
  mkdir -p "$CSR_DEST/data-processed"
  rsync "${RSYNC_BASE[@]}" "$CSR_SRC/data/processed/" "$CSR_DEST/data-processed/"
fi

# 4b) Keep list: costly or non-regenerable data (append-only, never deleted here; partial *.tmp files are skipped).
DATA_SRC="$CSR_SRC/data"
KEEP_DEST="$CSR_DEST/data-keep"
KEEP_PATHS=(
  interim/payments_small interim/history_small interim/receipts_small
  interim/m1a/integrity.parquet interim/m1a/origin_stats.parquet
  processed/a1/index
  processed/a1/S1/features processed/a1/S2/features processed/a1/S3/features
  processed/a1/S1/samples processed/a1/S2/samples processed/a1/S3/samples
  processed/sber
  raw/tecd/dataset/small/users.pq raw/tecd/dataset/small/brands.pq
  raw/tecd/dataset/small/retail/items.pq raw/tecd/dataset/small/marketplace/items.pq raw/tecd/dataset/small/offers/items.pq
  raw/tecd_full/dataset/full/users.pq
)
if (( WITH_TOKENS )); then
  KEEP_PATHS+=(processed/a1/S1/seq processed/a1/S2/seq processed/a1/S3/seq processed/a1/S1/seqmm processed/a1/S2/seqmm processed/a1/S3/seqmm)
fi
KEEP_EXCL=(--exclude '*.tmp')

# files and bytes of a path (dir or file), for the log
tree_stats() { find "$1" -type f -printf '%s\n' 2>/dev/null | awk '{n++; b+=$1} END{printf "%d files %.2f GB", n, b/1e9}'; }

if (( KEEP )) && [[ -d "$DATA_SRC" ]]; then
  free_gb=$(df -BG --output=avail "$CSR_DEST" | tail -1 | tr -dc '0-9')
  (( free_gb >= 100 )) || die "drive D has only ${free_gb} GB free (need at least 100 GB for the keep list)"
  for p in "${KEEP_PATHS[@]}"; do
    src="$DATA_SRC/$p"
    [[ -e "$src" ]] || { warn "keep list: $p does not exist, skipped"; continue; }
    log "keep: data/$p ($(tree_stats "$src")) -> $KEEP_DEST/$p"
    if [[ -d "$src" ]]; then
      mkdir -p "$KEEP_DEST/$p"
      rsync "${RSYNC_BASE[@]}" "${KEEP_EXCL[@]}" "$src/" "$KEEP_DEST/$p/"
    else
      mkdir -p "$(dirname "$KEEP_DEST/$p")"
      rsync "${RSYNC_BASE[@]}" "${KEEP_EXCL[@]}" "$src" "$KEEP_DEST/$p"
    fi
  done
fi

# 5) Verify: nothing left to transfer. A backup log (backup_*.log*) that is still being written is not a result: ignore it here.
VERIFY_EXTRA=(--exclude 'backup_*.log*'); (( CHECKSUM )) && VERIFY_EXTRA+=(--checksum)
pending=$(pending_changes "$CSR_SRC/" "$CSR_DEST/repo/" --delete "${CODE_EXCLUDES[@]}" "${VERIFY_EXTRA[@]}")
if [[ -d "$CSR_SRC/artifacts" ]]; then
  p2=$(pending_changes "$CSR_SRC/artifacts/" "$CSR_DEST/artifacts/" "${VERIFY_EXTRA[@]}")
  pending=$(( pending + p2 ))
fi
if (( WITH_PROCESSED )) && [[ -d "$CSR_SRC/data/processed" ]]; then
  p3=$(pending_changes "$CSR_SRC/data/processed/" "$CSR_DEST/data-processed/" "${VERIFY_EXTRA[@]}")
  pending=$(( pending + p3 ))
fi
if (( KEEP )) && [[ -d "$DATA_SRC" ]]; then
  for p in "${KEEP_PATHS[@]}"; do
    [[ -e "$DATA_SRC/$p" ]] || continue
    if [[ -d "$DATA_SRC/$p" ]]; then
      p4=$(pending_changes "$DATA_SRC/$p/" "$KEEP_DEST/$p/" "${KEEP_EXCL[@]}" "${VERIFY_EXTRA[@]}")
    else
      p4=$(pending_changes "$DATA_SRC/$p" "$KEEP_DEST/$p" "${KEEP_EXCL[@]}" "${VERIFY_EXTRA[@]}")
    fi
    (( p4 == 0 )) || warn "keep list: $p has $p4 file(s) not yet on D"
    pending=$(( pending + p4 ))
    log "verified data/$p: source $(tree_stats "$DATA_SRC/$p") | D $(tree_stats "$KEEP_DEST/$p")"
  done
fi
(( pending == 0 )) || die "verification found $pending file(s) not yet on D; run the backup again"

# 6) Optional immutable milestone snapshot.
if [[ -n "$MILESTONE" ]]; then
  need zstd zstd
  MDIR="$CSR_DEST/milestones/${MILESTONE}-${STAMP}"
  log "milestone snapshot -> $MDIR"
  mkdir -p "$MDIR"
  [[ -f "$CSR_DEST/repo.bundle" ]] && cp -f "$CSR_DEST/repo.bundle" "$MDIR/repo.bundle"
  tar -C "$CSR_SRC" \
      --exclude='./data' --exclude='./.venv' --exclude='*/__pycache__' \
      --exclude='./.mypy_cache' --exclude='./.ruff_cache' --exclude='./.pytest_cache' \
      --exclude="./${MARKER_NAME}" \
      -cf - . | zstd -q -T0 -10 -o "$MDIR/snapshot.tar.zst"
  ( cd "$MDIR" && sha256sum -- * > SHA256SUMS )
  printf '{\n  "milestone": "%s",\n  "created": "%s",\n  "git_sha": "%s%s",\n  "source": "%s"\n}\n' \
    "$MILESTONE" "$STAMP" "$GIT_SHA" "$DIRTY" "$CSR_SRC" > "$MDIR/MANIFEST.json"
  ( cd "$MDIR" && sha256sum -c --quiet SHA256SUMS ) || die "milestone checksum mismatch"
fi

# 7) Marker used by cleanup_wsl.sh, and the log on D.
printf '%s %s%s\n' "$STAMP" "$GIT_SHA" "$DIRTY" > "$CSR_SRC/$MARKER_NAME"
if [[ ! -f "$CSR_DEST/BACKUP_LOG.md" ]]; then
  printf '| time | git | milestone | processed |\n| --- | --- | --- | --- |\n' > "$CSR_DEST/BACKUP_LOG.md"
fi
printf '| %s | %s%s | %s | %s |\n' "$STAMP" "$GIT_SHA" "$DIRTY" "${MILESTONE:--}" \
  "$([[ $WITH_PROCESSED == 1 ]] && echo yes || echo no)$([[ $KEEP == 1 ]] && echo '; keep')$([[ $WITH_TOKENS == 1 ]] && echo '; tokens')" >> "$CSR_DEST/BACKUP_LOG.md"

log "backup verified (${GIT_SHA}${DIRTY}) -> $CSR_DEST"
