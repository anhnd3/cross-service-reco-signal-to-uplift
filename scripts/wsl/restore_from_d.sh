#!/usr/bin/env bash
# Restore the WSL2 workspace from drive D (after a cleanup, or on a new machine).
#
# Usage: restore_from_d.sh [--runs GLOB] [--no-artifacts] [--with-processed] [--remote URL] [--no-sync]
#   --runs GLOB        restore only matching runs, e.g. '2026120*_a1-*' (default: all runs)
#   --no-artifacts     restore code only
#   --with-processed   also restore data-processed/ into data/processed/
#   --remote URL       set git 'origin' (e.g. your GitHub repo) after cloning from the bundle
#   --no-sync          skip 'uv sync'
# Raw datasets are never on D: re-download them with the project's download commands.
source "$(dirname "$(readlink -f "$0")")/_common.sh"

RUNS=""; NO_ART=0; WITH_PROCESSED=0; REMOTE=""; NO_SYNC=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --runs) RUNS="${2:?--runs needs a glob}"; shift 2 ;;
    --no-artifacts) NO_ART=1; shift ;;
    --with-processed) WITH_PROCESSED=1; shift ;;
    --remote) REMOTE="${2:?--remote needs a URL}"; shift 2 ;;
    --no-sync) NO_SYNC=1; shift ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done

need rsync rsync
[[ -d "$CSR_DEST" ]] || die "backup not found: $CSR_DEST"
if [[ -d "$CSR_SRC" && -n "$(ls -A "$CSR_SRC" 2>/dev/null)" ]]; then
  die "$CSR_SRC is not empty; move it away or run cleanup_wsl.sh first"
fi

PARENT="$(dirname "$CSR_SRC")"
if [[ ! -d "$PARENT" ]]; then
  mkdir -p "$PARENT" 2>/dev/null || { sudo mkdir -p "$PARENT" && sudo chown "$(id -u):$(id -g)" "$PARENT"; }
fi

# 1) Code: history from the bundle, then the exact working tree (uncommitted edits) on top.
if [[ -f "$CSR_DEST/repo.bundle" ]]; then
  log "clone from repo.bundle"
  rmdir "$CSR_SRC" 2>/dev/null || true
  git clone -q "$CSR_DEST/repo.bundle" "$CSR_SRC"
  git -C "$CSR_SRC" remote remove origin
  [[ -n "$REMOTE" ]] && git -C "$CSR_SRC" remote add origin "$REMOTE"
  if [[ -d "$CSR_DEST/repo" ]]; then
    log "overlay working tree from repo/"
    rsync "${RSYNC_BASE[@]}" --delete "${CODE_EXCLUDES[@]}" "$CSR_DEST/repo/" "$CSR_SRC/"
  fi
elif [[ -d "$CSR_DEST/repo" ]]; then
  warn "no repo.bundle: restoring the working tree without git history"
  mkdir -p "$CSR_SRC"
  rsync "${RSYNC_BASE[@]}" "${CODE_EXCLUDES[@]}" "$CSR_DEST/repo/" "$CSR_SRC/"
else
  die "nothing to restore in $CSR_DEST"
fi

# 2) Results.
if (( ! NO_ART )) && [[ -d "$CSR_DEST/artifacts" ]]; then
  mkdir -p "$CSR_SRC/artifacts"
  if [[ -z "$RUNS" ]]; then
    log "artifacts (all) <- D"
    rsync "${RSYNC_BASE[@]}" "$CSR_DEST/artifacts/" "$CSR_SRC/artifacts/"
  else
    log "artifacts (runs matching '$RUNS') <- D"
    rsync "${RSYNC_BASE[@]}" --exclude '/runs/' "$CSR_DEST/artifacts/" "$CSR_SRC/artifacts/"
    mkdir -p "$CSR_SRC/artifacts/runs"
    shopt -s nullglob
    matched=0
    for d in "$CSR_DEST/artifacts/runs/"$RUNS; do
      rsync "${RSYNC_BASE[@]}" "$d" "$CSR_SRC/artifacts/runs/"
      matched=$(( matched + 1 ))
    done
    shopt -u nullglob
    (( matched > 0 )) || warn "no run matched '$RUNS'"
  fi
fi

# 3) Optional processed data.
if (( WITH_PROCESSED )) && [[ -d "$CSR_DEST/data-processed" ]]; then
  log "data/processed <- D"
  mkdir -p "$CSR_SRC/data/processed"
  rsync "${RSYNC_BASE[@]}" "$CSR_DEST/data-processed/" "$CSR_SRC/data/processed/"
fi
mkdir -p "$CSR_SRC/data/raw" "$CSR_SRC/data/interim" "$CSR_SRC/data/processed"

# 4) Environment.
if (( ! NO_SYNC )) && [[ -f "$CSR_SRC/pyproject.toml" ]]; then
  if command -v uv >/dev/null 2>&1; then
    log "uv sync"
    ( cd "$CSR_SRC" && uv sync )
  else
    warn "uv not installed; run scripts/wsl/bootstrap.sh --install-uv, then uv sync"
  fi
fi

log "restored -> $CSR_SRC (raw data is not restored; re-download it)"
