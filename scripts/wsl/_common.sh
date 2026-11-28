#!/usr/bin/env bash
# Shared settings for the WSL2 <-> drive D scripts. Sourced, not executed.
# Override any path with an environment variable, e.g. CSR_DEST=/mnt/e/... ./backup_to_d.sh
set -Eeuo pipefail

PROJECT_NAME="${CSR_PROJECT_NAME:-cross-service-reco-signal-to-uplift}"
CSR_SRC="${CSR_SRC:-${HOME}/Workspace/${PROJECT_NAME}}"                   # fast ext4 workspace
CSR_DEST="${CSR_DEST:-/mnt/d/Workspace/Projects/${PROJECT_NAME}}"      # backup on drive D
CSR_ALLOW_PREFIX="${CSR_ALLOW_PREFIX:-${HOME}/Workspace}"                 # cleanup only deletes under this

MARKER_NAME=".last_verified_backup"

# NTFS (drvfs) does not keep Linux owners/permissions; a 2 s window absorbs timestamp rounding.
RSYNC_BASE=(-rlt --no-perms --no-owner --no-group --modify-window=2)

# Never mirrored as code: raw data, results (synced separately), virtualenv, caches.
CODE_EXCLUDES=(
  --exclude '/.git/'
  --exclude '/data/'
  --exclude '/artifacts/'
  --exclude "/${MARKER_NAME}"
  --exclude '.venv/'
  --exclude '__pycache__/'
  --exclude '.mypy_cache/'
  --exclude '.ruff_cache/'
  --exclude '.pytest_cache/'
  --exclude '.ipynb_checkpoints/'
  --exclude '*.pyc'
)

log() { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }
warn() { printf '[%s] WARN: %s\n' "$(date '+%H:%M:%S')" "$*" >&2; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

need() { command -v "$1" >/dev/null 2>&1 || die "missing command: $1 (sudo apt install -y $2)"; }

is_git_repo() { git -C "$1" rev-parse --verify HEAD >/dev/null 2>&1; }

# Count transfers rsync would still make from $1 to $2 (attribute-only lines are ignored).
# A failing rsync is an error, never "0 pending".
pending_changes() {
  local src="$1" dst="$2"; shift 2
  local out
  out="$(rsync "${RSYNC_BASE[@]}" --dry-run --itemize-changes "$@" "$src" "$dst")" \
    || die "rsync dry-run failed: $src -> $dst"
  printf '%s\n' "$out" | grep -v '^\.' | grep -c . || true
}
