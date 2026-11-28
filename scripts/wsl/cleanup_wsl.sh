#!/usr/bin/env bash
# Delete the WSL2 workspace after a milestone, but only if drive D holds a verified copy.
#
# Usage: cleanup_wsl.sh [--yes] [--purge-caches]
#   --yes            skip the typed confirmation
#   --purge-caches   also delete the uv and Hugging Face caches in $HOME/.cache
# Refuses when: no verified backup, files changed after it, HEAD missing from repo.bundle,
# or D no longer matches the workspace. Raw data under data/ is deleted (it is not backed up).
source "$(dirname "$(readlink -f "$0")")/_common.sh"

YES=0; PURGE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --yes) YES=1; shift ;;
    --purge-caches) PURGE=1; shift ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done

need rsync rsync
[[ -d "$CSR_SRC" ]] || die "nothing to clean: $CSR_SRC does not exist"
case "$(readlink -f "$CSR_SRC")" in
  "$(readlink -f "$CSR_ALLOW_PREFIX")"/*) ;;
  *) die "refusing: $CSR_SRC is not under $CSR_ALLOW_PREFIX" ;;
esac
[[ -d "$CSR_DEST" ]] || die "backup not found: $CSR_DEST"

MARKER="$CSR_SRC/$MARKER_NAME"
[[ -f "$MARKER" ]] || die "no verified backup yet: run backup_to_d.sh first"

# 1) Nothing that is backed up may have changed after the verified backup.
changed="$(find "$CSR_SRC" \
  \( -path "$CSR_SRC/data" -o -path "$CSR_SRC/.git" -o -name .venv -o -name __pycache__ \
     -o -name .mypy_cache -o -name .ruff_cache -o -name .pytest_cache -o -name .ipynb_checkpoints \) -prune \
  -o -type f -newer "$MARKER" ! -path "$MARKER" -print -quit)"
[[ -z "$changed" ]] || die "changed after the last verified backup (e.g. $changed); run backup_to_d.sh again"

# 2) HEAD must be inside the bundle on D.
if is_git_repo "$CSR_SRC"; then
  [[ -f "$CSR_DEST/repo.bundle" ]] || die "repo.bundle missing on D"
  head_sha="$(git -C "$CSR_SRC" rev-parse HEAD)"
  git bundle list-heads "$CSR_DEST/repo.bundle" | grep -q "^${head_sha} " \
    || die "HEAD ${head_sha:0:7} is not in repo.bundle; run backup_to_d.sh again"
  if [[ -n "$(git -C "$CSR_SRC" status --porcelain)" ]]; then
    warn "uncommitted changes exist; they are kept only in the repo/ mirror on D"
  fi
fi

# 3) D must still match the workspace right now.
pending=$(pending_changes "$CSR_SRC/" "$CSR_DEST/repo/" --delete "${CODE_EXCLUDES[@]}")
if [[ -d "$CSR_SRC/artifacts" ]]; then
  p2=$(pending_changes "$CSR_SRC/artifacts/" "$CSR_DEST/artifacts/")
  pending=$(( pending + p2 ))
fi
(( pending == 0 )) || die "$pending file(s) differ between WSL and D; run backup_to_d.sh again"

# 4) Confirm and delete.
size="$(du -sh "$CSR_SRC" 2>/dev/null | cut -f1)"
raw="$(du -sh "$CSR_SRC/data" 2>/dev/null | cut -f1 || echo 0)"
log "verified: D holds the code and artifacts of $CSR_SRC ($size, of which data/ $raw is NOT on D)"
if (( ! YES )); then
  read -r -p "Type '${PROJECT_NAME}' to delete ${CSR_SRC}: " answer
  [[ "$answer" == "$PROJECT_NAME" ]] || die "confirmation did not match; nothing deleted"
fi
cd /
rm -rf -- "$CSR_SRC"
log "deleted $CSR_SRC"

if (( PURGE )); then
  for c in "$HOME/.cache/uv" "${HF_HOME:-$HOME/.cache/huggingface}"; do
    [[ -d "$c" ]] && { rm -rf -- "$c"; log "deleted cache $c"; }
  done
fi

cat <<'EOF'

The WSL disk file (ext4.vhdx) on Windows does not shrink by itself. To give the space back:
  1. In WSL:                    sudo fstrim -av
  2. In PowerShell:             wsl --shutdown
  3. If you ever made it sparse: wsl --manage <DistroName> --set-sparse false
  4. In an admin PowerShell, run diskpart, then:
       select vdisk file="<path to>\ext4.vhdx"
       attach vdisk readonly
       compact vdisk
       detach vdisk
       exit
  Find the folder that holds ext4.vhdx (BasePath) with:
    Get-ChildItem HKCU:\Software\Microsoft\Windows\CurrentVersion\Lxss |
      ForEach-Object { Get-ItemProperty $_.PSPath } | Select-Object DistributionName, BasePath
EOF
