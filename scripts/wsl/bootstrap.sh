#!/usr/bin/env bash
# One-time (idempotent) setup of the WSL2 workspace: folders, repo skeleton, git, optional uv.
#
# Usage: bootstrap.sh [--install-uv]
# Existing files are never overwritten; run it again safely at any time.
source "$(dirname "$(readlink -f "$0")")/_common.sh"
HERE="$(dirname "$(readlink -f "$0")")"

INSTALL_UV=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --install-uv) INSTALL_UV=1; shift ;;
    -h|--help) sed -n '2,5p' "$0"; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done

PARENT="$(dirname "$CSR_SRC")"
if [[ ! -d "$PARENT" || ! -w "$PARENT" ]]; then
  log "creating $PARENT (sudo)"
  sudo mkdir -p "$PARENT"
  sudo chown "$(id -u):$(id -g)" "$PARENT"
fi

log "skeleton -> $CSR_SRC"
mkdir -p "$CSR_SRC"
cd "$CSR_SRC"
mkdir -p \
  src/csr/core/io src/csr/core/time src/csr/core/features src/csr/core/models src/csr/core/eval \
  src/csr/modules/adoption src/csr/modules/decision src/csr/modules/uplift src/csr/modules/coordination \
  configs/datasets/manifests configs/experiments/a1 configs/experiments/a2 \
  configs/experiments/a3 configs/experiments/a4 \
  scripts/wsl scripts/download third_party/tecd \
  tests/unit tests/leakage tests/regression tests/smoke tests/fixtures \
  notebooks \
  docs/plan docs/prereg docs/dataset_cards docs/decisions \
  docs/articles/01-signal docs/articles/02-decide docs/articles/03-cause docs/articles/04-allocate \
  data/raw data/interim data/processed \
  artifacts/runs artifacts/models artifacts/reports

for d in src/csr src/csr/core src/csr/core/io src/csr/core/time src/csr/core/features \
         src/csr/core/models src/csr/core/eval src/csr/modules src/csr/modules/adoption \
         src/csr/modules/decision src/csr/modules/uplift src/csr/modules/coordination; do
  [[ -f "$d/__init__.py" ]] || : > "$d/__init__.py"
done

write_if_missing() {  # $1 = path; content on stdin
  if [[ -e "$1" ]]; then cat >/dev/null; log "keep existing $1"; else cat > "$1"; log "wrote $1"; fi
}

write_if_missing .gitignore <<'EOF'
/data/
/artifacts/
/.last_verified_backup
.venv/
.venv-*/
__pycache__/
*.pyc
.ipynb_checkpoints/
.mypy_cache/
.ruff_cache/
.pytest_cache/
.env
mlruns/
EOF

write_if_missing pyproject.toml <<'EOF'
[project]
name = "csr"
version = "0.1.0"
description = "Signal -> Decide -> Cause -> Allocate: cross-service recommendation on public data"
readme = "README.md"
requires-python = ">=3.13,<3.14"
dependencies = [
  "numpy",
  "scipy",
  "pandas",
  "polars",
  "pyarrow",
  "duckdb",
  "scikit-learn",
  "lightgbm",
  "pydantic>=2",
  "pyyaml",
  "typer",
  "rich",
  "matplotlib",
  "tqdm",
  "huggingface_hub",
]

[project.optional-dependencies]
signal = ["optuna", "catboost", "kaggle", "lifelines"]
seq = ["torch"]
cause = ["econml", "scikit-uplift"]
allocate = ["ortools", "SALib"]
track = ["mlflow"]

[project.scripts]
csr = "csr.cli:app"

[dependency-groups]
dev = ["pytest", "ruff", "mypy", "pre-commit", "nbstripout", "jupyterlab", "ipykernel"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/csr"]

[tool.ruff]
line-length = 100
target-version = "py313"

[tool.pytest.ini_options]
testpaths = ["tests"]

# GPU torch: uncomment and match the CUDA version that `nvidia-smi` reports.
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu128" }]
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
EOF

write_if_missing src/csr/cli.py <<'EOF'
"""Command-line entry point: `uv run csr --help`."""
from pathlib import Path

import typer

app = typer.Typer(help="Cross-service recommendation research (Signal, Decide, Cause, Allocate).")


@app.command()
def info() -> None:
    """Print where the workspace, data and artifacts live."""
    root = Path(__file__).resolve().parents[2]
    for name in ("data/raw", "data/interim", "data/processed", "artifacts/runs"):
        path = root / name
        typer.echo(f"{name:16s} {path}  exists={path.exists()}")


if __name__ == "__main__":
    app()
EOF

write_if_missing README.md <<'EOF'
# cross-service-reco-signal-to-uplift

Signal -> Decide -> Cause -> Allocate: a four-part study of cross-service recommendation
in a multi-service super-app, on public data only.

- Plan and decisions: `docs/plan/`
- Dataset licenses and download steps: `DATA_LICENSES.md`
- Each article is pinned to a git tag (`a1-signal-v1.0`, ...).
EOF

write_if_missing DATA_LICENSES.md <<'EOF'
# Data licenses

No dataset is committed to this repository. Download each one with `scripts/download/`.

| Dataset | License (check before use) | Notes |
| --- | --- | --- |
| T-ECD | CC BY-NC-SA 4.0 | Non-commercial, share-alike; derived data keeps the license |
| Criteo Uplift v2 | see Criteo AI Lab page | |
| Open Bandit Dataset | CC BY 4.0 | |
| KuaiRand | CC BY 4.0 | |
| Hillstrom, X5, Lenta, Zvuk, MegaMarket, KuaiRec | to confirm | |
EOF

# Keep a copy of these scripts inside the repo.
if [[ "$(readlink -f "$HERE")" != "$(readlink -f "$CSR_SRC/scripts/wsl")" ]]; then
  for f in "$HERE"/*.sh; do
    [[ -e "scripts/wsl/$(basename "$f")" ]] || cp "$f" scripts/wsl/
  done
  chmod +x scripts/wsl/*.sh
  log "copied WSL scripts into scripts/wsl/"
fi

if [[ ! -d .git ]]; then
  git init -q -b main
  log "git init (branch main)"
fi
if ! git rev-parse --verify HEAD >/dev/null 2>&1; then
  if git config user.email >/dev/null 2>&1; then
    git add -A
    git commit -q -m "chore: bootstrap repository skeleton"
    log "initial commit created"
  else
    warn "git user.email not set; run: git config --global user.name ... && git config --global user.email ..."
  fi
fi

if (( INSTALL_UV )) && ! command -v uv >/dev/null 2>&1; then
  log "installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

cat <<EOF

Done. Next:
  cd $CSR_SRC
  uv python install 3.13.13
  uv sync --extra signal --group dev        # add --extra cause / allocate / seq when needed
  uv run csr info
  scripts/wsl/backup_to_d.sh                # first backup to $CSR_DEST
EOF
