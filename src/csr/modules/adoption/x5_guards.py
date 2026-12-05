"""X5 guards (no torch import): registration tags, the committed val report before the test, and the committed leakage-diagnostic report before any feature build, tuning or scoring.

Registered in docs/prereg/a1_x5_payments.md (tag a1-x5-prereg) and docs/prereg/a1_x5_amendment_1.md (tag a1-x5-amend1).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TAG = "a1-x5-prereg"
TAG2 = "a1-x5-amend1"  # amendment 1: retail-brand leakage diagnostic, decision rule, P_noretail sensitivity
VAL_REPORT = "docs/results/x5_val_report.md"
DIAG_REPORT = "docs/results/x5_leak_diagnostic.md"
X5_OUT = ROOT / "artifacts" / "x5"
BLOCKS = {"P": "q5p", "P_noretail": "q5pn"}  # block -> feature set


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True, stderr=subprocess.DEVNULL).strip()


def reg_guard(root: Path | None = None) -> None:
    """Both registration tags (the addendum and its amendment 1) must exist before any X5 result is produced."""
    try:
        tags = _git(root or ROOT, "tag", "--list").split()
    except Exception as e:
        raise PermissionError(f"cannot read git tags: {e}") from e
    for tg in (TAG, TAG2):
        if tg not in tags:
            raise PermissionError(f"X5 needs the registration tag {tg} before any result is produced")


def split_guard(split: str, root: Path | None = None) -> None:
    """``val`` needs the tags a1-x5-prereg and a1-x5-amend1; ``test`` additionally needs the val report committed (tracked, unchanged since its last commit)."""
    root = root or ROOT
    if split not in ("val", "test"):
        raise PermissionError(f"X5 reads val and test only, not '{split}'")
    reg_guard(root)
    if split == "test":
        try:
            committed = _git(root, "log", "-1", "--format=%H", "--", VAL_REPORT)
            dirty = _git(root, "status", "--porcelain", "--", VAL_REPORT)
        except Exception as e:
            raise PermissionError(f"cannot check the val report: {e}") from e
        if not committed or dirty:
            raise PermissionError(f"the test needs {VAL_REPORT} committed and unchanged (registered order: val report, then test)")


def diag_guard(root: Path | None = None, out: Path | None = None) -> str:
    """Amendment 1: before any feature build, tuning or scoring the leakage-diagnostic report must be committed and unchanged, the tag a1-x5-amend1 must exist and
    ``primary_block.txt`` must agree with the decision in ``leak_diag.json``. Returns the primary block ("P" or "P_noretail")."""
    root, out = root or ROOT, out or X5_OUT
    try:
        tags = _git(root, "tag", "--list").split()
        committed = _git(root, "log", "-1", "--format=%H", "--", DIAG_REPORT)
        dirty = _git(root, "status", "--porcelain", "--", DIAG_REPORT)
    except Exception as e:
        raise PermissionError(f"cannot check the leakage diagnostic: {e}") from e
    if TAG2 not in tags:
        raise PermissionError(f"X5 needs the registration tag {TAG2} before any result is produced")
    if not committed or dirty:
        raise PermissionError(f"X5 needs {DIAG_REPORT} committed and unchanged before any feature build or tuning (amendment 1: diagnostic first)")
    f, j = out / "primary_block.txt", out / "leak_diag.json"
    if not f.exists() or not j.exists():
        raise PermissionError(f"{f} or {j} is missing: the decision stage has not run")
    block = f.read_text().strip()
    if block not in BLOCKS or json.loads(j.read_text()).get("decision", {}).get("primary_block") != block:
        raise PermissionError(f"primary_block.txt ({block!r}) disagrees with the decision in {j}")
    return block
