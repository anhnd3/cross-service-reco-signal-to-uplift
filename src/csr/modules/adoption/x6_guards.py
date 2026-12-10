"""X6 guards (no torch import): the registration tag, the committed val report before the test, and the committed receipts leakage-diagnostic report before every receipts stage.

Registered in docs/prereg/a1_x6_signal_ext.md (tag a1-x6-prereg). Same mechanism as ``x5_guards``.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TAG = "a1-x6-prereg"
VAL_REPORT = "docs/results/x6_val_report.md"
DIAG_REPORT = "docs/results/x6_leak_diagnostic.md"
E0A_REPORT = "docs/results/x6_e0a_audit.md"
TEST_REPORT = "docs/results/x6_test_report.md"
X6_OUT = ROOT / "artifacts" / "x6"
RCPT_BLOCKS = ("R", "R_nocat")
X5_BLOCKS = {"P": "q5p", "P_noretail": "q5pn"}  # X5 block -> X5 feature set


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True, stderr=subprocess.DEVNULL).strip()


def reg_guard(root: Path | None = None) -> None:
    """The registration tag must exist before any X6 stage that builds a feature, fits a model or produces a score or a metric."""
    try:
        tags = _git(root or ROOT, "tag", "--list").split()
    except Exception as e:
        raise PermissionError(f"cannot read git tags: {e}") from e
    if TAG not in tags:
        raise PermissionError(f"X6 needs the registration tag {TAG} before any result is produced")


def split_guard(split: str, root: Path | None = None) -> None:
    """``val`` needs the tag; ``test`` additionally needs the val report committed (tracked, unchanged since its last commit)."""
    root = root or ROOT
    if split not in ("val", "test"):
        raise PermissionError(f"X6 reads val and test only, not '{split}'")
    reg_guard(root)
    if split == "test":
        committed_unchanged(VAL_REPORT, root, "the test needs {r} committed and unchanged (registered order: val report, then test)")


def committed_unchanged(report: str, root: Path, msg: str) -> None:
    try:
        committed = _git(root, "log", "-1", "--format=%H", "--", report)
        dirty = _git(root, "status", "--porcelain", "--", report)
    except Exception as e:
        raise PermissionError(f"cannot check {report}: {e}") from e
    if not committed or dirty:
        raise PermissionError(msg.format(r=report))


def diag_guard(root: Path | None = None, out: Path | None = None) -> str:
    """Every receipts stage: the tag exists, the diagnostic report is committed and unchanged, ``primary_receipts_block.txt`` agrees with the decision in
    ``x6_leak_diag.json``. Returns the primary receipts block (``R`` or ``R_nocat``)."""
    root, out = root or ROOT, out or X6_OUT
    reg_guard(root)
    committed_unchanged(DIAG_REPORT, root, "X6 needs {r} committed and unchanged before any receipts feature build, tuning or scoring (section 7.1: diagnostic first)")
    f, j = out / "primary_receipts_block.txt", out / "x6_leak_diag.json"
    if not f.exists() or not j.exists():
        raise PermissionError(f"{f} or {j} is missing: the decision stage has not run")
    block = f.read_text().strip()
    if block not in RCPT_BLOCKS or json.loads(j.read_text()).get("decision", {}).get("primary_block") != block:
        raise PermissionError(f"primary_receipts_block.txt ({block!r}) disagrees with the decision in {j}")
    return block


def x5_primary(root: Path | None = None, x5_out: Path | None = None) -> str:
    """The X5 primary block (``P`` or ``P_noretail``): ``artifacts/x5/primary_block.txt`` checked against the committed X5 report (the decision line)."""
    root = root or ROOT
    x5_out = x5_out or ROOT / "artifacts" / "x5"
    f = x5_out / "primary_block.txt"
    if not f.exists():
        raise PermissionError(f"{f} is missing")
    block = f.read_text().strip()
    rep = root / "docs" / "results" / "x5_leak_diagnostic.md"
    if block not in X5_BLOCKS or not rep.exists() or f"**{block}** is the primary block" not in rep.read_text():
        raise PermissionError(f"X5 primary block {block!r} is not confirmed by the committed docs/results/x5_leak_diagnostic.md")
    return block
