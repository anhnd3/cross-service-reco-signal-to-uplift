"""Guards of the X1 test split: needs the frozen pre-registration, never writes into the val directory, never runs in smoke mode."""
from pathlib import Path

import pytest
import typer

from csr import cli


def test_val_is_allowed_and_test_needs_its_own_out(monkeypatch):
    monkeypatch.setattr("csr.modules.adoption.index.prereg_frozen", lambda root: True)
    cli._x1_split("val", cli.TM_DIR / "x1", False)
    cli._x1_split("val", cli.TM_DIR / "x1", True)
    cli._x1_split("test", cli.TM_DIR / "x1_test", False)
    with pytest.raises(typer.BadParameter, match="own --out"):
        cli._x1_split("test", cli.TM_DIR / "x1", False)
    with pytest.raises(typer.BadParameter, match="val-only"):
        cli._x1_split("test", cli.TM_DIR / "x1_test", True)
    with pytest.raises(typer.BadParameter, match="val or test"):
        cli._x1_split("gap", Path("x"), False)


def test_test_is_refused_before_the_freeze(monkeypatch):
    monkeypatch.setattr("csr.modules.adoption.index.prereg_frozen", lambda root: False)
    with pytest.raises(typer.BadParameter, match="frozen"):
        cli._x1_split("test", cli.TM_DIR / "x1_test", False)
