"""Command-line entry point: `uv run csr --help`."""
from __future__ import annotations

import json
from pathlib import Path

import typer

app = typer.Typer(help="Cross-service recommendation research (Signal, Decide, Cause, Allocate).")
adoption = typer.Typer(help="Article 1: does cross-domain behaviour predict first adoption?")
app.add_typer(adoption, name="adoption")

from csr.modules.decision.cli import decision

app.add_typer(decision, name="decision")
ROOT = Path(__file__).resolve().parents[2]


@app.command()
def info() -> None:
    """Print where the workspace, data and artifacts live."""
    for name in ("data/raw", "data/interim", "data/processed", "artifacts/runs"):
        path = ROOT / name
        typer.echo(f"{name:16s} {path}  exists={path.exists()}")


@adoption.command()
def smoke(n_users: int = 1500, n_boot: int = 200) -> None:
    """End-to-end E1.1 on synthetic data with a planted cross-domain signal."""
    from datetime import timedelta

    from csr.core.runs import start_run, write_metrics
    from csr.core.time.split import TemporalSplit
    from csr.modules.adoption.experiments.e1_1_ladder import E11Config, build_table, run
    from csr.modules.adoption.export import value_ref, write_export
    from csr.modules.adoption.labels import LabelDef
    from csr.modules.adoption.synthetic import day, generate

    cfg = E11Config(n_boot=n_boot)
    ldef = LabelDef(
        strict={"retail": ("order",), "marketplace": ("order",), "offers": ("transition",)},
        targets=("marketplace", "offers"),
    )
    split = TemporalSplit(
        train=[day(d) for d in range(90, 141, 7)],
        val=[day(d) for d in (154, 161, 168)],
        test=[day(d) for d in (182, 189, 196)],
        horizon=timedelta(days=cfg.win.H_days),
        gap=(day(175),),
    )
    events = generate(n_users=n_users)
    tab = build_table(events, split, ldef, cfg)
    res = run(tab, ldef, cfg)
    res.pop("_scored")
    preds = res.pop("_export")
    rundir = start_run(ROOT / "artifacts" / "runs", "e1-1-smoke", {"n_users": n_users, "n_boot": n_boot})
    write_metrics(rundir, res)
    write_export(rundir, preds, value_ref(events, ldef, split, cfg.win))
    typer.echo(json.dumps({k: res[k] for k in ("ap", "ap_by_target", "primary")}, indent=2, default=float))
    typer.echo(f"run: {rundir}")


if __name__ == "__main__":
    app()
