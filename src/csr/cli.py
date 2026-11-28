"""Command-line entry point: `uv run csr --help`."""
from pathlib import Path

import typer

app = typer.Typer(help="Cross-service recommendation research (Signal, Decide, Cause, Allocate).")


@app.callback()
def main() -> None:
    """Keep `csr` a command group even while it has a single subcommand."""


@app.command()
def info() -> None:
    """Print where the workspace, data and artifacts live."""
    root = Path(__file__).resolve().parents[2]
    for name in ("data/raw", "data/interim", "data/processed", "artifacts/runs"):
        path = root / name
        typer.echo(f"{name:16s} {path}  exists={path.exists()}")


if __name__ == "__main__":
    app()
