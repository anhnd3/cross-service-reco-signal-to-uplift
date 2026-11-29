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


TECD_ROOT = ROOT / "data" / "raw" / "tecd" / "dataset" / "small"


@adoption.command()
def days() -> None:
    """List the days and sizes of T-ECD Small on the Hub (no download)."""
    from csr.modules.adoption.profile import format_days, list_days

    typer.echo(format_days(list_days()))


@adoption.command()
def profile(out: Path = Path("docs/dataset_cards/tecd_profile.md")) -> None:
    """P1-P2 profile of the locally downloaded T-ECD files -> markdown dataset card."""
    from csr.modules.adoption.profile import profile as run_profile

    run_profile(TECD_ROOT, ROOT / out)
    typer.echo(f"wrote {ROOT / out}")


@adoption.command()
def manifest(
    out: Path = Path("configs/datasets/manifests/tecd_small_probe.json"),
) -> None:
    """sha256 of every downloaded parquet plus the dataset commit sha."""
    from csr.modules.adoption.profile import list_days, probe_manifest

    m = probe_manifest(TECD_ROOT, list_days()["sha"], ROOT / out)
    typer.echo(f"{len(m['files'])} files, dataset sha {m['dataset_sha']} -> {ROOT / out}")


@adoption.command()
def integrity(
    out: Path = Path("data/interim/m1a/integrity.parquet"),
    manifest: Path = Path("configs/datasets/manifests/tecd_small_full.json"),
) -> None:
    """M1a: per-file rows/users/timestamp check and sha256 manifest for all downloaded days."""
    from csr.modules.adoption.m1a import integrity as run
    from csr.modules.adoption.profile import list_days

    df = run(TECD_ROOT, ROOT / out, ROOT / manifest, list_days()["sha"])
    typer.echo(f"{df.height} day files; day_ok all={df['day_ok'].all()}; manifest {ROOT / manifest}")


@adoption.command()
def halfday(
    out: Path = Path("data/interim/m1a/halfday"),
    uhash_lt: int = typer.Option(100, help="keep users with uhash_v1 < N (S1 = 5, full = 100)"),
) -> None:
    """M1a: half-day aggregates for days < 1264 (resumable)."""
    from csr.modules.adoption.m1a import build_halfday

    typer.echo(f"wrote {build_halfday(TECD_ROOT, ROOT / out, uhash_lt)} new day files under {ROOT / out}")


@adoption.command()
def m1a(
    halfday_dir: Path = Path("data/interim/m1a/halfday"),
    out_md: Path = Path("docs/dataset_cards/tecd_m1a_profile.md"),
    out_json: Path = Path("docs/dataset_cards/tecd_m1a_profile.json"),
) -> None:
    """M1a: G1a tables on the train and val origins (needs `adoption halfday` first)."""
    from csr.modules.adoption.m1a import profile_m1a

    res = profile_m1a(TECD_ROOT, ROOT / halfday_dir, ROOT / out_md, ROOT / out_json, ROOT / "data/interim/m1a/integrity.parquet")
    typer.echo(json.dumps(res["gates"], indent=1))


@adoption.command()
def m1b(
    halfday_dir: Path = Path("data/interim/m1a/halfday"),
    out_dir: Path = Path("docs/dataset_cards"),
) -> None:
    """M1b: drift diagnosis, order spacing, calendar check, re-profile on the drift-aware calendar."""
    from csr.modules.adoption import calendar_a1 as cal
    from csr.modules.adoption.m1a import load_outcomes
    from csr.modules.adoption.m1b import drift_diagnosis, order_jitter, reprofile

    typer.echo(json.dumps(cal.check_all()))
    out = ROOT / out_dir
    drift = drift_diagnosis(TECD_ROOT)
    weekly = drift.pop("weekly")
    jit = order_jitter(load_outcomes(TECD_ROOT)["A1"])
    (out / "tecd_m1b_drift_jitter.json").write_text(json.dumps({"drift": drift, "order_jitter": jit}, indent=1, default=str))
    weekly.write_csv(out / "tecd_m1b_retail_view_weekly.csv")
    res = reprofile(TECD_ROOT, ROOT / halfday_dir, out / "tecd_m1b_profile.md", out / "tecd_m1b_profile.json")
    typer.echo(json.dumps(res["gates"], indent=1))


if __name__ == "__main__":
    app()
