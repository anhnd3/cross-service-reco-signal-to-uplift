"""`csr decision ...`: article 2 commands. Heavy imports stay inside commands."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import typer

decision = typer.Typer(help="Article 2: from fixed top-K to calibrated show/no-show decisions.")
ROOT = Path(__file__).resolve().parents[4]
PREREG = ROOT / "docs" / "prereg" / "a2_decide.md"


def _prereg_committed() -> bool:
    if not PREREG.exists():
        return False
    out = subprocess.run(["git", "log", "--oneline", "--", str(PREREG)], cwd=ROOT,
                         capture_output=True, text=True)
    return out.returncode == 0 and bool(out.stdout.strip())


def _as_val_stage(df):
    """Val stage: the last val origin plays test, rules are fit on the earlier val origins."""
    import polars as pl

    val = df.filter(pl.col("split") == "val")
    last = val["origin"].max()
    return val.with_columns(pl.when(pl.col("origin") == last).then(pl.lit("test"))
                            .otherwise(pl.lit("val")).alias("split"))


@decision.command()
def smoke(n_users: int = 8000, n_boot: int = 300) -> None:
    """E2.0 checks, E2.2 curves, E2.5 heads and E2.6 conformal on synthetic data with known probabilities."""
    from csr.core.runs import start_run, write_metrics
    from csr.modules.decision.experiments import e2_0_pipeline, e2_5_heads, e2_6_conformal
    from csr.modules.decision.experiments.common import DecisionFrame
    from csr.modules.decision.experiments.e2_2_curves import E22Config, run
    from csr.modules.decision.synthetic import SynthConfig, features_for_head, generate

    checks = e2_0_pipeline.run()
    fr = DecisionFrame.from_export(generate(SynthConfig(n_users=n_users)))
    res = run(fr, E22Config(n_boot=n_boot))
    conf = e2_6_conformal.run(fr)
    X, y, p = features_for_head()
    heads = e2_5_heads.run(X, y, e2_5_heads.E25Config(seeds=(0, 1)), p_true=p)
    rundir = start_run(ROOT / "artifacts" / "runs", "e2-smoke", {"n_users": n_users, "n_boot": n_boot})
    write_metrics(rundir, {"e2_0": checks, "e2_2": res, "e2_5": heads, "e2_6": conf})
    summary = {
        "e2_0_all_pass": checks["all_pass"],
        "nu_area": {k: round(v, 4) for k, v in res["nu_area"].items()},
        "primary_D2_minus_D0star": {k: res["primary"][k] for k in ("delta", "ci_low", "ci_high")},
        "D2_minus_D1t": {k: res["secondary"]["D2-D1t"][k] for k in ("delta", "ci_low", "ci_high", "p_holm")},
        "share_k0_D2": res["k_dist"]["D2"]["share_k0"],
        "e2_5_scaled_nu_area": {k: v["mean"]["scaled"]["nu_area"] for k, v in heads["by_objective"].items()},
        "e2_6_fdr_minus_alpha": {k: round(v["fdr_minus_alpha"], 4) for k, v in conf["summary"].items()},
    }
    typer.echo(json.dumps(summary, indent=2, default=float))
    typer.echo(f"run: {rundir}")


@decision.command("check-inputs")
def check_inputs(a1_run: str) -> None:
    """Validate the article-1 export: schema, logits, neg_w, val + test (+ gap) origins."""
    import polars as pl

    from csr.modules.decision.sources.a1_scores import check_inputs as check

    df = pl.read_parquet(ROOT / "artifacts" / "runs" / a1_run / "preds.parquet")
    problems = check(df)
    for p in problems:
        typer.echo(f"FAIL {p}")
    if "split" in df.columns and "gap" not in set(df["split"].unique().to_list()):
        typer.echo("WARN no gap-origin scores: D2r cannot refit at the second test origin")
    typer.echo("OK" if not problems else f"{len(problems)} problem(s)")
    raise typer.Exit(code=1 if problems else 0)


@decision.command("e2-2")
def e2_2(a1_run: str, model: str = "lightgbm", seed: int | None = typer.Option(None, help="default: first seed in the export"),
         stage: str = "val", n_boot: int = 1000) -> None:
    """Primary curves on a real article-1 export. --stage test needs a committed prereg."""
    from csr.core.runs import start_run, write_metrics
    from csr.modules.decision.experiments.common import DecisionFrame
    from csr.modules.decision.experiments.e2_2_curves import E22Config, run
    from csr.modules.decision.sources.a1_scores import load_scores

    if stage == "test" and not _prereg_committed():
        raise typer.BadParameter("commit docs/prereg/a2_decide.md before opening test origins")
    import polars as pl

    df = load_scores(ROOT / "artifacts" / "runs" / a1_run, model)
    seeds = sorted(df["seed"].unique().to_list())
    seed = seeds[0] if seed is None and seeds else seed
    df = df.filter(pl.col("seed") == seed)
    if df.height == 0:
        raise typer.BadParameter(f"no rows for model={model!r}, seed={seed}; seeds in export: {seeds}")
    df = _as_val_stage(df) if stage == "val" else df
    res = run(DecisionFrame.from_export(df), E22Config(n_boot=n_boot))
    rundir = start_run(ROOT / "artifacts" / "runs", f"e2-2-{stage}", {"a1_run": a1_run, "model": model, "seed": seed})
    write_metrics(rundir, res)
    typer.echo(json.dumps({"nu_area": res["nu_area"], "primary": res["primary"]}, indent=2, default=float))
    typer.echo(f"run: {rundir}")
