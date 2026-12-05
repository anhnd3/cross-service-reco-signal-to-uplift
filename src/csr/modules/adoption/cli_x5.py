"""``python -m csr.modules.adoption.cli_x5 <command>``: X5 (payments as a source domain). See docs/prereg/a1_x5_payments.md.

A separate Typer app (not registered in ``csr.cli``) so that the X5 code never changes what the running X1 / X4 queues import.
Commands run from the repository root: ingest (download + filter), topk, features, tune, run, report, test, test-report, preflight.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import typer

app = typer.Typer(add_completion=False, no_args_is_help=True)
ROOT = Path(__file__).resolve().parents[4]
X5_DIR = ROOT / "artifacts" / "x5"
PAY_DIR = ROOT / "data" / "interim" / "payments_small"
RAW_TMP = ROOT / "data" / "raw" / "tecd_full_x5_tmp"
SMALL_USERS = ROOT / "data" / "raw" / "tecd" / "dataset" / "small" / "users.pq"
TOPK_JSON = ROOT / "data" / "processed" / "a1" / "payments_topk.json"
A1_CFG = ROOT / "configs" / "experiments" / "a1" / "e1_1_ladder.yaml"
X4_PARAMS = ROOT / "artifacts" / "x4" / "params" / "xgb.json"
X5_PARAMS = X5_DIR / "params" / "xgb_x5.json"
GATE = ROOT / "artifacts" / "x4" / "gate_boot.json"


def _ctx():
    from csr.modules.adoption.config_a1 import a1_config
    from csr.modules.adoption.store import Store

    return a1_config(A1_CFG), Store(ROOT / "data" / "interim" / "tecd", ROOT / "data" / "processed" / "a1")


def _stage(name: str, t0: float, **extra) -> None:
    from csr.core.runs import peak_rss_gb
    from csr.modules.adoption.experiments.track_m import torch_info

    X5_DIR.mkdir(parents=True, exist_ok=True)
    (X5_DIR / f"stage_{name}.json").write_text(json.dumps({"stage": name, "wall_s": round(time.perf_counter() - t0, 1), "peak_rss_gb": peak_rss_gb(), "device": torch_info()["device"],
                                                           "time": time.strftime("%F %T"), **extra}, indent=1))


def read_topk() -> list[int]:
    d = json.loads(TOPK_JSON.read_text())
    assert hashlib.sha256(json.dumps(d["topk"]).encode()).hexdigest() == d["sha256"], "payments_topk.json was modified"
    return d["topk"]


@app.command("ingest")
def ingest(lo: int = 1089, hi: int = 1291, min_free_gb: float = 100.0) -> None:
    """Download day by day (serial, resumable), filter to the Small user ids, write data/interim/payments_small/<day>.parquet, delete the raw file."""
    from csr.modules.adoption import payments as P

    t0 = time.perf_counter()
    r = P.ingest_range(SMALL_USERS, PAY_DIR, RAW_TMP, lo, hi, min_free_gb=min_free_gb, log=typer.echo)
    typer.echo(json.dumps({**r, **P.check_coverage(PAY_DIR, lo, hi)}))
    _stage("ingest", t0, **r)


@app.command("topk")
def topk() -> None:
    """The 20 most frequent brands among Small-user payments before the first train cutoff; written once (sha256 recorded), never changed."""
    from csr.modules.adoption import payments as P

    cfg, _ = _ctx()
    P.check_coverage(PAY_DIR)
    tk = P.select_topk(PAY_DIR, cfg.win)
    new = {"topk": tk, "sha256": hashlib.sha256(json.dumps(tk).encode()).hexdigest(), "rule": f"top {P.TOPK} non-null brand_id by row count among Small-user payments with ts < c(origin {P.TOPK_BEFORE_DAY}), ties by smaller id"}
    if TOPK_JSON.exists():
        assert json.loads(TOPK_JSON.read_text())["topk"] == tk, "the top-brand list changed: payments_small differs from the one the list was computed on"
    else:
        TOPK_JSON.write_text(json.dumps(new, indent=1))
    typer.echo(json.dumps(new))


@app.command("features")
def features(split: str = "train", tier: str | None = None) -> None:
    """Block P for the origins of a split: train -> S2 (default), val and test -> S3 (default). val needs the tag, test needs the committed val report."""
    from csr.modules.adoption import payments as P
    from csr.modules.adoption.experiments.x5 import split_guard

    cfg, s = _ctx()
    if split in ("val", "test"):
        split_guard(split)
    origins = list(getattr(cfg.cal, split))
    tier = tier or ("S2" if split == "train" else "S3")
    t0 = time.perf_counter()
    P.check_coverage(PAY_DIR)
    r = P.run_pay_features(s, cfg, tier, origins, PAY_DIR, read_topk(), log=typer.echo)
    _stage(f"features_{split}_{tier}", t0, origins=origins)
    typer.echo(json.dumps(r))


@app.command("tune")
def tune(max_trials: int = 50, cap_h: float = 0.5, smoke: bool = False) -> None:
    """Optuna studies (outcome x {q5, q5p}); trial 0 = the X4 tuned XGBoost Q5 configuration of the outcome."""
    from csr.modules.adoption.experiments import x4, x5

    x4.SMOKE = smoke
    cfg, s = _ctx()
    t0 = time.perf_counter()
    studies = [(o, fs) for o in x5.OUTCOMES for fs in ("q5", "q5p")]
    res = x5.tune_x5(s, cfg, studies, X5_PARAMS, max_trials, cap_h, "S2", X4_PARAMS, typer.echo)
    typer.echo(json.dumps({"gpu_hours_total": res["gpu_hours_total"], "n_done": {k: v["n_done"] for k, v in res["studies"].items()}}))
    _stage("tune", t0)


@app.command("run")
def run(seeds: str = "17,23,42", smoke: bool = False) -> None:
    """Final fits (seeds 17, 23, 42) of q5, q5p and q2, boosters saved, S3 val scores."""
    from csr.modules.adoption.experiments import x4, x5

    x4.SMOKE = smoke
    cfg, s = _ctx()
    t0 = time.perf_counter()
    x5.run_x5(s, cfg, X5_PARAMS, X5_DIR, seeds=tuple(int(x) for x in seeds.split(",")), x4_params=X4_PARAMS, log=typer.echo)
    _stage("run", t0)


def _report(split: str, n_boot: int) -> None:
    from csr.modules.adoption.report_x5 import build, gate_ok, render

    if not gate_ok(GATE):
        typer.echo("no CI is reported: the GPU bootstrap gate has not passed")
        raise typer.Exit(3)
    t0 = time.perf_counter()
    res = build(X5_DIR, split, n_boot)
    (X5_DIR / f"summary_{split}.json").write_text(json.dumps(res, indent=1, default=float))
    val = json.loads((X5_DIR / "summary_val.json").read_text()) if split == "test" else None
    rep = ROOT / "docs" / "results" / f"x5_{split}_report.md"
    rep.write_text(render(res, X5_DIR, val))
    typer.echo(f"report: {rep}")
    _stage(f"report_{split}", t0)


@app.command("report")
def report(n_boot: int = 1000) -> None:
    """Val report docs/results/x5_val_report.md (needs the bootstrap gate of X4)."""
    from csr.modules.adoption.experiments.x5 import split_guard

    split_guard("val")
    _report("val", n_boot)


@app.command("test")
def test() -> None:
    """Scores the S3 test rows once with the boosters that scored val. Refused unless the tag exists and the val report is committed."""
    from csr.modules.adoption.experiments import x5

    x5.split_guard("test")
    cfg, s = _ctx()
    t0 = time.perf_counter()
    x5.run_test(s, cfg, X5_DIR, log=typer.echo)
    _stage("test", t0)


@app.command("test-report")
def test_report(n_boot: int = 1000) -> None:
    from csr.modules.adoption.experiments.x5 import split_guard

    split_guard("test")
    _report("test", n_boot)


@app.command("preflight")
def preflight(split: str = "val") -> None:
    """Cheap checks before a stage: tag, bootstrap gate, X4 parameters, payments coverage, top-brand list. Exit 2 on a failure."""
    from csr.modules.adoption import payments as P
    from csr.modules.adoption.experiments.x5 import split_guard

    problems = []
    try:
        split_guard(split)
    except PermissionError as e:
        problems.append(str(e))
    if not GATE.exists() or not json.loads(GATE.read_text()).get("pass"):
        problems.append("artifacts/x4/gate_boot.json missing or not passed")
    if not X4_PARAMS.exists():
        problems.append("artifacts/x4/params/xgb.json missing")
    try:
        typer.echo(json.dumps(P.check_coverage(PAY_DIR)))
    except FileNotFoundError as e:
        problems.append(str(e))
    if TOPK_JSON.exists():
        read_topk()
    else:
        problems.append("data/processed/a1/payments_topk.json missing")
    if problems:
        typer.echo("PREFLIGHT FAILED: " + "; ".join(problems))
        raise typer.Exit(2)
    typer.echo("preflight ok")


if __name__ == "__main__":
    app()
