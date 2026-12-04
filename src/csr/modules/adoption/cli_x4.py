"""``csr adoption x4-*`` commands (X4, GPU only, val only). Registered from ``csr.cli``. See docs/prereg/a1_x4_learners.md and a1_x4_amendment_1.md.

``--smoke``: preflight on a small tier; no metric is printed or saved (APs become None) and nothing is read outside the val origins.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import typer

X4_DIR = Path("artifacts/x4")


def register(adoption: typer.Typer) -> None:
    def _ctx(name: str, extra: dict, smoke: bool):
        from csr.cli import A1_CFG, _store, _tm_run
        from csr.modules.adoption.config_a1 import a1_config
        from csr.modules.adoption.experiments import x4

        x4.SMOKE = smoke
        cfg, s = a1_config(A1_CFG), _store()
        rd = _tm_run(name, {**extra, "smoke": smoke, "concurrent": False}, 17)
        return cfg, s, rd

    def _studies(spec: str):
        return [(a.split(":")[0], a.split(":")[1]) for a in spec.split(",")]

    def _finish(rd: Path, name: str, t0: float) -> None:
        from csr.core.runs import finish_run, record_stage
        from csr.modules.adoption.experiments.track_m import torch_info

        record_stage(rd, name, time.perf_counter() - t0, device=torch_info()["device"], concurrent=False)
        finish_run(rd)

    @adoption.command("x4-gate")
    def x4_gate(preds: Path = Path("artifacts/runs/20261129-140148_a1-ladder-s3_96808d5/preds.parquet"), metrics: Path = Path("artifacts/runs/20261129-140148_a1-ladder-s3_96808d5/metrics.json"),
                n_boot: int = 1000, out: Path = X4_DIR) -> None:
        """Stage 0: the torch GPU bootstrap must reproduce the CPU bootstrap of val A1 Q2 -> Q5 (+7.67% [3.87, 10.90]); exit 3 if it does not."""
        from csr.cli import OUT
        from csr.core.eval.gpuboot import require_cuda
        from csr.modules.adoption.report_x4 import run_gate

        require_cuda()
        res = run_gate(preds, metrics, OUT / out / "gate_boot.json", n_boot)
        typer.echo(json.dumps({k: res[k] for k in ("pass", "point_ok", "endpoints_ok", "point_rel_diff", "spread")}, indent=1))
        if not res["pass"]:
            typer.echo("GATE FAILED: the GPU bootstrap is not validated; no CI-reporting stage may run")
            raise typer.Exit(3)

    @adoption.command("x4-tune")
    def x4_tune(arm: str, studies: str = "A1:q2,A1:q5,B1:q2,B1:q5,B2:q2,B2:q5", max_trials: int = 50, cap_h: float = 0.5, tier: str = "S2", out: Path = X4_DIR, smoke: bool = False) -> None:
        """Optuna TPE studies of one arm (xgb, tabm, realmlp): trial 0 = probe, at most max_trials or cap_h GPU-hours per study; restartable."""
        from csr.cli import OUT
        from csr.core.eval.gpuboot import require_cuda
        from csr.modules.adoption.experiments import x4

        require_cuda()
        t0 = time.perf_counter()
        cfg, s, rd = _ctx(f"a1-x4-tune-{arm}", {"arm": arm, "studies": studies, "tier": tier, "max_trials": max_trials, "cap_h": cap_h}, smoke)
        res = x4.tune_arm(s, cfg, arm, _studies(studies), OUT / out / "params" / f"{arm}.json", max_trials, cap_h, tier, typer.echo)
        typer.echo(json.dumps({"arm": arm, "gpu_hours_total": res["gpu_hours_total"], "n_done": {k: v["n_done"] for k, v in res["studies"].items()}}))
        _finish(rd, f"tune_{arm}", t0)

    @adoption.command("x4-run")
    def x4_run(arm: str, outcomes: str = "A1,B1,B2", fsets: str = "q2,q5", seeds: str = "17,23,42", tier_train: str = "S2", tier_eval: str = "S3", out: Path = X4_DIR,
               smoke: bool = False) -> None:
        """Final fits (seeds 17, 23, 42), inner-val scores (seed 17) and S3 val scores of one arm."""
        from csr.cli import OUT
        from csr.core.eval.gpuboot import require_cuda
        from csr.modules.adoption.experiments import x4

        require_cuda()
        t0 = time.perf_counter()
        cfg, s, rd = _ctx(f"a1-x4-run-{arm}", {"arm": arm, "tier_train": tier_train, "tier_eval": tier_eval, "seeds": seeds}, smoke)
        x4.run_arm(s, cfg, arm, OUT / out / "params" / f"{arm}.json", OUT / out, tuple(outcomes.split(",")), tuple(fsets.split(",")), tuple(int(x) for x in seeds.split(",")), tier_train,
                   tier_eval, typer.echo)
        _finish(rd, f"run_{arm}", t0)

    @adoption.command("x4-tabicl-grid")
    def x4_tabicl_grid(studies: str = "A1:q2,A1:q5,B1:q2,B1:q5,B2:q2,B2:q5", tier: str = "S2", out: Path = X4_DIR, smoke: bool = False) -> None:
        """TabICLv2 fixed grid (context x n_estimators) on a 25% user sample of inner-val."""
        from csr.cli import OUT
        from csr.core.eval.gpuboot import require_cuda
        from csr.modules.adoption.experiments import x4

        require_cuda()
        t0 = time.perf_counter()
        cfg, s, rd = _ctx("a1-x4-tabicl-grid", {"studies": studies, "tier": tier}, smoke)
        x4.tabicl_grid(s, cfg, OUT / out / "params" / "tabicl_grid.json", _studies(studies), tier=tier, log=typer.echo)
        _finish(rd, "tabicl_grid", t0)

    @adoption.command("x4-tabicl-run")
    def x4_tabicl_run(outcomes: str = "A1,B1,B2", fsets: str = "q2,q5", seeds: str = "17,23,42", tier_train: str = "S2", tier_eval: str = "S3", cap_h: float = 7.0, out: Path = X4_DIR,
                      smoke: bool = False) -> None:
        """TabICLv2 final scorings (context samples as seeds) under the 7 GPU-hour cap of the arm."""
        from csr.cli import OUT
        from csr.core.eval.gpuboot import require_cuda
        from csr.modules.adoption.experiments import x4

        require_cuda()
        t0 = time.perf_counter()
        cfg, s, rd = _ctx("a1-x4-tabicl-run", {"tier_train": tier_train, "tier_eval": tier_eval, "seeds": seeds, "cap_h": cap_h}, smoke)
        x4.tabicl_run(s, cfg, OUT / out / "params" / "tabicl_grid.json", OUT / out, tuple(outcomes.split(",")), tuple(fsets.split(",")), tuple(int(x) for x in seeds.split(",")), tier_train,
                      tier_eval, cap_h, typer.echo)
        _finish(rd, "tabicl_run", t0)

    @adoption.command("x4-variant")
    def x4_variant(variant: str, outcomes: str = "A1,B1,B2", seeds: str = "17,23,42", tier_train: str = "S2", tier_eval: str = "S3", out: Path = X4_DIR, smoke: bool = False) -> None:
        """One XGBoost variant (cohort, rankmap, focal, kmeans) on Q5: own parameters on inner-val (0.25 GPU-h per outcome), final fits, val scores."""
        from csr.cli import OUT
        from csr.core.eval.gpuboot import require_cuda
        from csr.modules.adoption.experiments import x4

        require_cuda()
        t0 = time.perf_counter()
        cfg, s, rd = _ctx(f"a1-x4-variant-{variant}", {"variant": variant, "tier_train": tier_train, "tier_eval": tier_eval, "seeds": seeds}, smoke)
        x4.run_variant(s, cfg, variant, OUT / out / "params" / "xgb.json", OUT / out, tuple(outcomes.split(",")), tuple(int(x) for x in seeds.split(",")), tier_train, tier_eval,
                       log=typer.echo)
        _finish(rd, f"variant_{variant}", t0)

    @adoption.command("x4-futility")
    def x4_futility(out: Path = X4_DIR, preds: Path = Path("artifacts/runs/20261129-140148_a1-ladder-s3_96808d5/preds.parquet")) -> None:
        """Amendment 1 (b): c_L of the P1 arms at the point estimate; writes futility.json (branch STOP / CONTINUE); exit 4 if undetermined."""
        from csr.cli import OUT
        from csr.modules.adoption.report_x4 import futility

        res = futility(OUT / out, preds)
        (OUT / out).mkdir(parents=True, exist_ok=True)
        (OUT / out / "futility.json").write_text(json.dumps(res, indent=1, default=float))
        typer.echo(json.dumps(res, indent=1, default=float))
        if res["branch"] == "UNDETERMINED":
            raise typer.Exit(4)

    @adoption.command("x4-ensemble")
    def x4_ensemble(out: Path = X4_DIR, seeds: str = "17,23,42") -> None:
        """Ensemble of the arms that exist: weights on inner-val, fixed for val."""
        from csr.cli import OUT
        from csr.core.eval.gpuboot import require_cuda
        from csr.modules.adoption.report_x4 import ensemble

        require_cuda()
        ensemble(OUT / out, seeds=tuple(int(x) for x in seeds.split(",")), log=typer.echo)

    @adoption.command("x4-report")
    def x4_report(out: Path = X4_DIR, n_boot: int = 1000, report: Path = Path("docs/results/x4_val_report.md"),
                  preds: Path = Path("artifacts/runs/20261129-140148_a1-ladder-s3_96808d5/preds.parquet")) -> None:
        """The X4 table with GPU bootstrap CIs. Refuses to run unless the bootstrap gate passed."""
        from csr.cli import OUT
        from csr.core.eval.gpuboot import require_cuda
        from csr.modules.adoption.report_x4 import build, render

        g = OUT / out / "gate_boot.json"
        if not g.exists() or not json.loads(g.read_text()).get("pass"):
            typer.echo("no CI is reported: the GPU bootstrap gate has not passed")
            raise typer.Exit(3)
        require_cuda()
        res = build(OUT / out, preds, n_boot=n_boot)
        (OUT / out / "x4_summary.json").write_text(json.dumps(res, indent=1, default=float))
        (OUT / report).parent.mkdir(parents=True, exist_ok=True)
        (OUT / report).write_text(render(res, OUT / out))
        typer.echo(f"report: {report}")
