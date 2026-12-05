"""``python -m csr.modules.adoption.cli_x5 <command>``: X5 (payments as a source domain). See docs/prereg/a1_x5_payments.md.

A separate Typer app (not registered in ``csr.cli``) so that the X5 code never changes what the running X1 / X4 queues import.
Commands run from the repository root: ingest (download + filter), leak-diag, decide (amendment 1: diagnostic and primary-block decision, before any feature), topk,
features, tune, run, report, test, test-report, preflight.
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
TOPK_NR_JSON = ROOT / "data" / "processed" / "a1" / "payments_topk_noretail.json"  # P_noretail: top-20 re-chosen without retail-catalogue brands
DIAG_JSON = X5_DIR / "leak_diag.json"
PRIMARY_TXT = X5_DIR / "primary_block.txt"
DIAG_MD = ROOT / "docs" / "results" / "x5_leak_diagnostic.md"
AMENDMENT = ROOT / "docs" / "prereg" / "a1_x5_amendment_1.md"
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


def read_topk(block: str = "P") -> list[int]:
    path = TOPK_NR_JSON if block == "P_noretail" else TOPK_JSON
    d = json.loads(path.read_text())
    assert hashlib.sha256(json.dumps(d["topk"]).encode()).hexdigest() == d["sha256"], f"{path.name} was modified"
    return d["topk"]


def guarded() -> str:
    """Amendment 1: every command after the diagnostic refuses to run unless the diagnostic report is committed and primary_block.txt agrees with it. Returns the primary block."""
    from csr.modules.adoption.x5_guards import diag_guard

    try:
        return diag_guard()
    except PermissionError as e:
        typer.echo(f"refused: {e}")
        raise typer.Exit(4) from e


@app.command("ingest")
def ingest(lo: int = 1089, hi: int = 1291, min_free_gb: float = 100.0) -> None:
    """Download day by day (serial, resumable), filter to the Small user ids, write data/interim/payments_small/<day>.parquet, delete the raw file."""
    from csr.modules.adoption import payments as P

    t0 = time.perf_counter()
    r = P.ingest_range(SMALL_USERS, PAY_DIR, RAW_TMP, lo, hi, min_free_gb=min_free_gb, log=typer.echo)
    typer.echo(json.dumps({**r, **P.check_coverage(PAY_DIR, lo, hi)}))
    _stage("ingest", t0, **r)


@app.command("leak-diag")
def leak_diag(n_boot: int = 1000) -> None:
    """Amendment 1, section 3: retail-brand (A1) and offers-brand (B2) leakage diagnostic at the TRAIN origins only (no model). Writes artifacts/x5/leak_diag.json (needs payments_small complete)."""
    from csr.modules.adoption import brand_domains as BD
    from csr.modules.adoption import leak_diag as LD
    from csr.modules.adoption import payments as P
    from csr.modules.adoption.x5_guards import reg_guard

    reg_guard()
    cfg, s = _ctx()
    t0 = time.perf_counter()
    lo, hi = LD.day_range(cfg)
    P.check_coverage(PAY_DIR, lo, hi)
    sets = {k: BD.brand_set(k) for k in ("retail", "offers")}
    res = LD.run_diagnostic(s, cfg, PAY_DIR, sets, n_boot, log=typer.echo)
    res["brand_domains_sha256"] = BD.load()["sha256"]
    LD.write_json(DIAG_JSON, res)
    _stage("leak_diag", t0)
    typer.echo(f"written {DIAG_JSON}")


@app.command("decide")
def decide(reason_file: str = "") -> None:
    """Amendment 1, section 4: applies the registered rule to artifacts/x5/leak_diag.json (A1 RR of c24 >= 3 and lower bound >= 2 -> P_noretail) and writes primary_block.txt and
    docs/results/x5_leak_diagnostic.md. No leak_diag.json (the diagnostic failed): P stays primary, a dated entry goes under Deviations of the amendment."""
    from csr.modules.adoption import leak_diag as LD
    from csr.modules.adoption.x5_guards import reg_guard

    reg_guard()
    diag = json.loads(DIAG_JSON.read_text()) if DIAG_JSON.exists() else None
    why = Path(reason_file).read_text().strip() if reason_file and Path(reason_file).exists() else ""
    dec = LD.decide(diag, why)
    if not dec["computed"] and "diagnostic not computed (fallback of section 4)" not in AMENDMENT.read_text():  # the fallback is put on record in the amendment (dated entry under Deviations)
        with AMENDMENT.open("a") as f:
            f.write(f"\n- **{time.strftime('%d/%m/%Y')}, diagnostic not computed (fallback of section 4).** {dec['reason']}\n")
    LD.write_json(DIAG_JSON, {**(diag or {"computed": False}), "decision": dec})
    PRIMARY_TXT.write_text(dec["primary_block"] + "\n")
    DIAG_MD.parent.mkdir(parents=True, exist_ok=True)
    DIAG_MD.write_text(LD.render_md(diag, dec))
    typer.echo(json.dumps(dec))
    _stage("decide", time.perf_counter(), primary_block=dec["primary_block"])


@app.command("topk")
def topk() -> None:
    """The 20 most frequent brands among Small-user payments before the first train cutoff, for P and (without retail-catalogue brands) for P_noretail; each written once (sha256 recorded), never changed."""
    from csr.modules.adoption import brand_domains as BD
    from csr.modules.adoption import payments as P

    guarded()
    cfg, _ = _ctx()
    P.check_coverage(PAY_DIR)
    retail = BD.brand_set("retail")
    for path, excl, label in ((TOPK_JSON, (), "P"), (TOPK_NR_JSON, retail, "P_noretail")):
        tk = P.select_topk(PAY_DIR, cfg.win, exclude=excl)
        new = {"topk": tk, "sha256": hashlib.sha256(json.dumps(tk).encode()).hexdigest(),
               "rule": f"top {P.TOPK} non-null brand_id by row count among Small-user payments with ts < c(origin {P.TOPK_BEFORE_DAY}), ties by smaller id"
               + (", without the retail-catalogue brands (configs/x5/brand_domains.json, amendment 1)" if excl else "")}
        if excl:
            new["exclude_sha256"] = BD.load()["sha256"]["retail"]
        if path.exists():
            assert json.loads(path.read_text())["topk"] == tk, f"the top-brand list of {label} changed: payments_small differs from the one the list was computed on"
        else:
            path.write_text(json.dumps(new, indent=1))
        typer.echo(json.dumps({label: new}))


@app.command("features")
def features(split: str = "train", tier: str | None = None, block: str = "P") -> None:
    """Block P or P_noretail for the origins of a split: train -> S2 (default), val and test -> S3 (default). val needs the tags, test needs the committed val report; all need the committed diagnostic."""
    from csr.modules.adoption import payments as P
    from csr.modules.adoption.experiments.x5 import split_guard

    from csr.modules.adoption import brand_domains as BD

    assert block in ("P", "P_noretail"), block
    guarded()
    cfg, s = _ctx()
    if split in ("val", "test"):
        split_guard(split)
    origins = list(getattr(cfg.cal, split))
    tier = tier or ("S2" if split == "train" else "S3")
    t0 = time.perf_counter()
    P.check_coverage(PAY_DIR)
    nr = block == "P_noretail"
    r = P.run_pay_features(s, cfg, tier, origins, PAY_DIR, read_topk(block), log=typer.echo, variant=block, exclude=BD.brand_set("retail") if nr else (), exclude_sha=BD.load()["sha256"]["retail"] if nr else None)
    _stage(f"features_{split}_{tier}_{block}", t0, origins=origins, block=block)
    typer.echo(json.dumps(r))


@app.command("tune")
def tune(max_trials: int = 50, cap_h: float = 0.5, smoke: bool = False) -> None:
    """Optuna studies (outcome x {q5, q5p, q5pn}); trial 0 = the X4 tuned XGBoost Q5 configuration of the outcome."""
    from csr.modules.adoption.experiments import x4, x5

    x4.SMOKE = smoke
    guarded()
    cfg, s = _ctx()
    t0 = time.perf_counter()
    studies = [(o, fs) for o in x5.OUTCOMES for fs in ("q5", "q5p", "q5pn")]
    res = x5.tune_x5(s, cfg, studies, X5_PARAMS, max_trials, cap_h, "S2", X4_PARAMS, typer.echo)
    typer.echo(json.dumps({"gpu_hours_total": res["gpu_hours_total"], "n_done": {k: v["n_done"] for k, v in res["studies"].items()}}))
    _stage("tune", t0)


@app.command("run")
def run(seeds: str = "17,23,42", smoke: bool = False) -> None:
    """Final fits (seeds 17, 23, 42) of q5, q5p, q5pn and q2, boosters saved, S3 val scores."""
    from csr.modules.adoption.experiments import x4, x5

    x4.SMOKE = smoke
    guarded()
    cfg, s = _ctx()
    t0 = time.perf_counter()
    x5.run_x5(s, cfg, X5_PARAMS, X5_DIR, seeds=tuple(int(x) for x in seeds.split(",")), x4_params=X4_PARAMS, log=typer.echo)
    _stage("run", t0)


def _report(split: str, n_boot: int) -> None:
    from csr.modules.adoption.report_x5 import build, gate_ok, render

    if not gate_ok(GATE):
        typer.echo("no CI is reported: the GPU bootstrap gate has not passed")
        raise typer.Exit(3)
    primary = guarded()
    diag = json.loads(DIAG_JSON.read_text()).get("decision")
    t0 = time.perf_counter()
    res = build(X5_DIR, split, n_boot, primary=primary, diag=diag)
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
    guarded()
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
    for blk, path in (("P", TOPK_JSON), ("P_noretail", TOPK_NR_JSON)):
        if path.exists():
            read_topk(blk)
        else:
            problems.append(f"{path.relative_to(ROOT)} missing")
    try:
        from csr.modules.adoption.x5_guards import diag_guard

        diag_guard()
    except PermissionError as e:
        problems.append(str(e))
    if problems:
        typer.echo("PREFLIGHT FAILED: " + "; ".join(problems))
        raise typer.Exit(2)
    typer.echo("preflight ok")


if __name__ == "__main__":
    app()
