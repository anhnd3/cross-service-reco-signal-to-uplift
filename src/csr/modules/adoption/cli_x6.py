"""``python -m csr.modules.adoption.cli_x6 <command>``: X6 (long lookback, reviews, receipts, pseudo-sectors, source lattice). See docs/prereg/a1_x6_signal_ext.md.

A separate Typer app (not registered in ``csr.cli``). Commands run from the repository root. Every stage that builds a block, fits a model or produces a score or a metric needs the tag
``a1-x6-prereg``; val and test need it through ``split_guard`` (test also the committed val report); every receipts stage needs the committed leakage-diagnostic report (``diag_guard``).
Order: registry-check, coverage-check, index, e0a, features V / L, leak-diag, decide, features R / R_nocat, kmeans, features S, check-reuse, tune, run, lattice, report, test, test-lattice, e0b, test-report.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import typer

app = typer.Typer(add_completion=False, no_args_is_help=True)
ROOT = Path(__file__).resolve().parents[4]
X6_DIR = ROOT / "artifacts" / "x6"
X5_DIR = ROOT / "artifacts" / "x5"
DIAG_JSON = X6_DIR / "x6_leak_diag.json"
PRIMARY_TXT = X6_DIR / "primary_receipts_block.txt"
DIAG_MD = ROOT / "docs" / "results" / "x6_leak_diagnostic.md"
E0A_MD = ROOT / "docs" / "results" / "x6_e0a_audit.md"
PREREG = ROOT / "docs" / "prereg" / "a1_x6_signal_ext.md"
A1_CFG = ROOT / "configs" / "experiments" / "a1" / "e1_1_ladder.yaml"
X4_PARAMS = ROOT / "artifacts" / "x4" / "params" / "xgb.json"
X5_PARAMS = X5_DIR / "params" / "xgb_x5.json"
X6_PARAMS = X6_DIR / "params" / "xgb_x6.json"
REUSE_JSON = X6_DIR / "reuse_check.json"
GATE = ROOT / "artifacts" / "x4" / "gate_boot.json"
CORE_RUNS = ROOT / "configs" / "x6" / "core_runs.json"
GROUPS = {"e1": ("q2", "q2l", "q5l"), "ref": ("q5", "q5p"), "rcpt": ("q5pr", "q5prs"), "s": ("q5ps",), "top": ("top",)}


def _ctx():
    from csr.modules.adoption.config_a1 import a1_config
    from csr.modules.adoption.store import Store

    return a1_config(A1_CFG), Store(ROOT / "data" / "interim" / "tecd", ROOT / "data" / "processed" / "a1")


def _stage(name: str, t0: float, **extra) -> None:
    from csr.core.runs import peak_rss_gb
    from csr.modules.adoption.experiments.track_m import torch_info

    X6_DIR.mkdir(parents=True, exist_ok=True)
    (X6_DIR / f"stage_{name}.json").write_text(json.dumps({"stage": name, "wall_s": round(time.perf_counter() - t0, 1), "peak_rss_gb": peak_rss_gb(), "device": torch_info()["device"],
                                                           "time": time.strftime("%F %T"), **extra}, indent=1))


def _perf_opts(fast: bool, workers: int) -> None:
    """``--fast`` / ``--workers N`` set the environment switches of ``csr.modules.adoption.perf_xgb`` (also read by the worker processes). Nothing set = the old code path."""
    import os

    if fast:
        os.environ["CSR_XGB_FAST"] = "1"
    if workers:
        os.environ["CSR_XGB_WORKERS"] = str(workers)


def _perf_extra(timings=None, studies=None, keys=None) -> dict:
    """Stage-JSON block of the speed-up switches and the summed per-fit timing (data build / train / eval); empty on the default path."""
    from csr.modules.adoption import perf_xgb as PX

    if not (PX.timing_enabled() or PX.n_workers() > 1):
        return {}
    t = PX.summarize_studies(studies, keys) if studies is not None else PX.summarize(timings or [])
    return {"perf": {**PX.config_summary(), "timing_sum": t}}


FAST_OPT = typer.Option(False, "--fast", help="Fast XGBoost path (DMatrix cache, incremental inner-val margins, per-trial timing); sets CSR_XGB_FAST=1")
WORKERS_OPT = typer.Option(0, "--workers", help="Worker processes for independent studies / cells / lattice outcomes (2 or 3; 0 = CSR_XGB_WORKERS or sequential); sets CSR_XGB_WORKERS")


def _refuse(fn, *a, **k):
    try:
        return fn(*a, **k)
    except PermissionError as e:
        typer.echo(f"refused: {e}")
        raise typer.Exit(4) from e


def reg() -> None:
    from csr.modules.adoption.x6_guards import reg_guard

    _refuse(reg_guard)


def diag() -> str:
    from csr.modules.adoption.x6_guards import diag_guard

    return _refuse(diag_guard)


def split_g(split: str) -> None:
    from csr.modules.adoption.x6_guards import split_guard

    _refuse(split_guard, split)


def _cfgs() -> tuple[dict, dict]:
    from csr.modules.adoption import x6_blocks as B

    return json.loads(B.CAT_JSON.read_text()), json.loads(B.SETS_JSON.read_text())


def make_env(receipts: bool = False):
    from csr.modules.adoption import x6_blocks as B
    from csr.modules.adoption.x6_arms import Env
    from csr.modules.adoption.x6_guards import x5_primary

    cfg, store = _ctx()
    cat, sets = _cfgs()
    meta = B.check_clusters(B.CLUSTER_PQ, B.CLUSTER_JSON) if B.CLUSTER_JSON.exists() else None
    return Env(store, cfg, B.LSPEC, _refuse(x5_primary), diag() if receipts else "R", cat, sets, meta)


def reuse_on() -> bool:
    if not REUSE_JSON.exists():
        typer.echo("refused: artifacts/x6/reuse_check.json is missing (run check-reuse first)")
        raise typer.Exit(4)
    return bool(json.loads(REUSE_JSON.read_text())["pass"])


def arms_of(group: str) -> list[str]:
    from csr.modules.adoption.x6_arms import fspec

    names = list(GROUPS[group]) if group != "all" else [a for g in GROUPS.values() for a in g]
    if "q5" in names and reuse_on():  # reused arms are not fitted again
        names = [a for a in names if a not in ("q5", "q5p")]
    for a in names:
        sp = fspec(a)
        if sp.r:
            diag()
    return names


# ------------------------------------------------------------------------------------------------ checks and indexes
@app.command("registry-check")
def registry_check_cmd() -> None:
    """Stage x6_s0_registry_check: the Q5 columns of each target partition exactly into {act, tgt} and the source columns of the two other domains; storage hash 649ba0f353a1."""
    from csr.modules.adoption.x6_arms import registry_check

    reg()
    cfg, _ = _ctx()
    t0 = time.perf_counter()
    r = registry_check(cfg)
    X6_DIR.mkdir(parents=True, exist_ok=True)
    (X6_DIR / "registry_check.json").write_text(json.dumps(r, indent=1))
    typer.echo(json.dumps(r))
    _stage("registry_check", t0)


@app.command("coverage-check")
def coverage_check() -> None:
    """Hard coverage assertions before any block: L windows at the first train origin, V and receipts and payments day ranges for every origin; a failure stops the dependent stages."""
    from csr.core.features.base import Ctx
    from csr.core.time.windows import DAY_US
    from csr.modules.adoption import payments as P
    from csr.modules.adoption import x6_blocks as B
    from csr.modules.adoption import x6_data as D

    reg()
    cfg, store = _ctx()
    lay = D.real_layout()
    t0 = time.perf_counter()
    first = Ctx(min(cfg.cal.train), cfg.win)
    res = {"long_v1_first_origin": B.assert_long_coverage(lay, first, B.LSPEC)}
    origins = list(cfg.cal.train) + list(cfg.cal.val) + list(cfg.cal.test)
    lo = min(Ctx(o, cfg.win).bounds()[0] for o in origins) // DAY_US
    hi = (max(Ctx(o, cfg.win).bounds()[1] for o in origins) - 1) // DAY_US
    res["reviews_days"] = D.check_days(lay, "reviews", lo, hi)
    res["receipts_days"] = B.check_rcpt_days(lay.rcpt, lo, hi)
    res["payments"] = P.check_coverage(ROOT / "data" / "interim" / "payments_small", lo, hi)
    res["range"] = [int(lo), int(hi)]
    for o in origins:  # L windows at every origin: all day files exist
        B.assert_long_coverage(lay, Ctx(o, cfg.win), B.LSPEC)
    X6_DIR.mkdir(parents=True, exist_ok=True)
    (X6_DIR / "coverage_check.json").write_text(json.dumps(res, indent=1, default=str))
    typer.echo(json.dumps(res, default=str))
    _stage("coverage_check", t0)


@app.command("index")
def index(scope: str = "dev") -> None:
    """History indexes of E0: first_event_<domain>_<scope> (retail, marketplace, offers) and first_outcome_hist (history files only). Scope full reads Small days >= 1264: needs the test guard."""
    from csr.modules.adoption import x6_data as D

    split_g("test") if scope == "full" else reg()
    cfg, _ = _ctx()
    lay = D.real_layout()
    t0 = time.perf_counter()
    end = D.scope_end(scope, cfg.dev_end, cfg.t_end)
    for dom in D.INTERACTION:
        df = D.build_first_event_domain(lay, dom, end, scope)
        typer.echo(f"first_event_{dom}_{scope}: {df.height:,} users")
    if not D.index_path(lay.store, "first_outcome_hist").exists():
        typer.echo(f"first_outcome_hist: {D.build_first_outcome_hist(lay).height:,} rows")
    _stage(f"index_{scope}", t0)


@app.command("e0a")
def e0a() -> None:
    """E0a: label and cohort audit on the train (S2) and val (S3) sample tables; report docs/results/x6_e0a_audit.md (committed by the queue before any X6 model)."""
    from csr.modules.adoption import x6_audit as AU
    from csr.modules.adoption import x6_data as D

    reg()
    cfg, _ = _ctx()
    lay = D.real_layout()
    t0 = time.perf_counter()
    res = AU.run_e0(lay, cfg, {"train": ("S2", list(cfg.cal.train)), "val": ("S3", list(cfg.cal.val))}, "dev", X6_DIR / "flags")
    (X6_DIR / "e0a.json").write_text(json.dumps(res, indent=1, default=float))
    E0A_MD.parent.mkdir(parents=True, exist_ok=True)
    E0A_MD.write_text(AU.render_e0(res, "X6 E0a: label and cohort audit (train and val)", "Registered in `docs/prereg/a1_x6_signal_ext.md` section 5 (tag `a1-x6-prereg`). No model; train = S2 sample tables of "
                                   "the origins 1150 to 1220, val = S3 sample tables of 1235 to 1249; no test or gap origin."))
    _stage("e0a", t0)


@app.command("e0b")
def e0b(n_boot: int = 1000) -> None:
    """E0b (after the val report is committed): the E0 table for the test origins and the re-analysis of the saved core LightGBM predictions (descriptive; the test was read before)."""
    import polars as pl

    from csr.modules.adoption import x6_audit as AU
    from csr.modules.adoption import x6_data as D

    split_g("test")
    cfg, _ = _ctx()
    lay = D.real_layout()
    t0 = time.perf_counter()
    runs = AU.core_runs_cfg(CORE_RUNS)
    checked = {sp: AU.check_core_run(ROOT / "artifacts" / "runs" / v["run"], v["manifest_sha256"]) for sp, v in runs.items()}
    res = AU.run_e0(lay, cfg, {"test": ("S3", list(cfg.cal.test))}, "full", X6_DIR / "flags", with_burn_in=False)
    md = [AU.render_e0(res, "E0 table, test origins", "Labels of the existing S3 sample tables (descriptive, not new test evidence).")]
    out: dict = {"e0_test": res, "core_runs": checked, "reanalysis": {}}
    for sp, v in runs.items():
        preds = pl.read_parquet(ROOT / "artifacts" / "runs" / v["run"] / "preds.parquet", columns=["user_id", "target", "origin_day", "label_strict", "cohort", "model", "logit"])
        flags = {oid: pl.read_parquet(X6_DIR / "flags" / f"{sp}_{oid}.parquet") for oid in cfg.outcomes}
        ra = AU.reanalysis(preds.filter(pl.col("model").is_in([AU.Q2_MODEL, AU.Q5_MODEL])), flags, tuple(cfg.outcomes), n_boot)
        out["reanalysis"][sp] = ra
        md.append(AU.render_reanalysis(ra, sp, checked[sp]))
        del preds
    (X6_DIR / "e0b.json").write_text(json.dumps(out, indent=1, default=float))
    (X6_DIR / "e0b.md").write_text("\n".join(md))
    _stage("e0b", t0)


# ------------------------------------------------------------------------------------------------ blocks
@app.command("features")
def features(block: str = typer.Option(...), split: str = "train", tier: str | None = None) -> None:
    """Blocks V, L, R, R_nocat, S for the origins of a split (train -> S2, val and test -> S3). val and test need the split guard, receipts blocks the committed diagnostic, S the stored clusters."""
    from csr.modules.adoption import x6_blocks as B
    from csr.modules.adoption import x6_data as D

    assert block in ("V", "L", "R", "R_nocat", "S"), block
    if split in ("val", "test"):
        split_g(split)
    else:
        reg()
    if block in ("R", "R_nocat"):
        diag()
    cfg, store = _ctx()
    lay = D.real_layout()
    origins = list(getattr(cfg.cal, split))
    tier = tier or ("S2" if split == "train" else "S3")
    t0 = time.perf_counter()
    if block == "V":
        r = B.run_rev_features(lay, cfg, tier, origins, typer.echo)
    elif block == "L":
        r = B.run_long_features(lay, cfg, tier, origins, B.LSPEC, typer.echo)
    elif block == "S":
        import polars as pl

        meta = B.check_clusters(B.CLUSTER_PQ, B.CLUSTER_JSON)
        r = B.run_sec_features(store, cfg, tier, origins, ROOT / "data" / "interim" / "payments_small", pl.read_parquet(B.CLUSTER_PQ), meta, log=typer.echo)
    else:
        cat, sets = _cfgs()
        r = B.run_rcpt_features(lay, cfg, tier, origins, block == "R_nocat", cat, sets, log=typer.echo)
    _stage(f"features_{split}_{tier}_{block}", t0, origins=origins, block=block)
    typer.echo(json.dumps(r))


@app.command("kmeans")
def kmeans() -> None:
    """Spherical k-means (K = 32, seed 17) of the Full brands.pq embeddings on the GPU; the assignment is stored once with its sha256 and never recomputed."""
    from csr.modules.adoption import x6_blocks as B

    reg()
    t0 = time.perf_counter()
    meta = B.cluster_brands(B.FULL_BRANDS, B.CLUSTER_PQ, B.CLUSTER_JSON, "cuda")
    typer.echo(json.dumps({k: meta[k] for k in ("sha256", "k", "seed", "n_brands")}))
    _stage("kmeans", t0)


# ------------------------------------------------------------------------------------------------ receipts leakage diagnostic
@app.command("leak-diag")
def leak_diag(n_boot: int = 1000) -> None:
    """Section 7.1: receipts (retail- and marketplace-matched) and the descriptive reviews-at-retail-brands row at the train origins. Writes artifacts/x6/x6_leak_diag.json."""
    from csr.modules.adoption import brand_domains as BD
    from csr.modules.adoption import leak_diag as LD
    from csr.modules.adoption import x6_blocks as B
    from csr.modules.adoption import x6_data as D
    from csr.modules.adoption import x6_diag as XD

    reg()
    cfg, _ = _ctx()
    lay = D.real_layout()
    t0 = time.perf_counter()
    lo, hi = LD.day_range(cfg)
    B.check_rcpt_days(lay.rcpt, lo, hi)
    cat, sets = _cfgs()
    res = XD.run_diagnostic(lay, cfg, B.load_receipt_catalog(lay.small, cat, sets), BD.brand_set("retail"), n_boot, log=typer.echo)
    res["brand_domains_sha256"] = BD.load()["sha256"]
    LD.write_json(DIAG_JSON, res)
    _stage("leak_diag", t0)


@app.command("decide")
def decide(reason_file: str = "") -> None:
    """Section 7.1: applies the registered rule (A1 receipts RR(c24) >= 3 and lower bound >= 2 -> R_nocat) and writes primary_receipts_block.txt and docs/results/x6_leak_diagnostic.md. Fallback R
    (diagnostic not computed): a dated entry is appended under Deviations of the prereg."""
    from csr.modules.adoption import leak_diag as LD
    from csr.modules.adoption import x6_diag as XD

    reg()
    d = json.loads(DIAG_JSON.read_text()) if DIAG_JSON.exists() else None
    why = Path(reason_file).read_text().strip() if reason_file and Path(reason_file).exists() else ""
    dec = XD.decide(d, why)
    if not dec["computed"] and "diagnostic not computed (fallback of section 7.1)" not in PREREG.read_text():
        with PREREG.open("a") as f:
            f.write(f"\n- **{time.strftime('%d/%m/%Y')}, diagnostic not computed (fallback of section 7.1).** {dec['reason']}\n")
    LD.write_json(DIAG_JSON, {**(d or {"computed": False}), "decision": dec})
    PRIMARY_TXT.parent.mkdir(parents=True, exist_ok=True)
    PRIMARY_TXT.write_text(dec["primary_block"] + "\n")
    DIAG_MD.parent.mkdir(parents=True, exist_ok=True)
    DIAG_MD.write_text(XD.render_md(d, dec))
    typer.echo(json.dumps(dec))
    _stage("decide", time.perf_counter(), primary_block=dec["primary_block"])


# ------------------------------------------------------------------------------------------------ models
@app.command("check-reuse")
def check_reuse() -> None:
    """Section 10: the identity checks for reusing the X5 q5 and q5p (params, boosters, saved predictions). Writes artifacts/x6/reuse_check.json."""
    from csr.modules.adoption.experiments import x6
    from csr.modules.adoption.x6_guards import x5_primary

    split_g("val")
    env = make_env()
    t0 = time.perf_counter()
    r = x6.reuse_check(env, X5_DIR, X4_PARAMS, X5_PARAMS, REUSE_JSON, "S2", x5_primary(), log=typer.echo)
    typer.echo(json.dumps({"pass": r["pass"]}))
    _stage("check_reuse", t0, passed=r["pass"])


@app.command("tune")
def tune(group: str = "all", max_trials: int = 50, cap_h: float = 0.5, fast: bool = FAST_OPT, workers: int = WORKERS_OPT) -> None:
    """Optuna studies for the arms of a group (e1: q2, q2l, q5l; ref: q5, q5p only if the X5 reuse failed; rcpt: q5pr, q5prs; s: q5ps; top). Trial 0 as in section 10."""
    from csr.modules.adoption.experiments import x6
    from csr.modules.adoption.x6_guards import X5_BLOCKS, x5_primary

    split_g("val")
    _perf_opts(fast, workers)
    names = arms_of(group)
    env = make_env(receipts=any(a in ("q5pr", "q5prs", "top") for a in names))
    t0 = time.perf_counter()
    res = x6.tune_x6(env, [(o, a) for a in names for o in x6.OUTCOMES], X6_PARAMS, max_trials, cap_h, "S2", X4_PARAMS, X5_PARAMS, X5_BLOCKS[x5_primary()], log=typer.echo)
    typer.echo(json.dumps({"gpu_hours_total": res["gpu_hours_total"], "n_done": {k: v["n_done"] for k, v in res["studies"].items()}}))
    _stage(f"tune_{group}", t0, **_perf_extra(studies=res["studies"], keys=[f"{o}/{a}" for a in names for o in x6.OUTCOMES]))


@app.command("run")
def run(group: str = "all", seeds: str = "17,23,42", fast: bool = FAST_OPT, workers: int = WORKERS_OPT) -> None:
    """Final fits (seeds 17, 23, 42) of the arms of a group, boosters saved, S3 val scores."""
    from csr.modules.adoption.experiments import x6

    split_g("val")
    _perf_opts(fast, workers)
    names = arms_of(group)
    env = make_env(receipts=any(a in ("q5pr", "q5prs", "top") for a in names))
    t0 = time.perf_counter()
    rs = x6.run_x6(env, X6_PARAMS, X6_DIR, fsets=tuple(names), seeds=tuple(int(x) for x in seeds.split(",")), log=typer.echo)
    _stage(f"run_{group}", t0, **_perf_extra(timings=[r.get("timing") for r in rs]))


@app.command("lattice")
def lattice(fast: bool = FAST_OPT, workers: int = WORKERS_OPT) -> None:
    """E4: 32 subsets x 3 targets with the tuned configuration of the top arm (registry check first), boosters and val scores saved."""
    from csr.modules.adoption.experiments import x6

    split_g("val")
    if not (X6_DIR / "registry_check.json").exists():
        typer.echo("refused: artifacts/x6/registry_check.json is missing (the lattice needs the registry check)")
        raise typer.Exit(4)
    _perf_opts(fast, workers)
    env = make_env(receipts=True)
    t0 = time.perf_counter()
    rs = x6.run_lattice(env, X6_PARAMS, X6_DIR, log=typer.echo)
    _stage("lattice", t0, **_perf_extra(timings=[r.get("timing") for r in rs]))


def _costs() -> dict:
    from csr.modules.adoption.experiments.x6 import gpu_hours_spent

    return {"gpu_hours": gpu_hours_spent(X6_DIR, X6_PARAMS), "stages": {f.stem[6:]: json.loads(f.read_text()) for f in sorted(X6_DIR.glob("stage_*.json"))}}


def collect_coverage() -> dict:
    """Per-origin coverage files written by the block builds (rows and users per window), plus the thin receipt days inside each window."""
    from csr.core.time.windows import DAY_US
    from csr.modules.adoption import x6_blocks as B
    from csr.modules.adoption import x6_data as D
    from csr.modules.adoption.features import registry as R

    cfg, store = _ctx()
    lay = D.real_layout()
    reg_hash = R.storage_hash(cfg.vocab, cfg.win)
    out: dict = {}
    for ver in B.VERSIONS.values():
        rows = []
        for tier in ("S2", "S3"):
            for f in sorted((B.block_dir(store, tier, reg_hash, ver) / "coverage").glob("origin=*.json")):
                c = json.loads(f.read_text())
                if ver.startswith("rcpt"):
                    lo, hi = cfg.win.history_us(c["origin"])
                    c["thin_days"] = len(B.thin_days(lay.rcpt, lo // DAY_US, (hi - 1) // DAY_US))
                rows.append(c)
        out[ver] = sorted(rows, key=lambda c: c["origin"])
    return out


def _report(split: str, n_boot: int) -> None:
    from csr.modules.adoption import report_x6 as RP
    from csr.modules.adoption import x6_blocks as B

    if not RP.gate_ok(GATE):
        typer.echo("no CI is reported: the GPU bootstrap gate has not passed")
        raise typer.Exit(3)
    primary = diag()
    d = json.loads(DIAG_JSON.read_text()).get("decision")
    from csr.modules.adoption.x6_guards import X5_BLOCKS, x5_primary

    t0 = time.perf_counter()
    res = RP.build(X6_DIR, split, n_boot, 17, primary_rcpt=primary, diag=d, reuse=reuse_on(), x5_fs=X5_BLOCKS[x5_primary()], coverage=collect_coverage(),
                   cluster_info=B.check_clusters(B.CLUSTER_PQ, B.CLUSTER_JSON) if B.CLUSTER_JSON.exists() else None)
    (X6_DIR / f"summary_{split}.json").write_text(json.dumps(res, indent=1, default=float))
    val = json.loads((X6_DIR / "summary_val.json").read_text()) if split == "test" else None
    e0b_md = (X6_DIR / "e0b.md").read_text() if split == "test" and (X6_DIR / "e0b.md").exists() else None
    rep = ROOT / "docs" / "results" / f"x6_{split}_report.md"
    rep.write_text(RP.render(res, X6_DIR, val, e0b_md, _costs()))
    typer.echo(f"report: {rep}")
    _stage(f"report_{split}", t0)


@app.command("report")
def report(n_boot: int = 1000) -> None:
    """Val report docs/results/x6_val_report.md (needs the bootstrap gate of X4 and the committed diagnostic)."""
    split_g("val")
    _report("val", n_boot)


@app.command("test")
def test(group: str = "all") -> None:
    """Scores the S3 test rows once with the boosters that scored val. Refused unless the tag exists and the val report is committed."""
    from csr.modules.adoption.experiments import x6

    split_g("test")
    names = arms_of(group)
    env = make_env(receipts=any(a in ("q5pr", "q5prs", "top") for a in names))
    t0 = time.perf_counter()
    x6.run_test(env, X6_DIR, fsets=tuple(names), log=typer.echo)
    _stage(f"test_{group}", t0)


@app.command("test-lattice")
def test_lattice() -> None:
    from csr.modules.adoption.experiments import x6

    split_g("test")
    env = make_env(receipts=True)
    t0 = time.perf_counter()
    x6.run_lattice_test(env, X6_DIR, log=typer.echo)
    _stage("test_lattice", t0)


@app.command("test-report")
def test_report(n_boot: int = 1000) -> None:
    split_g("test")
    _report("test", n_boot)


@app.command("preflight")
def preflight(split: str = "val") -> None:
    """Cheap checks before a stage: tag, bootstrap gate, X4 and X5 parameters, receipts and payments day ranges, stored clusters. Exit 2 on a failure."""
    from csr.modules.adoption import payments as P
    from csr.modules.adoption import x6_blocks as B
    from csr.modules.adoption import x6_data as D
    from csr.modules.adoption.x6_guards import split_guard

    problems = []
    try:
        split_guard(split)
    except PermissionError as e:
        problems.append(str(e))
    if not GATE.exists() or not json.loads(GATE.read_text()).get("pass"):
        problems.append("artifacts/x4/gate_boot.json missing or not passed")
    for p in (X4_PARAMS, X5_PARAMS):
        if not p.exists():
            problems.append(f"{p.relative_to(ROOT)} missing")
    try:
        B.check_rcpt_days(D.real_layout().rcpt, 1089, 1291)
        P.check_coverage(ROOT / "data" / "interim" / "payments_small")
    except (FileNotFoundError, D.CoverageError) as e:
        problems.append(str(e))
    try:
        B.check_clusters(B.CLUSTER_PQ, B.CLUSTER_JSON)
    except (FileNotFoundError, AssertionError) as e:
        problems.append(str(e))
    if problems:
        typer.echo("PREFLIGHT FAILED: " + "; ".join(problems))
        raise typer.Exit(2)
    typer.echo("preflight ok")


if __name__ == "__main__":
    app()
