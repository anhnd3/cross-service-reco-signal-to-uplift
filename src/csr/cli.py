"""Command-line entry point: `uv run csr --help`."""

from __future__ import annotations

import json
import os
from pathlib import Path

import typer

app = typer.Typer(help="Cross-service recommendation research (Signal, Decide, Cause, Allocate).")
adoption = typer.Typer(help="Article 1: does cross-domain behaviour predict first adoption?")
app.add_typer(adoption, name="adoption")

from csr.modules.decision.cli import decision

app.add_typer(decision, name="decision")
replication = typer.Typer(help="E1.8: Zvuk -> MegaMarket replication of the signal question (val only before the pre-registration).")
app.add_typer(replication, name="replication")
ROOT = Path(__file__).resolve().parents[2]
# CSR_SMOKE=<dir>: preflight mode. Everything this CLI *writes* (runs, tuned params, summaries, reports, replication interim/processed)
# goes under <dir>; data already built (data/raw, data/processed/a1) is only read.
OUT = Path(os.environ["CSR_SMOKE"]).resolve() if os.environ.get("CSR_SMOKE") else ROOT


@app.command()
def info() -> None:
    """Print where the workspace, data and artifacts live."""
    for name in ("data/raw", "data/interim", "data/processed", "artifacts/runs"):
        path = ROOT / name
        typer.echo(f"{name:16s} {path}  exists={path.exists()}")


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
    typer.echo(
        f"{df.height} day files; day_ok all={df['day_ok'].all()}; manifest {ROOT / manifest}"
    )


@adoption.command("m1a-halfday")
def m1a_halfday(
    out: Path = Path("data/interim/m1a/halfday"),
    uhash_lt: int = typer.Option(100, help="keep users with uhash_v1 < N (S1 = 5, full = 100)"),
) -> None:
    """M1a: half-day aggregates for days < 1264 (resumable)."""
    from csr.modules.adoption.m1a import build_halfday

    typer.echo(
        f"wrote {build_halfday(TECD_ROOT, ROOT / out, uhash_lt)} new day files under {ROOT / out}"
    )


@adoption.command()
def m1a(
    halfday_dir: Path = Path("data/interim/m1a/halfday"),
    out_md: Path = Path("docs/dataset_cards/tecd_m1a_profile.md"),
    out_json: Path = Path("docs/dataset_cards/tecd_m1a_profile.json"),
) -> None:
    """M1a: G1a tables on the train and val origins (needs `adoption halfday` first)."""
    from csr.modules.adoption.m1a import profile_m1a

    res = profile_m1a(
        TECD_ROOT,
        ROOT / halfday_dir,
        ROOT / out_md,
        ROOT / out_json,
        ROOT / "data/interim/m1a/integrity.parquet",
    )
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
    (out / "tecd_m1b_drift_jitter.json").write_text(
        json.dumps({"drift": drift, "order_jitter": jit}, indent=1, default=str)
    )
    weekly.write_csv(out / "tecd_m1b_retail_view_weekly.csv")
    res = reprofile(
        TECD_ROOT, ROOT / halfday_dir, out / "tecd_m1b_profile.md", out / "tecd_m1b_profile.json"
    )
    typer.echo(json.dumps(res["gates"], indent=1))


# ---------------------------------------------------------------------------------------------
# M1c pipeline: download -> interim -> catalog -> halfday -> index -> samples -> features -> run
# ---------------------------------------------------------------------------------------------
STAGE_LOG = OUT / "artifacts" / "m1c" / "stages.jsonl"
A1_CFG = Path(
    os.environ.get("CSR_A1_CONFIG") or ROOT / "configs" / "experiments" / "a1" / "e1_1_ladder.yaml"
)  # CSR_A1_CONFIG: sensitivity configs


def _store():
    from csr.modules.adoption.store import Store

    return Store(ROOT / "data" / "interim" / "tecd", ROOT / "data" / "processed" / "a1")


def _splits(split: str, scope: str) -> tuple[str, ...]:
    """Refuse the locked test (and its full index) until the pre-registration is frozen (G3a)."""
    from csr.modules.adoption.index import prereg_frozen

    sp = tuple(s for s in split.split(",") if s)
    if ("test" in sp or "gap" in sp or scope == "full") and not prereg_frozen(ROOT):
        raise typer.BadParameter(
            "--split test/gap and --scope full need the frozen pre-registration (git tag a1-prereg)"
        )
    return sp


@adoption.command()
def download(day_lo: int = 1082, day_hi: int = 1308, verify: bool = True) -> None:
    """Fetch T-ECD Small day files (resumable) and verify sha256 against the manifest."""
    from huggingface_hub import snapshot_download

    from csr.core.runs import timed

    pats = [
        f"dataset/small/{d}/events/{x:05d}.pq"
        for d in ("retail", "marketplace", "offers")
        for x in range(day_lo, day_hi + 1)
    ]
    pats += [f"dataset/small/reviews/{x:05d}.pq" for x in range(day_lo, day_hi + 1)]
    pats += ["dataset/small/users.pq", "dataset/small/brands.pq"] + [
        f"dataset/small/{d}/items.pq" for d in ("retail", "marketplace", "offers")
    ]
    with timed("download", STAGE_LOG):
        snapshot_download(
            "t-tech/T-ECD",
            repo_type="dataset",
            allow_patterns=pats,
            local_dir=ROOT / "data" / "raw" / "tecd",
        )
    if verify:
        from csr.core.runs import file_sha256

        man = json.loads((ROOT / "configs/datasets/manifests/tecd_small_full.json").read_text())[
            "files"
        ]
        bad = [k for k, v in man.items() if file_sha256(TECD_ROOT / k) != v["sha256"]]
        typer.echo(f"verified {len(man)} files against the manifest; mismatches: {bad[:5]}")


@adoption.command()
def interim(day_lo: int = 1082, day_hi: int = 1308) -> None:
    """Raw daily files -> interim events (all users, sorted by uhash, user_id, ts)."""
    from csr.core.runs import timed
    from csr.modules.adoption.sources.tecd import write_interim
    from csr.modules.adoption.vocab import TECD

    with timed("interim", STAGE_LOG) as info:
        st = write_interim(TECD_ROOT, _store().interim, TECD, range(day_lo, day_hi + 1))
        info["files_written"], info["rows"] = len(st), sum(r["rows"] for r in st)
    typer.echo(f"wrote {info['files_written']} files, {info['rows']:,} rows")


@adoption.command()
def catalog() -> None:
    """Item catalogs without embeddings plus join checks (unique ids, unmatched share)."""
    from csr.core.runs import timed
    from csr.modules.adoption.sources.tecd import write_catalog

    s = _store()
    with timed("catalog", STAGE_LOG):
        rep = write_catalog(TECD_ROOT, s.catalog_dir, s.events_dir)
    (ROOT / "artifacts" / "m1c").mkdir(parents=True, exist_ok=True)
    (ROOT / "artifacts" / "m1c" / "catalog_checks.json").write_text(json.dumps(rep, indent=1))
    typer.echo(json.dumps(rep, indent=1))


@adoption.command()
def halfday(day_lo: int = 1082, day_hi: int = 1308) -> None:
    """Half-day aggregate and entity tables from the interim events (resumable)."""
    from csr.core.runs import timed
    from csr.modules.adoption.halfday import build_halfday
    from csr.modules.adoption.vocab import TECD

    with timed("halfday", STAGE_LOG) as info:
        info["files"] = build_halfday(_store(), range(day_lo, day_hi + 1), TECD.domains)
    typer.echo(f"wrote {info['files']} (domain, day) table pairs")


@adoption.command()
def index(
    scope: str = typer.Option(
        "dev", help="dev: outcome events of days < 1264; full: needs tag a1-prereg"
    ),
) -> None:
    """first_event and first_outcome indexes."""
    from csr.core.runs import timed
    from csr.modules.adoption.config_a1 import a1_config
    from csr.modules.adoption.index import build_first_event, build_first_outcome

    _splits("train,val", scope)
    cfg, s = a1_config(A1_CFG), _store()
    with timed(f"index_{scope}", STAGE_LOG) as info:
        if scope == "dev":
            info["first_event_users"] = build_first_event(s).height
        fo = build_first_outcome(
            s,
            {k: (o.domain, o.action) for k, o in cfg.outcomes.items()},
            scope,
            ROOT,
            end_day=cfg.scope_end(scope),
        )
        info["first_outcome_rows"] = fo.height
    typer.echo(json.dumps(info))


@adoption.command()
def samples(tier: str = "S1", scope: str = "dev", split: str = "train,val") -> None:
    """Eligible users, labels, embargo flag and cohorts per origin and outcome."""
    from csr.core.runs import timed
    from csr.modules.adoption.config_a1 import a1_config
    from csr.modules.adoption.pipeline import origins_for, run_samples

    sp = _splits(split, scope)
    cfg = a1_config(A1_CFG)
    with timed(f"samples_{tier}", STAGE_LOG) as info:
        st = run_samples(_store(), cfg, tier, origins_for(cfg, scope, sp), scope)
        info["rows"] = sum(r["eligible"] for r in st)
    for r in st:
        typer.echo(json.dumps(r))


@adoption.command()
def features(tier: str = "S1", scope: str = "dev", split: str = "train,val") -> None:
    """Feature blocks per origin (optimized path) for the samples of ``tier``."""
    from csr.core.runs import timed
    from csr.modules.adoption.config_a1 import a1_config
    from csr.modules.adoption.pipeline import origins_for, run_features

    sp = _splits(split, scope)
    cfg = a1_config(A1_CFG)
    with timed(f"features_{tier}", STAGE_LOG) as info:
        st = run_features(_store(), cfg, tier, origins_for(cfg, scope, sp))
        info["blocks"] = len(st)
    typer.echo(f"{len(st)} block files")


@adoption.command()
def composition(tier: str = "S3", split_day: int = 1196) -> None:
    """Eligible population by first appearance (old < split_day <= new) at every origin, test included. Reads no outcome."""
    from csr.modules.adoption.composition import composition as comp
    from csr.modules.adoption.config_a1 import a1_config

    cfg = a1_config(A1_CFG)
    df = comp(_store(), cfg, tier, list(cfg.cal.all), split_day)
    out = OUT / "artifacts" / "m2b"
    out.mkdir(parents=True, exist_ok=True)
    df.write_csv(out / f"composition_{tier}.csv")
    typer.echo(df.to_pandas().to_string(index=False) if hasattr(df, "to_pandas") else str(df))


@adoption.command()
def dedup(tier: str = "S1") -> None:
    """Derive the F_transition columns to drop (plan 18.5) from pooled train rows, write trans_drop.json."""
    from csr.modules.adoption.config_a1 import a1_config
    from csr.modules.adoption.features.dedup import RHO, derive_drop, write_drop
    from csr.modules.adoption.pipeline import load_arm

    cfg, s = a1_config(A1_CFG), _store()
    det, rows = {}, {}
    for oid in cfg.outcomes:
        _, x, cols = load_arm(
            s, cfg, tier, oid, list(cfg.cal.train), "q6_all_tab_trans", apply_drop=False
        )
        det[oid], rows[oid] = derive_drop(x, cols, RHO), len(x)
        typer.echo(f"{oid}: {len(x)} rows, drop {json.dumps(det[oid])}")
    write_drop(det, rows)


@adoption.command()
def tune(
    tune_tier: str = "S2",
    val_tier: str = "S3",
    outcomes: str = "A1,B1,B2",
    arms: str = "q1_act,q2_act_tgt,q3_act_tgt_ntv,q4_act_tgt_srcvol,q5_all_tab",
    n_trials: int = 50,
    neg_w: float = 0.1,
    seed: int = 17,
    out: Path = Path("artifacts/m2b/tuned_params.json"),
    model: str = typer.Option("lgbm", help="lgbm | catboost"),
    budget_min: float = typer.Option(
        0.0,
        help="catboost: wall budget of the whole stage; n_trials is derived once from a probe fit and is the same for every study",
    ),
) -> None:
    """Optuna TPE per (outcome, arm): train on inner-train of ``tune_tier`` (20% users, negatives kept with ``neg_w``),
    objective = macro AP on inner-val of ``val_tier`` (100% of users). Resumable: finished studies are skipped."""
    import time

    from csr.core.models.tuning import tune as run_tune
    from csr.core.runs import peak_rss_gb
    from csr.modules.adoption.config_a1 import a1_config
    from csr.modules.adoption.features.registry import applicable as R_applicable
    from csr.modules.adoption.features.registry import registry_hash
    from csr.modules.adoption.pipeline import load_arm

    cfg, st = a1_config(A1_CFG), _store()
    out = OUT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = json.loads(out.read_text()) if out.exists() else {"params": {}, "studies": {}}
    doc["meta"] = {
        "tune_tier": tune_tier,
        "val_tier": val_tier,
        "neg_w": neg_w,
        "seed": seed,
        "n_trials": n_trials,
        "inner_train": list(cfg.cal.inner_train),
        "inner_val": list(cfg.cal.inner_val),
        "calendar": cfg.cal.name,
        "registry_hash": registry_hash(cfg.vocab, cfg.win),
        "config_sha256": cfg.hash,
    }
    doc["meta"]["model"] = model
    n_studies = len(outcomes.split(",")) * len(arms.split(","))
    for oid in outcomes.split(","):
        for arm in arms.split(","):
            key = f"{oid}/{arm}"
            if key in doc["params"]:
                continue
            if not R_applicable(arm, cfg.outcomes[oid].domain):
                continue
            time.perf_counter()
            m_tr, x_tr, cols = load_arm(
                st, cfg, tune_tier, oid, list(cfg.cal.inner_train), arm, neg_w, seed
            )
            m_va, x_va, _ = load_arm(st, cfg, val_tier, oid, list(cfg.cal.inner_val), arm)
            if model == "catboost":
                from csr.core.models import cboost

                if budget_min and "n_trials_derived" not in doc["meta"]:
                    t0 = time.perf_counter()  # probe: one fit + staged scoring with the default parameters on this (largest-arm) study
                    cboost.fit_select(
                        x_tr,
                        m_tr["y_strict"].to_numpy(),
                        x_va,
                        m_va["y_strict"].to_numpy(),
                        m_va["origin"].to_numpy(),
                        seed,
                    )
                    t_trial = time.perf_counter() - t0
                    n_trials = max(10, min(50, int(budget_min * 60 * 0.85 / (n_studies * t_trial))))
                    doc["meta"].update(
                        {
                            "n_trials_derived": n_trials,
                            "probe_trial_s": round(t_trial, 1),
                            "budget_min": budget_min,
                        }
                    )
                n_trials = doc["meta"].get("n_trials_derived", n_trials)
                doc["meta"]["n_trials"] = n_trials
                r = cboost.tune(
                    x_tr,
                    m_tr["y_strict"].to_numpy(),
                    x_va,
                    m_va["y_strict"].to_numpy(),
                    m_va["origin"].to_numpy(),
                    n_trials,
                    seed,
                )
                doc["params"][key] = r["params"]
                doc["studies"][key] = {
                    k: r[k]
                    for k in ("best_round", "best_ap", "pilot_ap", "n_trials", "wall_s", "trials")
                } | {
                    "n_features": len(cols),
                    "train_rows": len(x_tr),
                    "val_rows": len(x_va),
                    "val_pos": int(m_va["y_strict"].sum()),
                    "peak_rss_gb": peak_rss_gb(),
                }
                out.write_text(json.dumps(doc, indent=1))
                typer.echo(
                    f"{key}: pilot {r['pilot_ap']:.4f} -> tuned {r['best_ap']:.4f} round {r['best_round']} ({r['wall_s']:.0f} s, {n_trials} trials)"
                )
                del x_tr, x_va
                continue
            res = run_tune(
                x_tr,
                m_tr["y_strict"].to_numpy(),
                x_va,
                m_va["y_strict"].to_numpy(),
                m_va["origin"].to_numpy(),
                n_trials,
                seed,
            )
            doc["params"][key] = {**res.params}
            doc["studies"][key] = {
                "best_round": res.best_round,
                "best_ap": res.best_ap,
                "pilot_ap": res.pilot_ap,
                "n_features": len(cols),
                "train_rows": len(x_tr),
                "val_rows": len(x_va),
                "val_pos": int(m_va["y_strict"].sum()),
                "wall_s": res.wall_s,
                "peak_rss_gb": peak_rss_gb(),
                "trials": res.trials,
            }
            out.write_text(json.dumps(doc, indent=1))
            typer.echo(
                f"{key}: pilot {res.pilot_ap:.4f} -> tuned {res.best_ap:.4f} round {res.best_round} ({res.wall_s:.0f} s)"
            )
            del x_tr, x_va


def _with_conclusion(name: str) -> str:
    """Hand-written conclusion (docs/results/<name>_conclusion.md) placed above the generated report; none in preflight mode."""
    f = ROOT / "docs" / "results" / f"{name}_conclusion.md"
    return f.read_text() if OUT == ROOT and f.exists() else ""


@adoption.command("e15-budget")
def e15_budget(
    tier_train: str = "S2",
    tier_eval: str = "S3",
    ns: str = "20,50,100",
    outcomes: str = "A1,B1,B2",
    n_boot: int = 1000,
    seed: int = 17,
    ref_run: str = "20261129-140148_a1-ladder-s3_96808d5",
    out: Path = Path("artifacts/m2b/e15_budget.json"),
    report: Path = Path("docs/results/e15_report.md"),
) -> None:
    """E1.5 matched event budget (val): last N target events vs N/2 target + N/2 source events, subpopulation with coverage."""
    from csr.modules.adoption.config_a1 import a1_config
    from csr.modules.adoption.experiments.e1_5_budget import render, run_budget

    cfg, s = a1_config(A1_CFG), _store()
    rr = ROOT / "artifacts" / "runs" / ref_run
    res = run_budget(s, cfg, tier_train, tier_eval, outcomes.split(","), tuple(int(x) for x in ns.split(",")), n_boot, seed, ref_run=rr if rr.exists() else None)
    (OUT / out).parent.mkdir(parents=True, exist_ok=True)
    (OUT / out).write_text(json.dumps(res, indent=1, default=float))
    (OUT / report).parent.mkdir(parents=True, exist_ok=True)
    (OUT / report).write_text(_with_conclusion("e15") + render(res))
    typer.echo(render(res))


def _tm_run(name: str, extra: dict, seed: int):
    from csr.core.runs import start_run
    from csr.modules.adoption.config_a1 import a1_config
    from csr.modules.adoption.experiments.track_m import torch_info
    from csr.modules.adoption.features.registry import registry_hash

    cfg = a1_config(A1_CFG)
    return start_run(
        OUT / "artifacts" / "runs", name, {**cfg.raw, "run": {**extra, "env": torch_info()}}, seed=seed,
        dataset_manifest=ROOT / "configs/datasets/manifests/tecd_small_full.json", registry_hash=registry_hash(cfg.vocab, cfg.win), repo_root=ROOT,
    )


TM_DIR = Path("artifacts/m2b/trackm")


@adoption.command("trackm-lgbm")
def trackm_lgbm(tier: str = "S2", outcomes: str = "A1,B1,B2", seed: int = 17, neg_w: float = 0.1,
                arms: str = "q2_act_tgt,q5_all_tab,q6_all_tab_trans", out: Path = TM_DIR, split: str = "val") -> None:
    """LightGBM Q2 / Q5 / Q6 (pilot protocol) on the rows that the GRU is scored on (val; ``--split test`` only after the tag): the reference of gate G2d."""
    from csr.core.runs import finish_run
    from csr.modules.adoption.config_a1 import a1_config
    from csr.modules.adoption.experiments import track_m
    from csr.modules.adoption.experiments.track_m import run_lgbm_arms

    track_m.EVAL_SPLIT = split

    cfg, s = a1_config(A1_CFG), _store()
    rd = _tm_run("a1-trackm-lgbm", {"tier": tier, "arms": arms, "neg_w": neg_w, "split": split}, seed)
    for oid in outcomes.split(","):
        r = run_lgbm_arms(s, cfg, tier, oid, tuple(arms.split(",")), seed, neg_w, OUT / out)
        (OUT / out / f"lgbm_{oid}_s{seed}.json").write_text(json.dumps(r, indent=1, default=float))
        typer.echo(f"{oid}: {r['ap_val']}")
    finish_run(rd)


@adoption.command("trackm-gru")
def trackm_gru(tier: str = "S2", outcomes: str = "A1,B1,B2", seeds: str = "17", variants: str = "gru,gru_tgt,gru_shuf",
               neg_w: float = 0.1, max_epochs: int = 12, out: Path = TM_DIR, params: Path | None = None,
               require_cuda: bool = False, split: str = "val") -> None:
    """GRU + head (val; ``--split test`` only after the tag, descriptive). Variants: gru (all domains), gru_tgt (E1.11 target domain only), gru_shuf (E1.6b shuffled order)."""
    from csr.core.models.gru import GRUParams
    from csr.core.runs import finish_run, record_stage
    from csr.modules.adoption.config_a1 import a1_config
    from csr.core.models import gru as G
    from csr.modules.adoption.experiments import track_m
    from csr.modules.adoption.experiments.track_m import SeqSource, load_params, run_gru

    track_m.EVAL_SPLIT = split
    if require_cuda:
        G.require_cuda()
    cfg, s = a1_config(A1_CFG), _store()
    src = SeqSource(s, cfg, tier)
    (OUT / out).mkdir(parents=True, exist_ok=True)
    for seed in (int(x) for x in seeds.split(",")):
        rd = _tm_run("a1-trackm-gru", {"tier": tier, "variants": variants, "neg_w": neg_w, "params_file": str(params) if params else None,
                                       "max_epochs": max_epochs, "split": split}, seed)
        for oid in outcomes.split(","):
            p = load_params(params, oid) if params else GRUParams(max_epochs=max_epochs)
            for v in variants.split(","):
                r = run_gru(s, cfg, tier, oid, seed, "target" if v == "gru_tgt" else "all", v == "gru_shuf", neg_w, p, src, OUT / out, v)
                (OUT / out / f"{v}_{oid}_s{seed}.json").write_text(json.dumps(r, indent=1, default=float))
                record_stage(rd, f"{v}_{oid}", r["fit_s"] + r["refit_s"], tier=tier)
                typer.echo(f"{oid} {v} seed {seed}: AP {r['ap_val']:.5f} epoch {r['best_epoch']} {r['gpu_hours']} GPU-h, {r['peak_gpu_gb']} GB")
        finish_run(rd)


@adoption.command("trackm-gru-tune")
def trackm_gru_tune(tier: str = "S2", outcomes: str = "A1,B1,B2", budget_h: float = 3.5, n_trials: int = 0, seed: int = 17, neg_w: float = 0.1,
                    out: Path = TM_DIR / "gru_tuned_params.json") -> None:
    """GRU tuning (plan 27.3): Optuna TPE per outcome, early stop on the inner-val macro AP, budget in GPU-hours, equal n_trials derived once from a probe."""
    from csr.core.models import gru as G
    from csr.core.runs import finish_run, record_stage
    from csr.modules.adoption.config_a1 import a1_config
    from csr.modules.adoption.experiments.track_m import SPACE, SeqSource, tune_gru

    G.require_cuda()  # no silent CPU fallback: hours of tuning on the CPU would be useless
    cfg, s = a1_config(A1_CFG), _store()
    rd = _tm_run("a1-trackm-gru-tune", {"tier": tier, "space": SPACE, "budget_gpu_h": budget_h, "n_trials_override": n_trials or None, "neg_w": neg_w}, seed)
    res = tune_gru(s, cfg, tier, outcomes.split(","), budget_h, seed, neg_w, n_trials or None, SeqSource(s, cfg, tier), typer.echo)
    for oid, st in res["studies"].items():
        for t in st["trials"]:
            record_stage(rd, f"tune_{oid}_t{t['n']}", t["gpu_hours"] * 3600, device=t["device"], ap=t["ap"])
    (OUT / out).parent.mkdir(parents=True, exist_ok=True)
    (OUT / out).write_text(json.dumps(res, indent=1, default=float))
    typer.echo(json.dumps({"n_trials": res["n_trials"], "gpu_hours_total": res["gpu_hours_total"], "params": res["params"]}, indent=1, default=float))
    finish_run(rd)


@adoption.command("trackm-hybrid")
def trackm_hybrid(tier: str = "S2", outcome: str = "A1", seed: int = 17, k_blocks: int = 3, n_boot: int = 1000, neg_w: float = 0.1,
                  out: Path = TM_DIR, params: Path | None = None, require_cuda: bool = False, split: str = "val") -> None:
    """E1.12 hybrid: Q6 + GRU representation, temporal cross-fitting vs in-sample control, late fusion weight chosen on val."""
    from csr.core.runs import finish_run
    from csr.modules.adoption.config_a1 import a1_config
    from csr.core.models import gru as G
    from csr.modules.adoption.experiments import track_m
    from csr.modules.adoption.experiments.track_m import SeqSource, load_params, run_hybrid

    track_m.EVAL_SPLIT = split
    if require_cuda:
        G.require_cuda()
    cfg, s = a1_config(A1_CFG), _store()
    rd = _tm_run("a1-trackm-hybrid", {"tier": tier, "k_blocks": k_blocks, "neg_w": neg_w, "params_file": str(params) if params else None, "split": split}, seed)
    r = run_hybrid(s, cfg, tier, outcome, seed, k_blocks, neg_w, n_boot, load_params(params, outcome) if params else None, SeqSource(s, cfg, tier), OUT / out)
    (OUT / out).mkdir(parents=True, exist_ok=True)
    (OUT / out / f"hybrid_{outcome}_s{seed}.json").write_text(json.dumps(r, indent=1, default=float))
    typer.echo(json.dumps({k: r[k] for k in ("ap", "hybrid_cf_vs_q6", "hybrid_in_vs_q6", "fusion_weight_gru")}, indent=1, default=float))
    finish_run(rd)


def _x1_split(split: str, out: Path, smoke: bool) -> None:
    """``--split test`` needs the frozen pre-registration, never writes into the val directory and is refused in smoke mode (the smoke never touches the test)."""
    if split not in ("val", "test"):
        raise typer.BadParameter("--split must be val or test")
    _splits(split, "full" if split == "test" else "dev")
    if split == "test" and smoke:
        raise typer.BadParameter("--smoke is val-only: the smoke never reads the test origins")
    if split == "test" and out == TM_DIR / "x1":
        raise typer.BadParameter("--split test needs its own --out (not the val directory), e.g. artifacts/m2b/trackm/x1_test")


@adoption.command("x1-tune")
def x1_tune(kind: str = "sasrec", tier: str = "S2", outcomes: str = "A1,B1,B2", variants: str = "all,target,shuffle", budget_h: float = 8.0,
            n_trials: int = 0, concurrent: bool = True, out: Path = TM_DIR / "x1_params_sasrec.json") -> None:
    """X1 tuning (prereg section 8): Optuna TPE per (outcome, variant) on the tier-S2 train rows, inner-val early stop, <= budget_h GPU-hours for the model."""
    from csr.core.models import gru as G
    from csr.core.runs import finish_run, record_stage
    from csr.modules.adoption.config_a1 import a1_config
    from csr.modules.adoption.experiments.x1 import SPACES, tune_seq

    G.require_cuda()
    cfg, s = a1_config(A1_CFG), _store()
    rd = _tm_run(f"a1-x1-tune-{kind}", {"tier": tier, "space": SPACES[kind], "budget_gpu_h": budget_h, "concurrent": concurrent, "variants": variants}, 17)
    studies = [(o, v) for o in outcomes.split(",") for v in variants.split(",")]
    res = tune_seq(s, cfg, kind, studies, budget_h, 17, n_trials or None, concurrent, tier, typer.echo, ckpt=(OUT / out).with_suffix(".partial.json"))  # restartable: finished studies are kept
    for key, st in res["studies"].items():
        for t in st["trials"]:
            record_stage(rd, f"tune_{key.replace('/', '_')}_t{t['n']}", t["gpu_hours"] * 3600, device=t["device"], ap=t["ap"], concurrent=concurrent)
    (OUT / out).parent.mkdir(parents=True, exist_ok=True)
    (OUT / out).write_text(json.dumps(res, indent=1, default=float))
    (OUT / out).with_suffix(".partial.json").unlink(missing_ok=True)
    typer.echo(json.dumps({"n_trials": res["n_trials"], "gpu_hours_total": res["gpu_hours_total"]}, indent=1, default=float))
    finish_run(rd)


@adoption.command("x1-run")
def x1_run(kind: str = "sasrec", tier_train: str = "S2", tier_eval: str = "S3", outcomes: str = "A1,B1,B2", variants: str = "all,target,shuffle", seeds: str = "17,23,42",
           params: Path | None = None, tag: str = "", concurrent: bool = False, out: Path = TM_DIR / "x1", split: str = "val", smoke: bool = False) -> None:
    """X1 fit on the S2 train rows (tuned parameters of ``x1-tune``), refit, score the S3 rows of ``split`` (val; ``--split test`` only after the val report, once, to another ``--out``)."""
    from csr.core.models import gru as G
    from csr.core.runs import finish_run, record_stage
    from csr.modules.adoption.config_a1 import a1_config
    from csr.modules.adoption.experiments import track_m, x1
    from csr.modules.adoption.experiments.x1 import SeqData, params_for, run_seq

    _x1_split(split, out, smoke)
    track_m.EVAL_SPLIT, x1.SMOKE = split, smoke
    G.require_cuda()
    cfg, s = a1_config(A1_CFG), _store()
    (OUT / out).mkdir(parents=True, exist_ok=True)
    for seed in (int(x) for x in seeds.split(",")):
        rd = _tm_run(f"a1-x1-{kind}", {"tier_train": tier_train, "tier_eval": tier_eval, "variants": variants, "params_file": str(params) if params else None, "concurrent": concurrent,
                                       "split": split, "smoke": smoke}, seed)
        for oid in outcomes.split(","):
            for v in variants.split(","):
                stem = f"{tag or kind}_{oid}_{v}_s{seed}"
                if not smoke and (OUT / out / f"{stem}.json").exists() and (OUT / out / f"preds_{stem}.parquet").exists():
                    typer.echo(f"{stem}: already done, skipped")  # a restarted stage resumes at the first unfinished cell
                    continue
                d = SeqData(s, cfg, oid, v, tier_train, tier_eval, 0.1, seed)
                r = run_seq(d, params_for(params, kind, oid, v), seed, OUT / out, tag or kind, concurrent)
                (OUT / out / f"{tag or kind}_{oid}_{v}_s{seed}.json").write_text(json.dumps(r, indent=1, default=float))
                record_stage(rd, f"{oid}_{v}", r["fit_s"] + r["refit_s"], ap=r["ap_val"], concurrent=concurrent)
                typer.echo(f"{kind} {oid} {v} seed {seed}: {'metrics hidden (smoke)' if smoke else f'AP {r['ap_val']:.5f}'} epoch {r['best_epoch']} {r['gpu_hours']} GPU-h, {r['peak_gpu_gb']} GB, score {r['score_s']} s")
                del d
        finish_run(rd)


@adoption.command("x1-tab-tune")
def x1_tab_tune(tier: str = "S2", outcomes: str = "A1,B1,B2", budget_h: float = 8.0, n_trials: int = 0, concurrent: bool = True,
                out: Path = TM_DIR / "x1_params_tabm.json") -> None:
    """TabM-mini on the Q6 features: Optuna TPE per outcome, same locked protocol as the sequence models."""
    from csr.core.models import gru as G
    from csr.core.runs import finish_run, record_stage
    from csr.modules.adoption.config_a1 import a1_config
    from csr.modules.adoption.experiments.x1 import tune_tab

    G.require_cuda()
    cfg, s = a1_config(A1_CFG), _store()
    rd = _tm_run("a1-x1-tune-tabm", {"tier": tier, "budget_gpu_h": budget_h, "concurrent": concurrent}, 17)
    res = tune_tab(s, cfg, outcomes.split(","), budget_h, 17, n_trials or None, concurrent, tier, typer.echo, ckpt=(OUT / out).with_suffix(".partial.json"))
    for key, st in res["studies"].items():
        for t in st["trials"]:
            record_stage(rd, f"tune_{key.replace('/', '_')}_t{t['n']}", t["gpu_hours"] * 3600, device=t["device"], ap=t["ap"], concurrent=concurrent)
    (OUT / out).parent.mkdir(parents=True, exist_ok=True)
    (OUT / out).write_text(json.dumps(res, indent=1, default=float))
    (OUT / out).with_suffix(".partial.json").unlink(missing_ok=True)
    typer.echo(json.dumps({"n_trials": res["n_trials"], "gpu_hours_total": res["gpu_hours_total"]}, indent=1, default=float))
    finish_run(rd)


@adoption.command("x1-tab-run")
def x1_tab_run(tier_train: str = "S2", tier_eval: str = "S3", outcomes: str = "A1,B1,B2", seeds: str = "17,23,42", params: Path | None = None,
               concurrent: bool = False, out: Path = TM_DIR / "x1", split: str = "val", smoke: bool = False) -> None:
    """TabM-mini: fit on the S2 train rows, refit, score the S3 rows of ``split`` (val; ``--split test`` only after the val report, once, to another ``--out``)."""
    from csr.core.models import gru as G
    from csr.core.runs import finish_run, record_stage
    from csr.modules.adoption.config_a1 import a1_config
    from csr.modules.adoption.experiments import track_m, x1
    from csr.modules.adoption.experiments.x1 import TabData, run_tab, tab_params_for

    _x1_split(split, out, smoke)
    track_m.EVAL_SPLIT, x1.SMOKE = split, smoke
    G.require_cuda()
    cfg, s = a1_config(A1_CFG), _store()
    (OUT / out).mkdir(parents=True, exist_ok=True)
    for seed in (int(x) for x in seeds.split(",")):
        rd = _tm_run("a1-x1-tabm", {"tier_train": tier_train, "tier_eval": tier_eval, "params_file": str(params) if params else None, "concurrent": concurrent, "split": split,
                                    "smoke": smoke}, seed)
        for oid in outcomes.split(","):
            if not smoke and (OUT / out / f"tabm_{oid}_all_s{seed}.json").exists() and (OUT / out / f"preds_tabm_{oid}_all_s{seed}.parquet").exists():
                typer.echo(f"tabm {oid} seed {seed}: already done, skipped")
                continue
            d = TabData(s, cfg, oid, tier_train, tier_eval, 0.1, seed)
            r = run_tab(d, tab_params_for(params, oid), seed, OUT / out, "tabm", concurrent)
            (OUT / out / f"tabm_{oid}_all_s{seed}.json").write_text(json.dumps(r, indent=1, default=float))
            record_stage(rd, f"{oid}", r["fit_s"] + r["refit_s"], ap=r["ap_val"], concurrent=concurrent)
            typer.echo(f"tabm {oid} seed {seed}: {'metrics hidden (smoke)' if smoke else f'AP {r['ap_val']:.5f}'} epoch {r['best_epoch']} {r['gpu_hours']} GPU-h, {r['peak_gpu_gb']} GB, score {r['score_s']} s")
            del d
        finish_run(rd)


@adoption.command("x1-hybrid")
def x1_hybrid(kind: str = "sasrec", tier_train: str = "S2", tier_eval: str = "S3", outcome: str = "A1", seed: int = 17, params: Path | None = None, tag: str = "",
              lgbm_params: Path | None = None, concurrent: bool = False, out: Path = TM_DIR / "x1") -> None:
    """X1 arm 3: LightGBM Q6 + sequence representation (cross-fitted, in-sample control, late fusion with the weight from inner-val), trained on S2, scored on S3."""
    from csr.core.models import gru as G
    from csr.core.runs import finish_run
    from csr.modules.adoption.config_a1 import a1_config
    from csr.modules.adoption.experiments.x1 import params_for, run_hybrid_x1

    G.require_cuda()
    cfg, s = a1_config(A1_CFG), _store()
    rd = _tm_run(f"a1-x1-hybrid-{kind}", {"tier_train": tier_train, "tier_eval": tier_eval, "params_file": str(params) if params else None, "concurrent": concurrent}, seed)
    r = run_hybrid_x1(s, cfg, kind, params_for(params, kind, outcome, "all"), outcome, seed, 3, 0.1, tier_train, tier_eval, OUT / out, tag or f"hybrid_{kind}", concurrent,
                       (json.loads(lgbm_params.read_text())["params"].get(f"{outcome}/q6_all_tab_trans") if lgbm_params else None))  # no tuned Q6 entry -> pilot, like the ladder
    (OUT / out).mkdir(parents=True, exist_ok=True)
    (OUT / out / f"{tag or 'hybrid_' + kind}_{outcome}_s{seed}.json").write_text(json.dumps(r, indent=1, default=float))
    typer.echo(json.dumps({k: r[k] for k in ("ap", "fusion_weight_seq", "gpu_hours")}, indent=1, default=float))
    finish_run(rd)


@adoption.command("x1-hybrid-xgb")
def x1_hybrid_xgb(tier_train: str = "S2", tier_eval: str = "S3", outcome: str = "A1", seed: int = 17, params: Path | None = None, tag: str = "hybrid_sasrec",
                  xgb_params: Path = Path("artifacts/x4/params/xgb.json"), ref_preds: Path | None = None, concurrent: bool = False, out: Path = TM_DIR / "x1",
                  split: str = "val", smoke: bool = False) -> None:
    """X1 arm 3 on the GPU (deviation of 05/12/2026): XGBoost-GPU Q6 and Q6 + SASRec representation (cross-fitted, in-sample control) and the late fusion of the SASRec score
    with LightGBM Q6 of ``--ref-preds`` (the main run of the split), trained on S2, scored on the S3 rows of ``split``."""
    from csr.core.models import gru as G
    from csr.core.runs import finish_run
    from csr.modules.adoption.config_a1 import a1_config
    from csr.modules.adoption.experiments import track_m, x1
    from csr.modules.adoption.experiments.x1 import params_for, run_hybrid_xgb, xgb_hybrid_params

    _x1_split(split, out, smoke)
    track_m.EVAL_SPLIT, x1.SMOKE = split, smoke
    G.require_cuda()
    cfg, s = a1_config(A1_CFG), _store()
    rd = _tm_run("a1-x1-hybrid-xgb", {"tier_train": tier_train, "tier_eval": tier_eval, "params_file": str(params) if params else None, "xgb_params": str(xgb_params),
                                      "ref_preds": str(ref_preds) if ref_preds else None, "concurrent": concurrent, "split": split, "smoke": smoke}, seed)
    stem = f"{tag}_{outcome}_s{seed}"
    if not smoke and (OUT / out / f"{stem}.json").exists() and (OUT / out / f"preds_{stem}.parquet").exists():
        typer.echo(f"{stem}: already done, skipped")
        return
    r = run_hybrid_xgb(s, cfg, params_for(params, "sasrec", outcome, "all"), xgb_hybrid_params(OUT / xgb_params, outcome), outcome, seed, 3, 0.1, tier_train, tier_eval, OUT / out, tag,
                       concurrent, (OUT / ref_preds) if ref_preds else None)
    (OUT / out).mkdir(parents=True, exist_ok=True)
    (OUT / out / f"{tag}_{outcome}_s{seed}.json").write_text(json.dumps(r, indent=1, default=float))
    typer.echo("hybrid done: " + ("metrics hidden (smoke)" if smoke else json.dumps({k: r[k] for k in ("ap", "fusion_weight_seq", "gpu_hours")}, default=float)))
    finish_run(rd)


@adoption.command("x2")
def x2(split: str = "val", outcomes: str = "A1,B1,B2", n_boot: int = 200, params: Path = Path("artifacts/m2b/tuned_params.json"), main_preds: Path | None = None,
       report: Path | None = None, seed: int = 17, tier_train: str = "S2", tier_eval: str = "S3") -> None:
    """X2 (descriptive): grouped permutation importance, TreeSHAP by group, bridge table, re-ranking and recency of Q5 vs Q2; CPU. ``--split test`` only after the tag."""
    from csr.modules.adoption.config_a1 import a1_config
    from csr.modules.adoption.experiments.x2 import run_x2
    from csr.modules.adoption.report_test import find_run
    from csr.modules.adoption.report_x2 import render

    _splits(split, "dev")
    cfg, s = a1_config(A1_CFG), _store()
    tuned = json.loads((OUT / params).read_text())["params"]
    if main_preds is None:
        main_preds = (find_run(OUT, "lgbm", "q5_all_tab") / "preds.parquet") if split == "test" else Path("artifacts/runs/20261129-140148_a1-ladder-s3_96808d5/preds.parquet")
    res = {}
    for oid in outcomes.split(","):
        res[oid] = run_x2(s, cfg, oid, split, tuned.get(f"{oid}/q5_all_tab"), OUT / main_preds if not main_preds.is_absolute() else main_preds, seed, 0.1, n_boot, log=typer.echo, tier_train=tier_train, tier_eval=tier_eval)
    (OUT / "artifacts" / "m2b" / f"x2_{split}.json").write_text(json.dumps(res, indent=1, default=float))
    rp = report or Path(f"docs/results/x2_{split}_report.md")
    (OUT / rp).parent.mkdir(parents=True, exist_ok=True)
    (OUT / rp).write_text(render(res, split))
    typer.echo(f"report: {rp}")


@adoption.command("e17-report")
def e17_report(split: str = "val", report: Path = Path("docs/results/e17_report.md")) -> None:
    """E1.7 table: Q2 -> Q5 under the sensitivity calendars, E-retro and the refit with val (reads the runs; nothing is recomputed)."""
    from csr.modules.adoption.report_e17 import build, render

    res = build(OUT, split)
    (OUT / report).parent.mkdir(parents=True, exist_ok=True)
    txt = render(res)
    (OUT / report).write_text(txt)
    (OUT / "artifacts" / "m2b" / f"e17_summary_{split}.json").write_text(json.dumps(res, indent=1, default=float))
    typer.echo(txt)


@adoption.command("x1-report")
def x1_report(outcomes: str = "A1,B1,B2", seed: int = 17, seeds: str = "17,23,42", n_boot: int = 1000, d: Path | None = None, main_preds: Path | None = None,
              report: Path | None = None, split: str = "val", engine: str = "gpu") -> None:
    """X1 table of ``split``: arms vs LightGBM Q6 of the main S3 run of the split (hybrid vs XGBoost-GPU Q6), Holm, naive cohort, E1.11, calibration, cost. GPU bootstrap."""
    from csr.modules.adoption.report_x1 import MAIN_TEST, MAIN_VAL, build, render

    _x1_split(split, TM_DIR / "x1_test" if split == "test" else TM_DIR / "x1", False)
    d = d or (TM_DIR / ("x1_test" if split == "test" else "x1"))
    main_preds = main_preds or Path(MAIN_TEST if split == "test" else MAIN_VAL)
    report = report or Path(f"docs/results/x1_{split}_report.md")
    res = build(OUT / d, OUT / main_preds, outcomes.split(","), seed, n_boot, [int(x) for x in seeds.split(",")], split, engine)
    (OUT / d / f"x1_summary_s{seed}.json").write_text(json.dumps(res, indent=1, default=float))
    (OUT / report).parent.mkdir(parents=True, exist_ok=True)
    txt = render(res)
    (OUT / report).write_text(txt)
    typer.echo(txt)


@adoption.command("trackm-report")
def trackm_report(outcomes: str = "A1,B1,B2", seed: int = 17, n_boot: int = 1000, d: Path = TM_DIR,
                  report: Path = Path("docs/results/trackm_report.md"), split: str = "val") -> None:
    """Track M Tier 1 table (val) and gate G2d."""
    from csr.modules.adoption.report_trackm import build, collect_gpu, render, seed_ap

    res = build(OUT / d, outcomes.split(","), seed, n_boot, split)
    res_seed = seed_ap(OUT / d, outcomes.split(","))
    (OUT / d / f"trackm_summary_s{seed}.json").write_text(json.dumps(res, indent=1, default=float))
    res["seed_ap"] = res_seed
    (OUT / report).parent.mkdir(parents=True, exist_ok=True)
    txt = _with_conclusion(report.stem.removesuffix("_report")) + render(res, [g for g in collect_gpu(OUT / d) if g["seed"] == seed])
    (OUT / report).write_text(txt)
    typer.echo(txt)


@adoption.command("test-report")
def test_report(out: Path = Path("docs/results/test_report.md"), main_run: str = "", catboost_run: str = "", transfer_run: str = "",
                seed: int = 17) -> None:
    """Report of the locked test of the core (needs the runs made with --split test after the tag)."""
    from csr.modules.adoption.report_test import build, find_run, render

    pick = lambda name, model, arm: (ROOT / "artifacts" / "runs" / name) if name else find_run(OUT, model, arm, "S3", seed)
    main, cb, tr = pick(main_run, "lgbm", "q6_all_tab_trans"), pick(catboost_run, "catboost", "q5_all_tab"), pick(transfer_run, "lgbm", "t_add_retail")
    if main is None:
        raise typer.BadParameter("no run made with --split test found for the main ladder")
    res = build(OUT, main, cb, tr)
    (OUT / "artifacts" / "m2b").mkdir(parents=True, exist_ok=True)
    (OUT / "artifacts" / "m2b" / "test_summary.json").write_text(json.dumps(res, indent=1, default=float))
    (OUT / out).parent.mkdir(parents=True, exist_ok=True)
    (OUT / out).write_text(_with_conclusion("test") + render(res))
    typer.echo(render(res))


@adoption.command("naive-comparator")
def naive_comparator(
    run: str = "20261129-140148_a1-ladder-s3_96808d5",
    n_boot: int = 1000,
    out: Path = Path("artifacts/m2b/naive_comparator.json"),
) -> None:
    """Plan 25.2.4: Q4 -> Q5 and Q3 -> Q5 inside the naive cohort of T-ECD (val), AP / random AP and AUC; descriptive."""
    from csr.modules.adoption.report_naive import cohort_comparator, md_table

    d = ROOT / "artifacts" / "runs" / run
    res = {c or "all": cohort_comparator(d, c, n_boot) for c in ("naive", None)}
    (OUT / out).parent.mkdir(parents=True, exist_ok=True)
    (OUT / out).write_text(json.dumps(res, indent=1, default=float))
    for k, v in res.items():
        typer.echo(f"## cohort: {k}\n{md_table(v)}\n")


@adoption.command("m2b-report")
def m2b_report(
    tests: str = "",
    out: Path = Path("docs/results/m2b_report.md"),
    tier: str = "S3",
    w_tier: str = "S2",
) -> None:
    """Stages 1-3, 6: calibration, ladder classification, seeds, diagnostics -> artifacts/m2b/m2b_summary.json and the M2b report body."""
    from csr.modules.adoption.report_m2b import build_summary, render

    summ = build_summary(OUT, tests, tier, w_tier)
    (OUT / "artifacts" / "m2b").mkdir(parents=True, exist_ok=True)
    (OUT / "artifacts" / "m2b" / "m2b_summary.json").write_text(
        json.dumps(summ, indent=1, default=float)
    )
    body = OUT / out
    body.parent.mkdir(parents=True, exist_ok=True)
    body.write_text(_with_conclusion("m2b") + render(summ))
    typer.echo(f"wrote {body}")


@adoption.command("m2c-report")
def m2c_report(
    delta_min: float = 0.064,
    n_boot: int = 1000,
    out: Path = Path("docs/results/m2c_report.md"),
    tier: str = "S3",
) -> None:
    """LR / CatBoost vs LightGBM (G2c) and the transfer matrix -> artifacts/m2b/m2c_summary.json and the M2c report body."""
    from csr.modules.adoption.report_m2c import compare, render, transfer

    cmpd, tr = compare(OUT, delta_min, n_boot, tier=tier), transfer(OUT, tier)
    (OUT / "artifacts" / "m2b").mkdir(parents=True, exist_ok=True)
    (OUT / "artifacts" / "m2b" / "m2c_summary.json").write_text(json.dumps({"compare": cmpd, "transfer": tr}, indent=1, default=float))
    body = OUT / out
    body.parent.mkdir(parents=True, exist_ok=True)
    body.write_text(_with_conclusion("m2c") + render(cmpd, tr))
    typer.echo(f"wrote {body}")


@adoption.command()
def run(
    tier: str = "S1",
    outcomes: str = "A1,B1,B2",
    arms: str = "q1_act,q2_act_tgt,q3_act_tgt_ntv,q4_act_tgt_srcvol,q5_all_tab,q6_all_tab_trans,q7_all_tab_emb",  # see e1_1_ladder.yaml
    split: str = "val",
    n_boot: int = 200,
    neg_w: float = 1.0,
    seed: int = 17,
    params: Path | None = typer.Option(
        None, help="tuned parameters written by `adoption tune`; default = pilot parameters"
    ),
    model: str = typer.Option("lgbm", help="lgbm | lr | catboost"),
    strata: bool = typer.Option(True, help="activity-decile and source-history strata in the bootstrap"),
    new_user_day: int = typer.Option(0, help="amendment A2: also report strata old/new users by first_ts < / >= this day (1196); 0 = off"),
    refit_val: bool = typer.Option(False, help="E1.7 sensitivity: same params and rounds, refit on the train and the val origins"),
) -> None:
    """Ladder (Q0 + LightGBM arms) on ``split`` and the export of its scores."""
    import time

    from csr.core.runs import file_sha256, finish_run, record_stage, start_run, write_metrics
    from csr.modules.adoption.config_a1 import a1_config
    from csr.modules.adoption.experiments.e1_1_ladder import run_ladder
    from csr.modules.adoption.export import make_preds, value_ref, write_export
    from csr.modules.adoption.features.registry import registry_hash

    sp = _splits(split, "dev")
    cfg, s = a1_config(A1_CFG), _store()
    tuned = json.loads(params.read_text())["params"] if params else None
    run_dir = start_run(
        OUT / "artifacts" / "runs",
        f"a1-ladder-{tier.lower()}" if model == "lgbm" else f"a1-{model}-{tier.lower()}",
        {
            **cfg.raw,
            "run": {
                "model": model,
                "tier": tier,
                "arms": arms,
                "split": split,
                "neg_w": neg_w,
                "params": str(params) if params else None,
                "params_sha256": file_sha256(params) if params else None,
                "refit_val": refit_val,
            },
        },
        seed=seed,
        dataset_manifest=ROOT / "configs/datasets/manifests/tecd_small_full.json",
        registry_hash=registry_hash(cfg.vocab, cfg.win),
        repo_root=ROOT,
    )
    import polars as pl

    users = pl.read_parquet(TECD_ROOT / "users.pq").select(
        pl.col("user_id").cast(pl.Int64), "region", "socdem_cluster"
    )
    t0 = time.perf_counter()
    res = run_ladder(
        s,
        cfg,
        tier,
        outcomes.split(","),
        arms.split(","),
        sp[0],
        seed,
        neg_w,
        n_boot,
        tuned,
        users=users,
        model=model,
        strata=strata,
        new_user_day=new_user_day or None,
        refit_val=refit_val,
    )
    record_stage(run_dir, "ladder", time.perf_counter() - t0, tier=tier)
    scored = res.pop("_scored")
    t0 = time.perf_counter()
    write_export(
        run_dir, make_preds(scored, cfg, arms.split(","), seed, neg_w, model), value_ref(s, cfg)
    )
    record_stage(run_dir, "export", time.perf_counter() - t0)
    write_metrics(run_dir, res)
    finish_run(run_dir)
    typer.echo(f"run: {run_dir}")


@adoption.command()
def audit(tier: str = "S1", outcome: str = "A1", origin: int = 1220) -> None:
    """Algebraic redundancy audit (plan 5.2) of the largest arm and the exact volume identity."""
    import polars as pl

    from csr.core.runs import timed
    from csr.modules.adoption.audit import redundancy_audit, volume_identity
    from csr.modules.adoption.config_a1 import a1_config
    from csr.modules.adoption.pipeline import feature_path, load_arm

    cfg, s = a1_config(A1_CFG), _store()
    with timed(f"audit_{tier}", STAGE_LOG):
        _, x, cols = load_arm(s, cfg, tier, outcome, list(cfg.cal.train), "q6_all_tab_trans")
        rep = redundancy_audit(x, cols)
        frames = {
            b: pl.read_parquet(
                feature_path(s, tier, cfg, b, origin, None if b == "act" else outcome) / "*.pq"
            )
            for b in ("act", "tgt", "srcvol")
        }
        rep["volume_identity_max_abs_violation"] = volume_identity(
            frames, cfg.win.feature_days, cfg.vocab.domains, cfg.outcomes[outcome].domain
        )
    rep.update({"tier": tier, "outcome": outcome, "arm": "q6_all_tab_trans", "rows": len(x)})
    out = ROOT / "artifacts" / "m1c" / f"audit_{tier}_{outcome}.json"
    out.write_text(json.dumps(rep, indent=1))
    typer.echo(json.dumps(rep, indent=1))


def _dir_gb(p: Path) -> float:
    return (
        round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e9, 2)
        if p.exists()
        else 0.0
    )


@adoption.command()
def report(out: Path = Path("docs/pipeline/m1c_resources.md")) -> None:
    """Resource table of the pipeline stages (wall time, peak RSS, disk) and the S3 extrapolation."""
    recs: dict[str, dict] = {}
    for line in (STAGE_LOG).read_text().splitlines():
        r = json.loads(line)
        recs[r["stage"]] = r  # last record per stage
    runs: dict[str, dict] = {}
    for d in sorted((ROOT / "artifacts" / "runs").glob("*a1-ladder-*")):
        m = json.loads((d / "manifest.json").read_text())
        if "stages" in m and "ladder" in m["stages"]:
            runs[m["stages"]["ladder"].get("tier", d.name)] = {"run": d.name, **m}
    s = _store()
    lines = [
        "# M1c resource report (generated by `csr adoption report`)",
        "",
        "Each stage is its own process, so peak RSS is a clean per-stage number (`ru_maxrss`, whole process).",
        "",
        "| stage | wall s | peak RSS GB | detail |",
        "|---|---|---|---|",
    ]
    for k, r in recs.items():
        det = {kk: v for kk, v in r.items() if kk not in ("stage", "wall_s", "peak_rss_gb", "utc")}
        lines.append(f"| {k} | {r['wall_s']} | {r['peak_rss_gb']} | {json.dumps(det)} |")
    for t, m in runs.items():
        lad, exp = m["stages"]["ladder"], m["stages"].get("export", {"wall_s": 0})
        lines.append(
            f"| run_{t} (ladder + export, {m['run']}) | {lad['wall_s'] + exp['wall_s']:.1f} | {m['peak_rss_gb']} | seed {m['seed']} |"
        )
    lines += ["", "## Disk", "", "| path | GB |", "|---|---|"]
    for name, p in (
        ("interim events", s.events_dir),
        ("half-day", s.hd_dir),
        ("half-day entity", s.ent_dir),
        ("index", s.index_dir),
        ("S1 samples + features", s.tier_dir("S1")),
        ("S2 samples + features", s.tier_dir("S2")),
        ("S3 samples + features", s.tier_dir("S3")),
    ):
        lines.append(f"| {name} | {_dir_gb(p)} |")
    lines += [
        "",
        "## Peak RSS by tier (GB)",
        "",
        "Stages over all users (interim, halfday, index) were measured at 100%. Tier-dependent stages were measured at S1, S2 and S3.",
        "`features` runs per slice of 5 uhash buckets, so its peak does not grow with the tier (before slicing: S1 3.2, S2 8.3 GB, linear",
        "extrapolation to S3 ~35 GB). `run` uses negative subsampling w = 0.1 at S2 and S3 (S1: w = 1).",
        "",
        "| stage | S1 | S2 | S3 |",
        "|---|---|---|---|",
    ]
    for base in ("samples", "features"):
        lines.append(
            f"| {base} | "
            + " | ".join(
                str(recs.get(f"{base}_{t}", {}).get("peak_rss_gb")) for t in ("S1", "S2", "S3")
            )
            + " |"
        )
    lines.append(
        "| run | "
        + " | ".join(str(runs.get(t, {}).get("peak_rss_gb")) for t in ("S1", "S2", "S3"))
        + " |"
    )
    e2e = sum(
        recs[k]["wall_s"]
        for k in ("interim", "catalog", "halfday", "index_dev", "samples_S1", "features_S1")
        if k in recs
    )
    e2e += runs.get("S1", {}).get("stages", {}).get("ladder", {}).get("wall_s", 0) + runs.get(
        "S1", {}
    ).get("stages", {}).get("export", {}).get("wall_s", 0)
    lines += [
        "",
        f"S1 end to end (interim -> export, all stages above, download excluded): {e2e:.0f} s = {e2e / 60:.1f} min (limit 120 min).",
    ]
    (ROOT / out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / out).write_text("\n".join(lines) + "\n")
    typer.echo("\n".join(lines))


# ---------------------------------------------------------------------------------------------- replication (E1.8)
def _rpaths():
    from csr.modules.replication.sber import Paths

    return Paths(ROOT / "data" / "raw", OUT / "data" / "interim" / "sber", OUT / "data" / "processed" / "sber")


def _rsplit(split: str) -> list[int]:
    from csr.modules.adoption.index import prereg_frozen
    from csr.modules.replication import experiment as X
    from csr.modules.replication import sber as S

    sp = tuple(x for x in split.split(",") if x)
    if ("test" in sp or "gap" in sp) and not prereg_frozen(ROOT):
        raise typer.BadParameter("--split test needs the frozen pre-registration (git tag a1-prereg)")
    return X.origins(S.calendar(), sp)


@replication.command("manifest")
def r_manifest() -> None:
    """sha256 of every extracted replication file -> configs/datasets/manifests/sber_trio.json."""
    from csr.core.runs import file_sha256

    files = sorted(p for d in ("zvuk", "megamarket", "sbol") for p in (ROOT / "data" / "raw" / d).glob("*") if p.is_file())
    doc = {"license": {"zvuk": "CC BY-NC-SA 4.0", "megamarket": "CC BY-NC-SA 4.0", "sbol": "unknown (not used in v1.0)"},
           "zips_sha256_file": "data/raw/replication_zips.sha256",
           "files": {str(p.relative_to(ROOT / "data" / "raw")): {"bytes": p.stat().st_size, "sha256": file_sha256(p)} for p in files}}
    out = OUT / "configs" / "datasets" / "manifests" / "sber_trio.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1))
    typer.echo(f"{len(files)} files hashed -> {out}")


@replication.command("interim")
def r_interim(uhash_lt: int = typer.Option(100, help="keep users with uhash_v1 < N (smoke: 5)")) -> None:
    from csr.modules.replication.sber import build_interim

    typer.echo(json.dumps(build_interim(_rpaths(), uhash_lt=uhash_lt)))


@replication.command("index")
def r_index(scope: str = "dev") -> None:
    from csr.modules.adoption.index import prereg_frozen
    from csr.modules.replication.sber import build_index

    if scope == "full" and not prereg_frozen(ROOT):
        raise typer.BadParameter("--scope full needs the frozen pre-registration (git tag a1-prereg)")
    typer.echo(json.dumps(build_index(_rpaths(), scope, ROOT)))


@replication.command("samples")
def r_samples(split: str = "train,val", scope: str = typer.Option("dev", help="full: the test origins (needs the tag and `replication index --scope full`)")) -> None:
    from csr.modules.replication import experiment as X

    p = _rpaths()
    st = X.run_samples(p, _rsplit(split), scope)
    (p.processed / ("samples_stats.json" if scope == "dev" else f"samples_stats_{scope}.json")).write_text(json.dumps(st, indent=1))
    for r in st:
        typer.echo(json.dumps(r))


@replication.command("probe")
def r_probe(out: Path = Path("docs/results/sber_probe.json")) -> None:
    """Stage 13 (R-probe) and gate G-R: positives and overlap on dev days only."""
    from csr.modules.replication import experiment as X

    res = X.probe(_rpaths())
    (OUT / out).parent.mkdir(parents=True, exist_ok=True)
    (OUT / out).write_text(json.dumps(res, indent=1, default=float))
    typer.echo(json.dumps({k: res[k] for k in ("overlap", "funnel", "g_r") if k in res}, indent=1, default=float))
    if not res.get("g_r", {}).get("pass", False):
        raise typer.Exit(3)  # G-R not met: the queue records the stage as failed and the replication falls back (plan 21.1)


@replication.command("features")
def r_features(split: str = "train,val") -> None:
    from csr.modules.replication import experiment as X

    typer.echo(json.dumps(X.run_features(_rpaths(), _rsplit(split))[:3]))


@replication.command("run")
def r_run(n_trials: int = 50, n_boot: int = 1000, out: Path = Path("artifacts/m2b/sber_val.json")) -> None:
    """Stage 15 (R-val): Optuna parity (Q1, Q5), 3 seeds, paired bootstrap of r on val."""
    from csr.modules.replication import experiment as X

    res = X.run_val(_rpaths(), (17, 23, 42), n_trials, n_boot, OUT / out)
    typer.echo(json.dumps({"primary": res["primary"], "r_by_seed": res["r_by_seed"]}, indent=1, default=float))


@replication.command("params")
def r_params(n_trials: int = 50, out: Path = Path("artifacts/m2b/sber_params.json")) -> None:
    """Re-derive and save the tuned parameters of R1 / R5 (train origins only; same seed and trials as R-val)."""
    from csr.modules.replication import experiment as X

    res = X.tune_params(_rpaths(), n_trials, OUT / out)
    typer.echo(json.dumps(res["tuning"], indent=1, default=float))


@replication.command("test")
def r_test(split: str = "test", params: Path = Path("artifacts/m2b/sber_params.json"), n_boot: int = 1000,
           out: Path = Path("artifacts/m2b/sber_test.json")) -> None:
    """R1 -> R5 with the locked parameters. split=test needs the tag a1-prereg; split=val is the reproduction check (no tuning in either)."""
    from csr.modules.replication import experiment as X

    _rsplit(split)  # refuses test before the tag
    res = X.run_scored(_rpaths(), params, split, (17, 23, 42), n_boot, OUT / out)
    typer.echo(json.dumps({"primary": res["primary"], "r_by_seed": res["r_by_seed"]}, indent=1, default=float))


from csr.modules.adoption.cli_x4 import register as _register_x4

_register_x4(adoption)

if __name__ == "__main__":
    app()
