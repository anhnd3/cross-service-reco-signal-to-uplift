"""X6 (docs/prereg/a1_x6_signal_ext.md): XGBoost-GPU arms with the long lookback, reviews, receipts and pseudo-sector blocks, and the 32-subset source lattice. GPU only, same protocol as X4 and X5.

Tuning: Optuna TPE seed 17, objective macro AP of inner-val {1213, 1220}, models fitted on inner-train (1150..1192) of the S2 train table (negatives kept with w = 0.1), trial 0 = the matching X4 / X5
configuration (``trial0``), 50 trials or 0.5 GPU-h per study. Final fits: seeds 17 / 23 / 42, refit on all train origins, **boosters saved**; the test scores the boosters that scored val. The lattice uses
the tuned configuration of the top arm for all 32 subsets (rounds per subset from inner-val), seed 17. ``split_guard`` refuses val without the tag and test without the committed val report.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from csr.core.eval.gpuboot import gpu_macro_ap, require_cuda
from csr.core.models import lgbm
from csr.modules.adoption import perf_sched
from csr.modules.adoption import perf_xgb as PX
from csr.modules.adoption import x6_arms as A
from csr.modules.adoption.experiments import x4
from csr.modules.adoption.experiments.track_m import torch_info
from csr.modules.adoption.x6_guards import X5_BLOCKS, X6_OUT, split_guard  # noqa: F401

OUTCOMES, SEEDS = A.OUTCOMES, A.SEEDS
X4_PARAMS = Path("artifacts/x4/params/xgb.json")
X5_PARAMS = Path("artifacts/x5/params/xgb_x5.json")
TOTAL_CAP_H = 15.0
XGB_VERSION = "3.4.1"
SCORE_CHUNK = x4.SCORE_CHUNK


# ------------------------------------------------------------------------------------------------ data
class XArmData(x4.ArmData):
    """S2 train table (negatives kept with w, inner-val whole) of one (outcome, feature set) and the lazily loaded tier-S3 rows of the evaluation split."""

    def __init__(self, env: A.Env, oid: str, fs: str, tier_train: str = "S2", tier_eval: str = "S3", neg_w: float = x4.NEG_W, seed: int = 17, split: str = "val", load_train: bool = True):
        cfg = env.cfg
        self.env, self.store, self.cfg, self.oid, self.fs, self.tier_eval, self.neg_w, self.seed, self.split = env, env.store, cfg, oid, fs, tier_eval, neg_w, seed, split
        self.ev_o = [o for o in getattr(cfg.cal, split) if cfg.split_of(o) == split]
        assert split in ("val", "test") and self.ev_o and not set(self.ev_o) & set(cfg.cal.gap), "X6 reads val or test origins only (never the gap origin)"
        self.iv_o = tuple(cfg.cal.inner_val)
        if not load_train:
            return
        tr_o = list(cfg.cal.train)
        assert not set(tr_o) & (set(cfg.cal.test) | set(cfg.cal.gap)), "training origins must precede val and test"
        self.meta, self.x, self.cols, _ = A.load_rows(env, tier_train, oid, fs, tr_o, neg_w, seed, self.iv_o)
        self.y = self.meta["y_strict"].to_numpy().astype(np.int8)
        self.org = self.meta["origin"].to_numpy()
        self.it = np.flatnonzero(np.isin(self.org, list(cfg.cal.inner_train)))
        self.iv = np.flatnonzero(np.isin(self.org, list(self.iv_o)))
        self.keep = np.flatnonzero(~np.isin(self.org, list(self.iv_o)) | lgbm.negative_mask(self.y, neg_w, seed))
        self.cohort = self.meta["cohort"].to_numpy()

    def eval_chunks(self):
        """(meta of one origin: user_id, origin, y, cohort and the block flags; x float32), origin by origin."""
        for d in self.ev_o:
            m, x, _, flags = A.load_rows(self.env, self.tier_eval, self.oid, self.fs, [d])
            meta = m.select("user_id", pl.col("origin").cast(pl.Int32), pl.col("y_strict").cast(pl.Int8).alias("y"), "cohort").with_columns([pl.Series(k, v) for k, v in flags.items()])
            yield meta, x
            del x


def write_preds(path: Path, meta: pl.DataFrame, logit: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = [c for c in ("has_pay", "has_rcpt", "has_rev") if c in meta.columns]
    meta.select("user_id", "origin", "y", "cohort", *flags).with_columns(pl.Series("logit", np.asarray(logit, np.float64))).write_parquet(path)


def model_path(out: Path, fs: str, oid: str, seed: int) -> Path:
    return out / "models" / f"{fs}_{oid}_s{seed}.ubj"


def preds_path(out: Path, split: str, fs: str, oid: str, seed: int) -> Path:
    return out / f"preds_{split}" / f"{fs}_{oid}_s{seed}.parquet"


def load_booster(path: Path):
    import xgboost as xgb

    b = xgb.Booster()
    b.load_model(str(path))
    b.set_param({"device": "cuda"})
    return b


def score_models(d: XArmData, models: dict) -> tuple[pl.DataFrame, dict]:
    """``models``: key -> (booster, column index array or None). One load of the evaluation rows per origin; every model scores its own column subset."""
    metas, logits = [], {k: [] for k in models}
    for meta, x in d.eval_chunks():
        for k, (m, idx) in models.items():
            xs = x if idx is None else x[:, idx]
            logits[k].append(np.concatenate([x4.xgb_margin(m, xs[lo : lo + SCORE_CHUNK]) for lo in range(0, len(xs), SCORE_CHUNK)]))
        metas.append(meta)
        del x
    return pl.concat(metas), {k: np.concatenate(v) for k, v in logits.items()}


# ------------------------------------------------------------------------------------------------ parameters, trial 0
def study_best(path: Path, key: str) -> dict:
    return json.loads(path.read_text())["studies"][key]["best_params"]


def trial0(oid: str, fs: str, x4_params: Path = X4_PARAMS, x5_params: Path = X5_PARAMS, p_fs: str = "q5p") -> tuple[dict, str]:
    """Trial 0 of a study and the key it comes from (recorded in the study): Q2, Q2L -> X4 ``<o>/q2``; Q5L and a re-tuned Q5 -> X5 ``<o>/q5``; every arm that contains P -> X5 ``<o>/<p_fs>``
    (``q5p``, or ``q5pn`` when the X5 primary block is P_noretail)."""
    sp = A.fspec(fs)
    if sp.p:
        return study_best(x5_params, f"{oid}/{p_fs}"), f"{x5_params.name}:studies[{oid}/{p_fs}]"
    if sp.has_source_core:
        return study_best(x5_params, f"{oid}/q5"), f"{x5_params.name}:studies[{oid}/q5]"
    return study_best(x4_params, f"{oid}/q2"), f"{x4_params.name}:studies[{oid}/q2]"


def gpu_hours_spent(out: Path, params_json: Path) -> float:
    """GPU-hours so far: tuning studies plus final fits and lattice fits (runs/*.json)."""
    t = sum(s["gpu_hours"] for s in json.loads(params_json.read_text())["studies"].values()) if params_json.exists() else 0.0
    r = sum(json.loads(f.read_text()).get("gpu_hours", 0.0) for f in (out / "runs").glob("*.json")) if (out / "runs").exists() else 0.0
    return round(t + r, 4)


def _tune_one(env: A.Env, oid: str, fs: str, tier: str, x4_params: Path, x5_params: Path, p_fs: str, max_trials: int, cap_h: float, log, fast: bool | None = None) -> dict:
    """One Optuna study (loads the train table, runs the study, returns the study dict). The body of the sequential loop of ``tune_x6`` and of a worker job."""
    key = f"{oid}/{fs}"
    d = XArmData(env, oid, fs, tier, "S3", x4.NEG_W, 17, "val", load_train=True)
    L = x4.XGBLearner(d, fast=fast)
    probe, src = trial0(oid, fs, x4_params, x5_params, p_fs)

    def objective(p, d=d, L=L):
        f = L.fit_inner(d, p, 17)
        return f["best_ap"], {"best": f["best"], "fit_s": round(f["train_s"], 1), **({"timing": f["timing"]} if f.get("fast") or PX.timing_enabled() else {})}

    with x4.Mon() as mon:
        st = x4.tune_study(f"x6 {key}", x4.XGB_SPACE, probe, objective, 17, max_trials, cap_h, log)
    st["trial0_source"], st["device"], st["monitor"], st["n_columns"] = src, torch_info()["device"], mon.summary(), len(d.cols)
    L.close()
    return st


def _tune_study_job(env: A.Env, oid: str, fs: str, tier: str, x4_params: Path, x5_params: Path, p_fs: str, max_trials: int, cap_h: float, fast: bool | None) -> dict:
    """Worker job: one study in its own process (own CUDA context)."""
    require_cuda()
    st = _tune_one(env, oid, fs, tier, x4_params, x5_params, p_fs, max_trials, cap_h, x4.say, fast)
    torch.cuda.empty_cache()
    return {"key": f"{oid}/{fs}", "study": st}


def tune_x6(env: A.Env, studies: list[tuple[str, str]], out_json: Path, max_trials: int = x4.MAX_TRIALS, cap_h: float = x4.CAP_GPU_H, tier: str = "S2", x4_params: Path = X4_PARAMS,
            x5_params: Path = X5_PARAMS, p_fs: str = "q5p", total_cap_h: float = TOTAL_CAP_H, log=x4.say, *, workers: int | None = None, fast: bool | None = None) -> dict:
    """One Optuna study per (outcome, feature set); restartable. Stops (error) when the total GPU-hour cap would be exceeded.

    ``fast`` (``CSR_XGB_FAST``) switches the fit to the fast path; ``workers`` > 1 (``CSR_XGB_WORKERS``) runs different studies in that many worker processes (never the trials of one study),
    results merged in the order of ``studies`` so the output file has the sequential layout. The total GPU-hour cap is checked before each study starts (running studies are not yet counted).
    """
    require_cuda()
    split_guard("val")
    res = json.loads(out_json.read_text()) if out_json.exists() else {"arm": "xgb", "protocol": "TPE seed 17; objective macro AP of inner-val {1213,1220}; trial 0 = matching X4 / X5 tuned configuration", "studies": {}, **torch_info()}
    out = out_json.parent.parent
    n = PX.n_workers(workers)
    if n > 1:
        return _tune_x6_parallel(env, studies, out_json, res, out, n, max_trials, cap_h, tier, x4_params, x5_params, p_fs, total_cap_h, log, fast)
    for oid, fs in studies:
        key = f"{oid}/{fs}"
        if key in res["studies"]:
            log(f"x6 {key}: study already done, skipped")
            continue
        spent = gpu_hours_spent(out, out_json)
        if spent >= total_cap_h:
            raise RuntimeError(f"x6 total GPU cap of {total_cap_h} GPU-h reached ({spent} spent) before study {key}: stopped, record in Deviations")
        st = _tune_one(env, oid, fs, tier, x4_params, x5_params, p_fs, max_trials, cap_h, log, fast)
        res["studies"][key] = st
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(res, indent=1, default=float))
        torch.cuda.empty_cache()
    res["gpu_hours_total"] = round(sum(s["gpu_hours"] for s in res["studies"].values()), 4)
    out_json.write_text(json.dumps(res, indent=1, default=float))
    return res


def _tune_x6_parallel(env, studies, out_json, res, out, n, max_trials, cap_h, tier, x4_params, x5_params, p_fs, total_cap_h, log, fast) -> dict:
    todo = []
    for oid, fs in studies:
        if f"{oid}/{fs}" in res["studies"]:
            log(f"x6 {oid}/{fs}: study already done, skipped")
        else:
            todo.append((oid, fs))
    if not todo:
        res["gpu_hours_total"] = round(sum(s["gpu_hours"] for s in res["studies"].values()), 4)
        out_json.write_text(json.dumps(res, indent=1, default=float))
        return res
    order = {f"{o}/{f}": i for i, (o, f) in enumerate(studies)}
    new: set[str] = set()

    def merge(key: str, val: dict) -> None:  # canonical layout: the studies that were already there, then the new ones in the order of ``studies``
        res["studies"][val["key"]] = val["study"]
        new.add(val["key"])
        old = {k: v for k, v in res["studies"].items() if k not in new}
        res["studies"] = {**old, **{k: res["studies"][k] for k in sorted(new, key=order.get)}}
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(res, indent=1, default=float))

    def gate(job: perf_sched.Job) -> None:
        spent = gpu_hours_spent(out, out_json)
        if spent >= total_cap_h:
            raise RuntimeError(f"x6 total GPU cap of {total_cap_h} GPU-h reached ({spent} spent) before study {job.key}: stopped, record in Deviations")

    jobs = [perf_sched.Job(f"{o}/{f}", f"{__name__}:_tune_study_job", dict(env=env, oid=o, fs=f, tier=tier, x4_params=x4_params, x5_params=x5_params, p_fs=p_fs, max_trials=max_trials, cap_h=cap_h, fast=fast))
            for o, f in todo]
    try:
        perf_sched.run_jobs(jobs, n, on_result=merge, gate=gate, log=log)
    finally:
        res["gpu_hours_total"] = round(sum(s["gpu_hours"] for s in res["studies"].values()), 4)
        out_json.write_text(json.dumps(res, indent=1, default=float))
    return res


# ------------------------------------------------------------------------------------------------ final fits (val) and test scoring
def fit_arm(d: XArmData, p: dict, seed: int, idx: np.ndarray | None = None, fast: bool | None = None) -> tuple[object, dict]:
    """Early stopping on inner-val (macro AP), then the refit on all train origins for the chosen rounds. ``idx``: a column subset (lattice nodes).

    Fast path (``fast`` / ``CSR_XGB_FAST``): the columns are sliced once per node (``d.x[:, idx]``) and the rows then taken from that narrow matrix, instead of copying the full-width rows of
    each of the three row sets first; the values are the same, so is the fit. The per-fit timing is added to the returned info.
    """
    fast_on = PX.fast_enabled(fast)
    if fast_on and idx is not None:
        xn = np.ascontiguousarray(d.x[:, idx])
        xs = {k: (lambda rows=rows: xn[rows]) for k, rows in (("it", d.it), ("iv", d.iv), ("keep", d.keep))}
    elif fast_on:
        xs = {k: (lambda rows=rows: d.x[rows]) for k, rows in (("it", d.it), ("iv", d.iv), ("keep", d.keep))}
    else:
        sub = (lambda a: a) if idx is None else (lambda a: a[:, idx])
        xs = {k: (lambda rows=rows: sub(d.x[rows])) for k, rows in (("it", d.it), ("iv", d.iv), ("keep", d.keep))}
    if fast_on:
        f = x4.xgb_fit_es(xs["it"], d.y[d.it], xs["iv"], d.y[d.iv], d.org[d.iv], p, seed, fast=True)
    else:
        f = x4.xgb_fit_es(xs["it"](), d.y[d.it], xs["iv"](), d.y[d.iv], d.org[d.iv], p, seed, fast=False)
    t0 = time.perf_counter()
    m = x4.xgb_refit(xs["keep"](), d.y[d.keep], f["best_round"], p, seed)
    info = {"best_round": f["best_round"], "inner_val_ap": float(f["best_ap"]), "fit_s": round(f["train_s"], 1), "refit_s": round(time.perf_counter() - t0, 1), "n_train_rows": len(d.keep)}
    if fast_on or PX.timing_enabled():
        info["timing"] = f["timing"]
    return m, info


def save_columns(out: Path, fs: str, oid: str, cols: list[str]) -> None:
    p = out / "columns" / f"{fs}_{oid}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"fs": fs, "outcome": oid, "n": len(cols), "sha256": A.sha_cols(cols), "columns": cols}))


def _run_cell(env: A.Env, p: dict, out: Path, oid: str, fs: str, seeds, tier_train: str, tier_eval: str, log, fast: bool | None = None, concurrent: bool = False) -> list[dict]:
    """One (outcome, feature set) cell: fit on inner-train per seed, refit, save the booster, score the S3 val rows once, write the predictions and run records. Body of the sequential loop
    of ``run_x6`` and of a worker job (``concurrent`` is recorded in the run files)."""
    d17 = XArmData(env, oid, fs, tier_train, tier_eval, x4.NEG_W, 17, "val")
    save_columns(out, fs, oid, d17.cols)
    models, info, results = {}, {}, []
    with x4.Mon() as mon:
        for seed in seeds:
            d = d17 if seed == 17 else XArmData(env, oid, fs, tier_train, tier_eval, x4.NEG_W, seed, "val")
            m, info[seed] = fit_arm(d, p, seed, None, fast)
            mp = model_path(out, fs, oid, seed)
            mp.parent.mkdir(parents=True, exist_ok=True)
            m.save_model(str(mp))
            models[seed] = (m, None)
            info[seed]["n_columns"] = len(d.cols)
            if d is not d17:
                del d
        t0 = time.perf_counter()
        meta, lg = score_models(d17, models)
        t_score = time.perf_counter() - t0
    for seed in seeds:
        assert np.isfinite(lg[seed]).all(), f"x6 {oid} {fs} seed {seed}: non-finite scores"
        write_preds(preds_path(out, "val", fs, oid, seed), meta, lg[seed])
        r = {"arm": "xgb", "outcome": oid, "fs": fs, "seed": seed, "params": p, **info[seed], "n_eval_rows": meta.height, "score_s": round(t_score, 1),
             "ap_val": float(gpu_macro_ap(meta["y"].to_numpy(), lg[seed], meta["origin"].to_numpy())), "gpu_hours": round((info[seed]["fit_s"] + info[seed]["refit_s"]) / 3600, 4),
             **mon.summary(), "device": torch_info()["device"], "concurrent": concurrent}
        (out / "runs").mkdir(parents=True, exist_ok=True)
        (out / "runs" / f"{fs}_{oid}_s{seed}.json").write_text(json.dumps(r, indent=1, default=float))
        results.append(r)
    log(f"x6 {oid} {fs}: done, {len(seeds)} seeds, score {t_score:.0f} s, {len(d17.cols)} columns")
    del d17, models
    torch.cuda.empty_cache()
    return results


def _run_cell_job(env: A.Env, p: dict, out: Path, oid: str, fs: str, seeds, tier_train: str, tier_eval: str, fast: bool | None) -> list[dict]:
    require_cuda()
    return _run_cell(env, p, out, oid, fs, seeds, tier_train, tier_eval, x4.say, fast, True)


def run_x6(env: A.Env, params_json: Path, out: Path, outcomes=OUTCOMES, fsets=A.TUNED, seeds=SEEDS, tier_train: str = "S2", tier_eval: str = "S3", log=x4.say, *, workers: int | None = None,
           fast: bool | None = None) -> list[dict]:
    """Val: per (outcome, feature set, seed): fit on inner-train (early stopping on inner-val), refit on all train origins, save the booster, then score the S3 val rows.

    ``workers`` > 1 (``CSR_XGB_WORKERS``): the cells run in that many worker processes (each cell, with its three seeds and its scoring, is one job and writes its own files, which are the
    same files as in the sequential run; ``concurrent`` is true in the run records). The returned list is in the sequential order."""
    require_cuda()
    split_guard("val")
    studies = json.loads(params_json.read_text())["studies"]
    results = []
    todo = []
    for oid in outcomes:
        for fs in fsets:
            if all(preds_path(out, "val", fs, oid, s).exists() and model_path(out, fs, oid, s).exists() for s in seeds):
                log(f"x6 {oid} {fs}: already done, skipped")
                continue
            todo.append((oid, fs))
    n = PX.n_workers(workers)
    if n > 1 and todo:
        jobs = [perf_sched.Job(f"{o}/{f}", f"{__name__}:_run_cell_job", dict(env=env, p=studies[f"{o}/{f}"]["best_params"], out=out, oid=o, fs=f, seeds=tuple(seeds), tier_train=tier_train,
                                                                                tier_eval=tier_eval, fast=fast)) for o, f in todo]
        done = perf_sched.run_jobs(jobs, n, log=log)
        return [r for j in jobs for r in done[j.key]]
    for oid, fs in todo:
        results += _run_cell(env, studies[f"{oid}/{fs}"]["best_params"], out, oid, fs, seeds, tier_train, tier_eval, log, fast, False)
    return results


def run_test(env: A.Env, out: Path, outcomes=OUTCOMES, fsets=A.TUNED, seeds=SEEDS, tier_eval: str = "S3", log=x4.say) -> list[dict]:
    """Test: loads the boosters that scored val (no retraining, no tuning) and scores the S3 test rows once. A cell with all its test scores is skipped."""
    require_cuda()
    split_guard("test")
    results = []
    for oid in outcomes:
        for fs in fsets:
            if all(preds_path(out, "test", fs, oid, s).exists() for s in seeds):
                log(f"x6 test {oid} {fs}: already scored, skipped")
                continue
            if not all(preds_path(out, "val", fs, oid, s).exists() and model_path(out, fs, oid, s).exists() for s in seeds):
                log(f"x6 test {oid} {fs}: no val score or booster, skipped (the test scores only arms that have a val score)")
                continue
            models = {s: (load_booster(model_path(out, fs, oid, s)), None) for s in seeds}
            d = XArmData(env, oid, fs, "S2", tier_eval, x4.NEG_W, 17, "test", load_train=False)
            t0 = time.perf_counter()
            meta, lg = score_models(d, models)
            t = time.perf_counter() - t0
            for s in seeds:
                assert np.isfinite(lg[s]).all(), f"x6 test {oid} {fs} seed {s}: non-finite scores"
                write_preds(preds_path(out, "test", fs, oid, s), meta, lg[s])
            log(f"x6 test {oid} {fs}: {meta.height} rows scored in {t:.0f} s")
            results.append({"outcome": oid, "fs": fs, "rows": meta.height, "score_s": round(t, 1)})
            del d, models
            torch.cuda.empty_cache()
    return results


# ------------------------------------------------------------------------------------------------ the lattice (E4)
def _lattice_outcome(env: A.Env, p: dict, out: Path, oid: str, todo: list[int], seed: int, tier_train: str, tier_eval: str, log, fast: bool | None = None) -> list[dict]:
    """The lattice nodes ``todo`` of one outcome: the train / inner-val / val matrices of the top arm are loaded once, the columns of each node are sliced from them (see ``fit_arm``), the nodes
    are fitted one after the other, then scored together in one pass over the val rows."""
    tdom = env.cfg.outcomes[oid].domain
    d = XArmData(env, oid, "top", tier_train, tier_eval, x4.NEG_W, seed, "val")
    idxs = {m: np.array(A.lattice_columns(d.cols, tdom, m)) for m in range(32)}
    models, info, results = {}, {}, []
    with x4.Mon() as mon:
        for m in todo:
            mod, info[m] = fit_arm(d, p, seed, idxs[m], fast)
            mp = model_path(out, A.lattice_name(m), oid, seed)
            mp.parent.mkdir(parents=True, exist_ok=True)
            mod.save_model(str(mp))
            models[m] = (mod, idxs[m])
            info[m]["n_columns"] = len(idxs[m])
        t0 = time.perf_counter()
        meta, lg = score_models(d, models)
        t_score = time.perf_counter() - t0
    for m in todo:
        assert np.isfinite(lg[m]).all(), f"x6 lattice {oid} node {m}: non-finite scores"
        write_preds(preds_path(out, "val", A.lattice_name(m), oid, seed), meta, lg[m])
        r = {"arm": "xgb", "outcome": oid, "fs": A.lattice_name(m), "mask": m, "seed": seed, "params_of": f"{oid}/top", **info[m], "n_eval_rows": meta.height, "score_s": round(t_score, 1),
             "ap_val": float(gpu_macro_ap(meta["y"].to_numpy(), lg[m], meta["origin"].to_numpy())), "gpu_hours": round((info[m]["fit_s"] + info[m]["refit_s"]) / 3600, 4), **mon.summary(), "device": torch_info()["device"]}
        (out / "runs").mkdir(parents=True, exist_ok=True)
        (out / "runs" / f"{A.lattice_name(m)}_{oid}_s{seed}.json").write_text(json.dumps(r, indent=1, default=float))
        results.append(r)
    log(f"x6 lattice {oid}: {len(todo)} subsets done, score {t_score:.0f} s")
    del d, models
    torch.cuda.empty_cache()
    return results


def _lattice_outcome_job(env: A.Env, p: dict, out: Path, oid: str, todo: list[int], seed: int, tier_train: str, tier_eval: str, fast: bool | None) -> list[dict]:
    require_cuda()
    return _lattice_outcome(env, p, out, oid, todo, seed, tier_train, tier_eval, x4.say, fast)


def run_lattice(env: A.Env, params_json: Path, out: Path, outcomes=OUTCOMES, masks=range(32), seed: int = 17, tier_train: str = "S2", tier_eval: str = "S3", log=x4.say, *, workers: int | None = None,
                fast: bool | None = None) -> list[dict]:
    """Val: 32 subsets per outcome with the tuned configuration of the top arm (rounds per subset from inner-val, refit on all train origins); boosters and val scores saved.

    ``workers`` > 1 (``CSR_XGB_WORKERS``): one worker process per outcome (each loads the top-arm matrices once and fits its subsets sequentially, its scoring pass included); the run records
    and prediction files are the sequential ones."""
    require_cuda()
    split_guard("val")
    studies = json.loads(params_json.read_text())["studies"]
    results = []
    todos = {}
    for oid in outcomes:
        todo = [m for m in masks if not (preds_path(out, "val", A.lattice_name(m), oid, seed).exists() and model_path(out, A.lattice_name(m), oid, seed).exists())]
        if not todo:
            log(f"x6 lattice {oid}: already done, skipped")
            continue
        todos[oid] = todo
    n = PX.n_workers(workers)
    if n > 1 and todos:
        jobs = [perf_sched.Job(oid, f"{__name__}:_lattice_outcome_job", dict(env=env, p=studies[f"{oid}/top"]["best_params"], out=out, oid=oid, todo=todo, seed=seed, tier_train=tier_train,
                                                                              tier_eval=tier_eval, fast=fast)) for oid, todo in todos.items()]
        done = perf_sched.run_jobs(jobs, n, log=log)
        return [r for j in jobs for r in done[j.key]]
    for oid, todo in todos.items():
        results += _lattice_outcome(env, studies[f"{oid}/top"]["best_params"], out, oid, todo, seed, tier_train, tier_eval, log, fast)
    return results


def run_lattice_test(env: A.Env, out: Path, outcomes=OUTCOMES, masks=range(32), seed: int = 17, tier_eval: str = "S3", log=x4.say) -> list[dict]:
    """Test: scores the saved lattice boosters once (no refit, no choice)."""
    require_cuda()
    split_guard("test")
    results = []
    for oid in outcomes:
        todo = [m for m in masks if not preds_path(out, "test", A.lattice_name(m), oid, seed).exists() and preds_path(out, "val", A.lattice_name(m), oid, seed).exists()]
        if not todo:
            continue
        # the column layout of the top arm is read from the saved list (no training rows are loaded)
        cols = json.loads((out / "columns" / f"top_{oid}.json").read_text())["columns"]
        tdom = env.cfg.outcomes[oid].domain
        models = {m: (load_booster(model_path(out, A.lattice_name(m), oid, seed)), np.array(A.lattice_columns(cols, tdom, m))) for m in todo}
        d = XArmData(env, oid, "top", "S2", tier_eval, x4.NEG_W, seed, "test", load_train=False)
        t0 = time.perf_counter()
        meta, lg = score_models(d, models)
        for m in todo:
            assert np.isfinite(lg[m]).all()
            write_preds(preds_path(out, "test", A.lattice_name(m), oid, seed), meta, lg[m])
        log(f"x6 lattice test {oid}: {len(todo)} subsets scored in {time.perf_counter() - t0:.0f} s")
        results.append({"outcome": oid, "n": len(todo)})
        del d, models
        torch.cuda.empty_cache()
    return results


# ------------------------------------------------------------------------------------------------ X5 reuse: identity checks
def reuse_check(env: A.Env, x5_dir: Path, x4_params: Path, x5_params: Path, out_json: Path, tier: str = "S2", p_block: str = "P", registered: bool = True, log=x4.say) -> dict:
    """The checks of section 10, written to ``out_json``: xgboost version, S2 train rows and feature columns against the X5 run manifests (``n_train_rows``, ``n_columns``, booster feature count;
    the sha256 values of the keys and of the column list are computed and recorded: the X5 manifests carry none), label hashes and registry hash, tuning constants, primary block P."""
    import xgboost as xgb

    from csr.modules.adoption.features import registry as R

    cfg = env.cfg
    p_fs = X5_BLOCKS[p_block]
    chk: dict = {"xgboost_version": {"now": xgb.__version__, "registered": XGB_VERSION, "ok": xgb.__version__ == XGB_VERSION}, "outcomes": {}}
    x5p = json.loads(x5_params.read_text())
    chk["tuning_constants"] = {"ok": all(s["max_trials"] == x4.MAX_TRIALS and s["cap_gpu_h"] == x4.CAP_GPU_H and s["sampler"] == "TPE(seed=17)" for s in x5p["studies"].values()), "max_trials": x4.MAX_TRIALS,
                               "cap_gpu_h": x4.CAP_GPU_H, "sampler": "TPE(seed=17)"}
    chk["registry_hash"] = {"now": R.storage_hash(cfg.vocab, cfg.win), "registered": A.REGISTERED_STORAGE_HASH, "ok": (R.storage_hash(cfg.vocab, cfg.win) == A.REGISTERED_STORAGE_HASH) or not registered}
    chk["label_hashes"] = {o: {"now": cfg.label_hash(o), "registered": h, "ok": (cfg.label_hash(o) == h) or not registered} for o, h in A.REGISTERED_LABEL_HASHES.items() if o in cfg.outcomes}
    chk["primary_block_P"] = {"x5_primary_block": p_block, "ok": p_block == "P"}
    ok = all([chk["xgboost_version"]["ok"], chk["tuning_constants"]["ok"], chk["registry_hash"]["ok"], all(v["ok"] for v in chk["label_hashes"].values()), chk["primary_block_P"]["ok"]])
    for oid in cfg.outcomes:
        o: dict = {}
        for fs in ("q5", "q5p"):
            x5fs = "q5" if fs == "q5" else p_fs
            run = json.loads((x5_dir / "runs" / f"{x5fs}_{oid}_s17.json").read_text())
            d = XArmData(env, oid, fs, tier, "S3", x4.NEG_W, 17, "val", load_train=True)
            bst = load_booster(model_path(x5_dir, x5fs, oid, 17)) if (x5_dir / "models" / f"{x5fs}_{oid}_s17.ubj").exists() else None
            cell = {"n_train_rows": {"x6": len(d.keep), "x5": run["n_train_rows"]}, "n_columns": {"x6": len(d.cols), "x5": run["n_columns"]}, "booster_features": None if bst is None else int(bst.num_features()),
                    "train_keys_sha256": A.sha_keys(d.meta), "columns_sha256": A.sha_cols(d.cols), "x5_manifest_has_key_or_column_hash": False}
            cell["ok"] = bool(cell["n_train_rows"]["x6"] == cell["n_train_rows"]["x5"] and cell["n_columns"]["x6"] == cell["n_columns"]["x5"] and cell["booster_features"] == len(d.cols))
            o[fs] = cell
            ok = ok and cell["ok"]
            del d
        chk["outcomes"][oid] = o
    chk["pass"] = bool(ok)
    chk["note"] = "reuse: X5 params of q5 and q5p, boosters and saved val/test predictions are used as saved (no test rescoring) iff pass is true; otherwise q5 and q5p are re-tuned with the same protocol"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(chk, indent=1))
    log(f"x6 reuse check: pass = {chk['pass']}")
    return chk
