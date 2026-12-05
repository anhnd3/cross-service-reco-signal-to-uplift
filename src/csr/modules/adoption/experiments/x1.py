"""X1 (prereg section 8): Tier 2 sequence models trained on tier S2 and scored on tier S3, token arrays memory-mapped.

* ``build_mm`` writes the tokens of the rows of one outcome (train rows of S2 with negatives kept with w, inner-val whole; or the val rows of S3)
  to ``.npy`` files; ``Seqs`` is a view that reads, transforms (E1.11 target-domain only, E1.6b shuffled order) and copies one batch at a time, so
  host memory stays bounded whatever the number of rows (the GPU stream is limited to 10 GB).
* ``tune_seq`` is the locked tuning protocol of plan 27.3 generalised to X1: Optuna TPE per (outcome, variant), objective = macro AP of the inner-val
  origins, the same number of trials for every study derived once from a probe, caps proportional to the probe cost, CUDA asserted, GPU-hours and device
  recorded per trial, ``concurrent`` flag.
"""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl

from csr.core.models import gru as G
from csr.core.models import lgbm
from csr.modules.adoption import sequences as SQ
from csr.modules.adoption.config_a1 import A1Config
from csr.modules.adoption.experiments import track_m
from csr.modules.adoption.experiments.track_m import SeqSource, _origins, _samples, torch_info
from csr.modules.adoption.store import Store

SMOKE = False  # set by ``--smoke``: no metric is returned, printed or saved (APs become None); used for preflight on a small tier


def M(v):
    """Metric guard: ``None`` in smoke mode."""
    return None if SMOKE else v


VARIANTS = ("all", "target", "shuffle")
BUILD_CHUNK = 250_000  # rows gathered and written at a time when the token files are built
SCORE_CHUNK = 400_000  # rows scored at a time on the eval tier (S3); each slice reopens the memory maps, so resident memory stays bounded (RSS counts mapped file pages)


class Seqs:
    """View over memory-mapped token arrays: rows, domain restriction (E1.11), shuffled order (E1.6b). ``fetch`` returns int64 arrays of one batch."""

    def __init__(self, tok, dt, ln, rows: np.ndarray | None = None, scope: str = "all", shuffle: bool = False, seed: int = 17,
                 keep_cells: np.ndarray | None = None):
        self.tok, self.dt, self.ln = tok, dt, ln
        self.rows = np.arange(len(ln)) if rows is None else rows
        self.scope, self.shuffle, self.seed, self.keep = scope, shuffle, seed, keep_cells

    def __len__(self) -> int:
        return len(self.rows)

    def take(self, sel: np.ndarray) -> Seqs:
        return Seqs(self.tok, self.dt, self.ln, self.rows[sel], self.scope, self.shuffle, self.seed, self.keep)

    def view(self, scope: str = "all", shuffle: bool = False, keep_cells: np.ndarray | None = None) -> Seqs:
        return Seqs(self.tok, self.dt, self.ln, self.rows, scope, shuffle, self.seed, keep_cells)

    def fetch(self, idx: np.ndarray):
        g = self.rows[idx]
        o = np.argsort(g, kind="stable")  # memmap reads in file order; the batch is put back in the requested order below
        gs = g[o]
        t = np.empty((len(g), self.tok.shape[1]), np.int16)
        d = np.empty_like(t, dtype=np.int8)
        n = np.empty(len(g), np.int16)
        t[o], d[o], n[o] = self.tok[gs], self.dt[gs], self.ln[gs]
        if self.scope == "target":
            t, d = SQ.restrict_to_domains(t, d, self.keep)
            n = (t > 0).sum(1).astype(np.int16)
        if self.shuffle:  # row-wise deterministic (the same row gets the same permutation in every epoch and every batch)
            pos = np.arange(t.shape[1], dtype=np.uint64)[None]
            r = ((g.astype(np.uint64)[:, None] * np.uint64(1000003) + pos * np.uint64(9176) + np.uint64(self.seed)) * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)
            r = np.where(t > 0, r.astype(np.int64), -1)
            t = np.take_along_axis(t, np.argsort(r, axis=1, kind="stable"), 1)
        return t.astype(np.int64), d.astype(np.int64), n.astype(np.int64)


def _mm_dir(store: Store, cfg: A1Config, tier: str, oid: str, kind: str, neg_w: float, seed: int) -> Path:
    key = f"{cfg.vocab.hash()}_w{cfg.win.W_days}_g{cfg.win.embargo_hours}_L{SQ.MAX_LEN}"
    if kind == "eval" and track_m.EVAL_SPLIT != "val":  # the eval rows depend on the split: a test run must never reuse (or overwrite) the val token files
        kind = f"eval_{track_m.EVAL_SPLIT}"
    return store.tier_dir(tier) / "seqmm" / key / f"{oid}_{kind}_w{neg_w}_s{seed}"


def build_mm(store: Store, cfg: A1Config, tier: str, oid: str, kind: str, neg_w: float = 0.1, seed: int = 17) -> dict:
    """Rows of ``oid`` at ``tier``: ``kind`` = train (train origins, negatives with probability w, inner-val whole) or eval (val origins, whole)."""
    d = _mm_dir(store, cfg, tier, oid, kind, neg_w, seed)
    if not (d / "DONE").exists():
        tr_o, ev_o = _origins(cfg)
        iv_o = tuple(cfg.cal.inner_val)
        meta = _samples(store, cfg, tier, oid, tr_o, neg_w, seed, iv_o) if kind == "train" else _samples(store, cfg, tier, oid, ev_o, 1.0, seed, ())
        d.mkdir(parents=True, exist_ok=True)
        n, L = meta.height, SQ.MAX_LEN
        for name, dtype, shape in (("tok", np.uint8, (n, L)), ("dt", np.uint8, (n, L)), ("ln", np.int16, (n,))):
            np.lib.format.open_memmap(d / f"{name}.npy", "w+", dtype, shape).flush()  # sparse files, filled chunk by chunk below
        src = SeqSource(store, cfg, tier)
        org, uid = meta["origin"].to_numpy(), meta["user_id"].to_numpy()
        for day in np.unique(org):
            m = np.flatnonzero(org == day)  # contiguous: the samples are concatenated origin by origin
            b = SQ.cached_origin(store, cfg, tier, int(day), src.users(int(day)), SQ.MAX_LEN)
            for lo in range(int(m[0]), int(m[-1]) + 1, BUILD_CHUNK):  # peak = the origin's cache (~2 GB at S3) + one chunk, not the whole origin twice
                hi = min(lo + BUILD_CHUNK, int(m[-1]) + 1)
                t, dd, nn = SQ.gather(b, uid[lo:hi])
                for name, a in (("tok", t.astype(np.uint8)), ("dt", dd.astype(np.uint8)), ("ln", nn)):
                    mm = np.load(d / f"{name}.npy", mmap_mode="r+")  # a fresh mapping per chunk: the written pages leave the resident set when it is closed
                    mm[lo:hi] = a
                    mm.flush()
                    del mm
                del t, dd, nn
            del b
        meta.select("user_id", pl.col("origin").cast(pl.Int32), pl.col("y_strict").cast(pl.Int8).alias("y")).write_parquet(d / "meta.parquet")
        (d / "DONE").write_text("ok")
    meta = pl.read_parquet(d / "meta.parquet")
    return {"meta": meta, **open_mm(d), "y": meta["y"].to_numpy().astype(np.int8), "org": meta["origin"].to_numpy(), "dir": d}


def open_mm(d: Path) -> dict:
    """Fresh read-only memory maps of one token directory (drop the result to release the mapped pages)."""
    return {"tok": np.load(d / "tok.npy", mmap_mode="r"), "dt": np.load(d / "dt.npy", mmap_mode="r"), "ln": np.load(d / "ln.npy", mmap_mode="r")}


class SeqData:
    """Train (S2) and eval (S3) token views of one outcome and one variant of E1.11 / E1.6b."""

    def __init__(self, store: Store, cfg: A1Config, oid: str, variant: str = "all", tier_train: str = "S2", tier_eval: str | None = "S3",
                 neg_w: float = 0.1, seed: int = 17):
        assert variant in VARIANTS
        self.oid, self.variant, self.seed = oid, variant, seed
        keep = SQ.tgt_cells(cfg, cfg.outcomes[oid].domain)
        mk = lambda a: Seqs(a["tok"], a["dt"], a["ln"], seed=seed, keep_cells=keep).view("target" if variant == "target" else "all", variant == "shuffle", keep)
        self.mk = mk
        self.tr = build_mm(store, cfg, tier_train, oid, "train", neg_w, seed)
        self.x_tr = mk(self.tr)
        self.y, self.org = self.tr["y"], self.tr["org"]
        self.it = np.flatnonzero(np.isin(self.org, list(cfg.cal.inner_train)))
        self.iv = np.flatnonzero(np.isin(self.org, list(cfg.cal.inner_val)))
        self.iv_o = tuple(cfg.cal.inner_val)
        self.n_cells = len(cfg.vocab.cells)
        self.neg_w = neg_w
        self.ev = build_mm(store, cfg, tier_eval, oid, "eval", 1.0, seed) if tier_eval else None
        if self.ev:  # the eval token maps are not kept open: ``eval_chunks`` maps one slice at a time
            for k in ("tok", "dt", "ln"):
                del self.ev[k]

    def eval_chunks(self, chunk: int | None = None):
        """Yield ``(lo, hi, view)`` over the eval rows; the maps of the previous slice are closed before the next one is opened."""
        chunk = chunk or SCORE_CHUNK
        n = len(self.ev["y"])
        for lo in range(0, n, chunk):
            hi = min(lo + chunk, n)
            a = open_mm(self.ev["dir"])
            yield lo, hi, self.mk(a).take(np.arange(lo, hi))
            del a


def fit_probe_and_refit(d: SeqData, p: G.GRUParams, seed: int) -> tuple[G.FitGRU, "G.nn.Module", float]:
    fit = G.fit(d.x_tr, None, None, d.y, d.it, d.iv, d.org[d.iv], seed, d.n_cells, SQ.N_DT, p)
    keep = np.flatnonzero(~np.isin(d.org, list(d.iv_o)) | lgbm.negative_mask(d.y, d.neg_w, seed))
    model, t = G.refit(d.x_tr, None, None, d.y, keep, fit.best_epoch, seed, d.n_cells, SQ.N_DT, p)
    return fit, model, t


def run_seq(d: SeqData, p: G.GRUParams, seed: int, out_dir: Path | None, tag: str, concurrent: bool = False) -> dict:
    """Fit on inner-train (early stop on inner-val), refit on all S2 train rows, score the S3 val rows; export the scores."""
    G.require_cuda()
    fit, model, t_refit = fit_probe_and_refit(d, p, seed)
    t0 = time.perf_counter()
    logit = score_seq_chunked(d, model, p, out_dir, f"preds_{tag}_{d.oid}_{d.variant}_s{seed}")
    t_score = time.perf_counter() - t0
    y_ev, o_ev = d.ev["y"], d.ev["org"]
    res = {"outcome": d.oid, "variant": d.variant, "tag": tag, "seed": seed, "kind": p.kind, "params": asdict(p), "n_train_rows": int(len(d.y)),
           "n_eval_rows": int(len(y_ev)), "pos_eval": int(y_ev.sum()), "best_epoch": fit.best_epoch, "inner_val_ap": M(fit.best_ap), "curve": M(fit.curve),
           "ap_val": M(float(lgbm.macro_ap(y_ev, logit, o_ev))), "fit_s": round(fit.train_s, 1), "refit_s": round(t_refit, 1), "score_s": round(t_score, 1),
           "gpu_hours": round((fit.train_s + t_refit) / 3600, 4), "peak_gpu_gb": round(fit.peak_gpu_gb, 2), "concurrent": concurrent, **torch_info()}
    if out_dir is not None:
        assemble_parts(out_dir, f"preds_{tag}_{d.oid}_{d.variant}_s{seed}")
    return res


def score_seq_chunked(d: SeqData, model, p: G.GRUParams, out_dir: Path | None, stem: str) -> np.ndarray:
    """Logits of all eval rows, one slice at a time; every slice is also written as ``<out>/.parts/<stem>/part-<k>.parquet`` (assembled by ``assemble_parts``)."""
    logits = []
    for k, (lo, hi, x) in enumerate(d.eval_chunks()):
        lg = G.predict(model, x, None, None, batch=512, amp=p.amp).astype(np.float64)
        logits.append(lg)
        if out_dir is not None:
            write_part(out_dir, stem, k, pl.DataFrame({"user_id": d.ev["meta"]["user_id"].slice(lo, hi - lo), "origin": d.ev["meta"]["origin"].slice(lo, hi - lo),
                                                       "y": d.ev["y"][lo:hi], "logit": lg}))
        del x
    return np.concatenate(logits)


def write_part(out_dir: Path, stem: str, k: int, df: pl.DataFrame) -> None:
    pd_ = out_dir / ".parts" / stem
    pd_.mkdir(parents=True, exist_ok=True)
    df.write_parquet(pd_ / f"part-{k:04d}.parquet")


def assemble_parts(out_dir: Path, stem: str) -> Path:
    """Chunk files -> the final ``<stem>.parquet`` (a few columns, tens of MB); the chunk directory is removed."""
    import shutil

    pd_ = out_dir / ".parts" / stem
    files = sorted(pd_.glob("part-*.parquet"))
    assert files, f"no chunks written for {stem}"
    path = out_dir / f"{stem}.parquet"
    pl.concat([pl.read_parquet(f) for f in files]).write_parquet(path)
    shutil.rmtree(pd_)
    return path


# ---------------------------------------------------------------- tuning (plan 27.3 generalised)
SAFETY = 1.25
SPACES = {
    "gru": {"lr": "log[3e-4, 3e-3]", "hidden": [64, 128, 256], "d_cell": [16, 32, 64], "dropout": "[0, 0.3]", "batch": [512, 1024]},
    "sasrec": {"lr": "log[3e-4, 3e-3]", "d_model": [32, 64, 128], "layers": [1, 2, 3], "heads": [2, 4], "dropout": "[0, 0.3]", "batch": [256, 512]},
}
DEFAULTS = {"gru": G.GRUParams(patience=3, max_epochs=12),
            "gru_l": G.GRUParams(kind="gru", layers=2, hidden=512, d_cell=64, patience=3, max_epochs=12),  # diagnostic: larger GRU (2 layers, hidden 512), not tuned
             "sasrec": G.GRUParams(kind="sasrec", layers=2, d_model=64, heads=2, ff=128, patience=3, max_epochs=12, amp=True)}


def suggest(kind: str, trial) -> G.GRUParams:
    lr = trial.suggest_float("lr", 3e-4, 3e-3, log=True)
    dr = trial.suggest_float("dropout", 0.0, 0.3)
    if kind == "gru":
        return G.GRUParams(lr=lr, dropout=dr, hidden=trial.suggest_categorical("hidden", [64, 128, 256]), d_cell=trial.suggest_categorical("d_cell", [16, 32, 64]),
                           batch=trial.suggest_categorical("batch", [512, 1024]), patience=3, max_epochs=12)
    dm = trial.suggest_categorical("d_model", [32, 64, 128])
    return G.GRUParams(kind="sasrec", lr=lr, dropout=dr, d_model=dm, ff=2 * dm, layers=trial.suggest_categorical("layers", [1, 2, 3]),
                       heads=trial.suggest_categorical("heads", [2, 4]), batch=trial.suggest_categorical("batch", [256, 512]), patience=3, max_epochs=12, amp=True)


def _dists(kind: str) -> dict:
    import optuna.distributions as D

    base = {"lr": D.FloatDistribution(3e-4, 3e-3, log=True), "dropout": D.FloatDistribution(0.0, 0.3)}
    if kind == "gru":
        return {**base, "hidden": D.CategoricalDistribution([64, 128, 256]), "d_cell": D.CategoricalDistribution([16, 32, 64]), "batch": D.CategoricalDistribution([512, 1024])}
    return {**base, "d_model": D.CategoricalDistribution([32, 64, 128]), "layers": D.CategoricalDistribution([1, 2, 3]), "heads": D.CategoricalDistribution([2, 4]),
            "batch": D.CategoricalDistribution([256, 512])}


def _default_params(kind: str) -> dict:
    p = DEFAULTS[kind]
    base = {"lr": p.lr, "dropout": p.dropout}
    return {**base, "hidden": p.hidden, "d_cell": p.d_cell, "batch": p.batch} if kind == "gru" else {**base, "d_model": p.d_model, "layers": p.layers, "heads": p.heads, "batch": 512}


def _save_ckpt(ckpt: Path | None, res: dict) -> None:
    import json

    if ckpt is not None:
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        tmp = ckpt.with_suffix(ckpt.suffix + ".tmp")
        tmp.write_text(json.dumps(res, indent=1, default=float))
        tmp.replace(ckpt)  # atomic: a killed run never leaves a half-written checkpoint


def _tune(kind: str, studies: list[tuple[str, str]], budget_h: float, seed: int, n_trials: int | None, concurrent: bool, make_data, fit_fn, suggest_fn,
          default_obj, default_dict: dict, dists: dict, space: dict, finalize, log=print, max_trials: int = 50, ckpt: Path | None = None) -> dict:
    """Locked tuning protocol (plan 27.3): probe = the default configuration as trial 0 of each study; n_trials derived once, equal for all studies;
    caps proportional to the probe cost; every trial records its GPU-hours and device.

    ``ckpt``: the state is written after the probe phase and after every finished study; a restarted stage reads it, keeps the probe, the derived number of trials,
    the caps and the finished studies, and continues with the first unfinished study (a study interrupted in the middle starts again from its probe trial)."""
    import optuna

    G.require_cuda()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    keys = [f"{o}/{v}" for o, v in studies]
    res = None
    if ckpt is not None and Path(ckpt).exists():
        import json

        prev = json.loads(Path(ckpt).read_text())
        if prev.get("kind") == kind and set(prev.get("probe", {})) == set(keys) and prev.get("budget_gpu_h") == budget_h:
            res = prev
            log(f"resuming {kind} tuning from {ckpt}: {len(res['studies'])}/{len(studies)} studies done")
    if res is None:
        probe: dict[str, dict] = {}
        for oid, v in studies:
            d = make_data(oid, v)
            train_s, ap, ep = fit_fn(d, default_obj)
            probe[f"{oid}/{v}"] = {"gpu_hours": train_s / 3600, "inner_val_ap": ap, "best_epoch": ep, "device": torch_info()["device"]}
            log(f"probe {kind} {oid}/{v}: {train_s:.0f} s, AP {ap:.5f}, epoch {ep}")
            del d
        mean_h = float(np.mean([x["gpu_hours"] for x in probe.values()]))
        n = n_trials if n_trials else min(max_trials, max(2, int(budget_h / (len(studies) * mean_h * SAFETY))))  # at most 50 trials, like LightGBM
        tot = sum(x["gpu_hours"] for x in probe.values())
        caps = {k: budget_h * x["gpu_hours"] / tot for k, x in probe.items()}
        res = {"kind": kind, "space": space, "budget_gpu_h": budget_h, "n_trials": n, "n_trials_derived": n_trials is None, "safety": SAFETY, "probe": probe,
               "caps_gpu_h": caps, "seed": seed, "concurrent": concurrent, "sampler": "TPE(seed=17)", "params": {}, "studies": {}, **torch_info()}
        _save_ckpt(ckpt, res)
    probe, caps, n = res["probe"], res["caps_gpu_h"], res["n_trials"]
    for oid, v in studies:
        key = f"{oid}/{v}"
        if key in res["studies"]:
            continue
        d = make_data(oid, v)
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        pr = probe[key]
        study.add_trial(optuna.trial.create_trial(params=default_dict, value=pr["inner_val_ap"], distributions=dists,
                                                  user_attrs={"gpu_hours": pr["gpu_hours"], "best_epoch": pr["best_epoch"], "device": pr["device"], "probe": True}))
        spent, capped = [pr["gpu_hours"]], {"hit": False}

        def objective(trial, d=d, spent=spent, key=key):
            train_s, ap, ep = fit_fn(d, suggest_fn(trial))
            spent.append(train_s / 3600)
            trial.set_user_attr("gpu_hours", train_s / 3600)
            trial.set_user_attr("best_epoch", ep)
            trial.set_user_attr("device", torch_info()["device"])
            log(f"{kind} {key} trial {trial.number}: AP {ap:.5f}, epoch {ep}, {train_s / 3600:.3f} GPU-h")
            return ap

        def stop(study, trial, spent=spent, capped=capped, cap=caps[key]):
            if sum(spent) > cap:
                capped["hit"] = True
                study.stop()

        study.optimize(objective, n_trials=n - 1, callbacks=[stop])
        b = study.best_trial
        res["params"][key] = finalize(b.params)
        res["studies"][key] = {"best_value": b.value, "best_trial": b.number, "gpu_hours": round(sum(spent), 4), "cap_hit": capped["hit"], "n_done": len(study.trials),
                               "trials": [{"n": t.number, "ap": t.value, "params": t.params, "gpu_hours": round(t.user_attrs.get("gpu_hours", 0), 4),
                                           "best_epoch": t.user_attrs.get("best_epoch"), "device": t.user_attrs.get("device")} for t in study.trials]}
        _save_ckpt(ckpt, res)
        del d
    res["gpu_hours_total"] = round(sum(s["gpu_hours"] for s in res["studies"].values()), 4)
    return res


def tune_seq(store: Store, cfg: A1Config, kind: str, studies: list[tuple[str, str]], budget_h: float = 8.0, seed: int = 17, n_trials: int | None = None,
             concurrent: bool = True, tier: str = "S2", log=print, ckpt: Path | None = None) -> dict:
    """GRU / SASRec: one study per (outcome, variant), train on ``tier`` (S2), early stop on its inner-val origins."""

    def fit_fn(d, p):
        f = G.fit(d.x_tr, None, None, d.y, d.it, d.iv, d.org[d.iv], seed, d.n_cells, SQ.N_DT, p)
        return f.train_s, f.best_ap, f.best_epoch

    fin = lambda b: {**b, "kind": kind, "patience": 3, "max_epochs": 12, **({"amp": True, "ff": 2 * b["d_model"]} if kind == "sasrec" else {})}
    return _tune(kind, studies, budget_h, seed, n_trials, concurrent, lambda o, v: SeqData(store, cfg, o, v, tier_train=tier, tier_eval=None, seed=seed), fit_fn,
                 lambda t: suggest(kind, t), DEFAULTS[kind], _default_params(kind), _dists(kind), SPACES[kind], fin, log, ckpt=ckpt)


# ---------------------------------------------------------------- TabM-mini on the Q6 features
class TabData:
    def __init__(self, store: Store, cfg: A1Config, oid: str, tier_train: str = "S2", tier_eval: str | None = "S3", neg_w: float = 0.1, seed: int = 17):
        from csr.core.models import tabm as TM
        from csr.modules.adoption.experiments.track_m import HYBRID_ARM
        from csr.modules.adoption.pipeline import load_arm

        tr_o, self.ev_o = _origins(cfg)
        iv_o = tuple(cfg.cal.inner_val)
        self.store, self.cfg, self.oid, self.arm, self.tier_eval, self.neg_w, self.iv_o = store, cfg, oid, HYBRID_ARM, tier_eval, neg_w, iv_o
        m_tr, x, self.cols = load_arm(store, cfg, tier_train, oid, tr_o, HYBRID_ARM, neg_w, seed, iv_o)
        self.sc = TM.Scaler(x, seed=seed)
        self.x = self.sc.transform(x)
        del x
        self.y = m_tr["y_strict"].to_numpy().astype(np.int8)
        self.org = m_tr["origin"].to_numpy()
        self.it = np.flatnonzero(np.isin(self.org, list(cfg.cal.inner_train)))
        self.iv = np.flatnonzero(np.isin(self.org, list(iv_o)))

    def eval_chunks(self):
        from csr.modules.adoption.pipeline import load_arm

        for d in self.ev_o:
            m, x, _ = load_arm(self.store, self.cfg, self.tier_eval, self.oid, [d], self.arm)
            yield m, self.sc.transform(x)
            del x


def suggest_tab(trial):
    from csr.core.models.tabm import TabParams

    return TabParams(lr=trial.suggest_float("lr", 3e-4, 3e-3, log=True), d=trial.suggest_categorical("d", [128, 256, 512]), blocks=trial.suggest_categorical("blocks", [1, 2, 3]),
                     dropout=trial.suggest_float("dropout", 0.0, 0.4), batch=trial.suggest_categorical("batch", [1024, 2048]))


def tune_tab(store: Store, cfg: A1Config, outcomes: list[str], budget_h: float = 8.0, seed: int = 17, n_trials: int | None = None, concurrent: bool = True,
             tier: str = "S2", log=print, ckpt: Path | None = None) -> dict:
    import optuna.distributions as D

    from csr.core.models import tabm as TM

    def fit_fn(d, p):
        f = TM.fit(d.x, d.y, d.it, d.iv, d.org[d.iv], seed, p)
        return f.train_s, f.best_ap, f.best_epoch

    dists = {"lr": D.FloatDistribution(3e-4, 3e-3, log=True), "d": D.CategoricalDistribution([128, 256, 512]), "blocks": D.CategoricalDistribution([1, 2, 3]),
             "dropout": D.FloatDistribution(0.0, 0.4), "batch": D.CategoricalDistribution([1024, 2048])}
    dp = TM.TabParams()
    return _tune("tabm", [(o, "all") for o in outcomes], budget_h, seed, n_trials, concurrent, lambda o, v: TabData(store, cfg, o, tier, None, 0.1, seed), fit_fn, suggest_tab, dp,
                 {"lr": dp.lr, "d": dp.d, "blocks": dp.blocks, "dropout": dp.dropout, "batch": dp.batch}, dists,
                 {"lr": "log[3e-4, 3e-3]", "d": [128, 256, 512], "blocks": [1, 2, 3], "dropout": "[0, 0.4]", "batch": [1024, 2048], "k": 32}, lambda b: {**b, "k": 32}, log, ckpt=ckpt)


def run_tab(d: TabData, p, seed: int, out_dir: Path | None, tag: str = "tabm", concurrent: bool = False) -> dict:
    from csr.core.models import tabm as TM

    G.require_cuda()
    fit = TM.fit(d.x, d.y, d.it, d.iv, d.org[d.iv], seed, p)
    keep = np.flatnonzero(~np.isin(d.org, list(d.iv_o)) | lgbm.negative_mask(d.y, d.neg_w, seed))
    model, t_refit = TM.refit(d.x, d.y, keep, fit.best_epoch, seed, p)
    t0 = time.perf_counter()
    metas, logits = [], []
    k = 0
    for m, x in d.eval_chunks():
        for lo in range(0, m.height, SCORE_CHUNK):  # origin by origin, then slice by slice
            part = m.slice(lo, SCORE_CHUNK).select("user_id", pl.col("origin").cast(pl.Int32), pl.col("y_strict").cast(pl.Int8).alias("y"))
            lg = TM.predict(model, x[lo : lo + SCORE_CHUNK]).astype(np.float64)
            metas.append(part)
            logits.append(lg)
            if out_dir is not None:
                write_part(out_dir, f"preds_{tag}_{d.oid}_all_s{seed}", k, part.with_columns(pl.Series("logit", lg)))
            k += 1
    t_score = time.perf_counter() - t0
    meta, logit = pl.concat(metas), np.concatenate(logits)
    y_ev, o_ev = meta["y"].to_numpy(), meta["origin"].to_numpy()
    res = {"outcome": d.oid, "variant": "all", "tag": tag, "seed": seed, "kind": "tabm", "params": asdict(p), "n_train_rows": int(len(d.y)), "n_eval_rows": int(len(y_ev)),
           "pos_eval": int(y_ev.sum()), "best_epoch": fit.best_epoch, "inner_val_ap": M(fit.best_ap), "curve": M(fit.curve), "ap_val": M(float(lgbm.macro_ap(y_ev, logit, o_ev))),
           "fit_s": round(fit.train_s, 1), "refit_s": round(t_refit, 1), "score_s": round(t_score, 1), "gpu_hours": round((fit.train_s + t_refit) / 3600, 4),
           "peak_gpu_gb": round(fit.peak_gpu_gb, 2), "concurrent": concurrent, **torch_info()}
    if out_dir is not None:
        assemble_parts(out_dir, f"preds_{tag}_{d.oid}_all_s{seed}")
    return res


def params_for(path: Path | None, kind: str, oid: str, variant: str) -> G.GRUParams:
    import json

    if path is None:
        return DEFAULTS[kind]
    return G.GRUParams(**json.loads(path.read_text())["params"][f"{oid}/{variant}"])


def tab_params_for(path: Path | None, oid: str):
    import json

    from csr.core.models.tabm import TabParams

    if path is None:
        return TabParams()
    q = json.loads(path.read_text())["params"][f"{oid}/all"]
    return TabParams(**{k: v for k, v in q.items() if k in TabParams.__dataclass_fields__})


# ---------------------------------------------------------------- hybrid: LightGBM Q6 + sequence representation, trained on S2, scored on S3
def run_hybrid_x1(store: Store, cfg: A1Config, kind: str, p: G.GRUParams, oid: str = "A1", seed: int = 17, k_blocks: int = 3, neg_w: float = 0.1,
                  tier_train: str = "S2", tier_eval: str = "S3", out_dir: Path | None = None, tag: str = "hybrid", concurrent: bool = False,
                  lgbm_params: dict | None = None) -> dict:
    """Temporal cross-fitting (encoder of a block never saw the block), in-sample control, late fusion with the weight chosen on inner-val. Scores the
    eval rows origin by origin (bounded memory). The LightGBM parts use the pilot parameters and the protocol of the ladder."""
    from csr.modules.adoption.experiments.track_m import HYBRID_ARM, _blocks
    from csr.modules.adoption.pipeline import load_arm

    G.require_cuda()
    t0 = time.perf_counter()
    d = SeqData(store, cfg, oid, "all", tier_train, tier_eval, neg_w, seed)
    tr_o, ev_o = _origins(cfg)
    iv_o = tuple(cfg.cal.inner_val)
    m_tr, x_tr, _ = load_arm(store, cfg, tier_train, oid, tr_o, HYBRID_ARM, neg_w, seed, iv_o)
    assert (m_tr["user_id"].to_numpy() == d.tr["meta"]["user_id"].to_numpy()).all() and (m_tr["origin"].to_numpy() == d.org).all(), "rows differ between tabular and tokens"
    y, org, it, iv = d.y, d.org, d.it, d.iv
    sub = lgbm.negative_mask(y, neg_w, seed)
    fit = G.fit(d.x_tr, None, None, y, it, iv, org[iv], seed, d.n_cells, SQ.N_DT, p)
    keep = np.flatnonzero(~np.isin(org, list(iv_o)) | sub)
    full, _ = G.refit(d.x_tr, None, None, y, keep, fit.best_epoch, seed, d.n_cells, SQ.N_DT, p)
    lg_in, e_in = G.predict(full, d.x_tr, None, None, emb=True, amp=p.amp)
    lg_cf, e_cf = np.zeros_like(lg_in), np.zeros_like(e_in)
    for blk in _blocks(tr_o, k_blocks):
        inb = np.flatnonzero(np.isin(org, blk))
        rows = np.flatnonzero(~np.isin(org, blk) & (~np.isin(org, list(iv_o)) | sub))
        m, _ = G.refit(d.x_tr, None, None, y, rows, fit.best_epoch, seed, d.n_cells, SQ.N_DT, p)
        lg_cf[inb], e_cf[inb] = G.predict(m, d.x_tr.take(inb), None, None, emb=True, amp=p.amp)
        del m
    t_gru = time.perf_counter() - t0

    def lgb_fit(xt: np.ndarray):
        f = lgbm.fit_early_stop(xt[it], y[it], xt[iv], y[iv], seed, lgbm_params, org[iv])
        return lgbm.refit(xt[keep], y[keep], f.best_round, seed, lgbm_params), f

    b0, f0 = lgb_fit(x_tr)
    b1, f1 = lgb_fit(np.hstack([x_tr, e_cf, lg_cf[:, None]]))
    b2, f2 = lgb_fit(np.hstack([x_tr, e_in, lg_in[:, None]]))
    base_iv = f0.booster.predict(x_tr[iv], raw_score=True, num_iteration=f0.best_round).astype(np.float64)
    gru_iv = G.predict(fit.model, d.x_tr.take(iv), None, None, amp=p.amp)
    del x_tr
    z = lambda a: (a - a.mean()) / (a.std() + 1e-12)
    grid = np.linspace(0, 1, 11)
    aps_iv = [lgbm.macro_ap(y[iv], (1 - w) * z(base_iv) + w * z(gru_iv), org[iv]) for w in grid]
    w_best = float(grid[int(np.argmax(aps_iv))])
    # score S3 val, one origin at a time and one slice of SCORE_CHUNK rows at a time (features of an S3 origin ~2 GB, hstack copies and token maps are per slice)
    stem = f"preds_{tag}_{oid}_s{seed}"
    pos, k = 0, 0
    parts_dir = (out_dir or Path(".")) / ".parts" / stem
    if parts_dir.exists():
        import shutil

        shutil.rmtree(parts_dir)
    mem: list[pl.DataFrame] = []  # the scores are a handful of float columns (~250 MB at S3); the chunk files are what a killed run leaves behind
    for day in ev_o:
        m_ev, x_ev, _ = load_arm(store, cfg, tier_eval, oid, [day], HYBRID_ARM)
        uid_all = d.ev["meta"]["user_id"].to_numpy()
        assert (m_ev["user_id"].to_numpy() == uid_all[pos : pos + m_ev.height]).all(), "eval rows differ"
        for lo in range(0, m_ev.height, SCORE_CHUNK):
            hi = min(lo + SCORE_CHUNK, m_ev.height)
            a = open_mm(d.ev["dir"])
            lg, e = G.predict(full, d.mk(a).take(np.arange(pos + lo, pos + hi)), None, None, emb=True, amp=p.amp)
            del a
            xs = x_ev[lo:hi]
            part = pl.DataFrame({
                "user_id": m_ev["user_id"].to_numpy()[lo:hi], "origin": np.full(hi - lo, day, np.int32), "y": m_ev["y_strict"].to_numpy()[lo:hi].astype(np.int8),
                "s_q6s2": lgbm.predict_logit(b0, xs), "s_seq": lg.astype(np.float64),
                "s_hyb_cf": lgbm.predict_logit(b1, np.hstack([xs, e, lg[:, None]])), "s_hyb_in": lgbm.predict_logit(b2, np.hstack([xs, e, lg[:, None]]))})
            mem.append(part)
            if out_dir is not None:
                write_part(out_dir, stem, k, part)
            k += 1
            del e, xs
        pos += m_ev.height
        del x_ev
    df = pl.concat(mem)
    del mem
    fusion = (1 - w_best) * z(df["s_q6s2"].to_numpy()) + w_best * z(df["s_seq"].to_numpy())
    df = df.with_columns(pl.Series("s_fusion", fusion))
    res = {"outcome": oid, "kind": kind, "tag": tag, "seed": seed, "params": asdict(p), "k_blocks": k_blocks, "fusion_weight_seq": w_best, "fusion_weight_chosen_on": "inner_val",
           "fusion_grid_ap_inner_val": [float(a) for a in aps_iv], "best_epoch": fit.best_epoch, "lgbm_rounds": {"q6": f0.best_round, "cf": f1.best_round, "in": f2.best_round},
           "ap": {c: float(lgbm.macro_ap(df["y"].to_numpy(), df[c].to_numpy(), df["origin"].to_numpy())) for c in ("s_q6s2", "s_seq", "s_hyb_cf", "s_hyb_in", "s_fusion")},
           "seq_s": round(t_gru, 1), "gpu_hours": round(t_gru / 3600, 4), "concurrent": concurrent, "n_eval_rows": df.height, "lgbm_params": lgbm_params, **torch_info()}
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        df.write_parquet(out_dir / f"{stem}.parquet")  # with the fusion column; the chunk files are the raw scores
        import shutil

        shutil.rmtree(out_dir / ".parts" / stem, ignore_errors=True)
    return res


# ---------------------------------------------------------------- hybrid on the GPU: XGBoost-GPU Q6 (+ SASRec representation), trained on S2, scored on S3
# Substitution of 05/12/2026 (prereg Deviations): the feature-level hybrid of section 8 uses XGBoost-GPU instead of LightGBM so that no CPU boosting is needed.
# The pair that measures the increment of the representation is XGB Q6 + SASRec (cross-fitted) against XGB Q6, same rows, same seed, same parameters.
XGB_HYBRID_KEY = "A1/q5"  # the tuned X4 XGBoost parameters of this outcome (the Q5 study, applied to Q6 and to Q6 + the representation)


def xgb_hybrid_params(path: Path, oid: str = "A1") -> dict:
    """``best_params`` of the X4 XGBoost study of ``oid`` on Q5 (``artifacts/x4/params/xgb.json``)."""
    import json

    return json.loads(Path(path).read_text())["studies"][f"{oid}/q5"]["best_params"]


def _zs(a: np.ndarray) -> np.ndarray:
    return (a - a.mean()) / (a.std() + 1e-12)


def lgbm_ref_scores(ref_preds: Path, oid: str, user_id: np.ndarray, origin: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Logits of LightGBM Q6 of the main run for the given eval rows (same rows and labels, checked); the existing predictions, no LightGBM fit."""
    from csr.modules.adoption.report_x1 import load_ref

    ref = load_ref(Path(ref_preds), oid).select("user_id", pl.col("origin").cast(pl.Int32), pl.col("y").alias("_y"), "s_q6")
    df = pl.DataFrame({"user_id": user_id, "origin": origin.astype(np.int32), "y": y.astype(np.int8)}).with_row_index("_i").join(ref, on=["user_id", "origin"], how="left").sort("_i")
    assert df.height == len(user_id), "LightGBM reference: duplicated keys"
    assert df["s_q6"].null_count() == 0, "LightGBM reference: eval rows missing"
    assert (df["y"] == df["_y"]).all(), "LightGBM reference: labels differ from the eval rows"
    return df["s_q6"].to_numpy().astype(np.float64)


def run_hybrid_xgb(store: Store, cfg: A1Config, p: G.GRUParams, xgb_p: dict, oid: str = "A1", seed: int = 17, k_blocks: int = 3, neg_w: float = 0.1,
                   tier_train: str = "S2", tier_eval: str = "S3", out_dir: Path | None = None, tag: str = "hybrid_sasrec", concurrent: bool = False,
                   ref_preds: Path | None = None) -> dict:
    """SASRec representation by temporal cross-fitting in ``k_blocks`` blocks (encoder of a block never saw the block), in-sample control, XGBoost-GPU on Q6,
    on Q6 + cross-fitted representation and on Q6 + in-sample representation (rounds re-chosen on inner-val for each feature set), and the late fusion of the
    SASRec score with LightGBM Q6 of the main run. The fusion weight (grid 0 to 1, step 0.1) is chosen on inner-val {1213, 1220} with the models fitted on
    inner-train only; as no LightGBM Q6 fit exists on those origins (and none is made), the base of that choice is the XGBoost Q6 inner-train model and the weight
    is then applied to the LightGBM Q6 logits. Without ``ref_preds`` (smoke, synthetic tests) the fusion base is XGBoost Q6. Eval rows are scored origin by origin."""
    import shutil

    from csr.core.eval.gpuboot import gpu_macro_ap
    from csr.modules.adoption.experiments import x4
    from csr.modules.adoption.experiments.track_m import HYBRID_ARM, _blocks
    from csr.modules.adoption.pipeline import load_arm

    G.require_cuda()
    t0 = time.perf_counter()
    d = SeqData(store, cfg, oid, "all", tier_train, tier_eval, neg_w, seed)
    tr_o, ev_o = _origins(cfg)
    iv_o = tuple(cfg.cal.inner_val)
    m_tr, x_tr, _ = load_arm(store, cfg, tier_train, oid, tr_o, HYBRID_ARM, neg_w, seed, iv_o)
    assert (m_tr["user_id"].to_numpy() == d.tr["meta"]["user_id"].to_numpy()).all() and (m_tr["origin"].to_numpy() == d.org).all(), "rows differ between tabular and tokens"
    del m_tr
    y, org, it, iv = d.y, d.org, d.it, d.iv
    sub = lgbm.negative_mask(y, neg_w, seed)
    keep = np.flatnonzero(~np.isin(org, list(iv_o)) | sub)
    # 1. SASRec: selected on inner-val, refit on all train rows (in-sample representation / final encoder), cross-fitted representation by blocks
    fit = G.fit(d.x_tr, None, None, y, it, iv, org[iv], seed, d.n_cells, SQ.N_DT, p)
    full, _ = G.refit(d.x_tr, None, None, y, keep, fit.best_epoch, seed, d.n_cells, SQ.N_DT, p)
    lg_in, e_in = G.predict(full, d.x_tr, None, None, emb=True, amp=p.amp)
    lg_cf, e_cf = np.zeros_like(lg_in), np.zeros_like(e_in)
    for blk in _blocks(tr_o, k_blocks):
        inb = np.flatnonzero(np.isin(org, blk))
        rows = np.flatnonzero(~np.isin(org, blk) & (~np.isin(org, list(iv_o)) | sub))
        m, _ = G.refit(d.x_tr, None, None, y, rows, fit.best_epoch, seed, d.n_cells, SQ.N_DT, p)
        lg_cf[inb], e_cf[inb] = G.predict(m, d.x_tr.take(inb), None, None, emb=True, amp=p.amp)
        del m
    t_seq = time.perf_counter() - t0
    # 2. XGBoost-GPU on the three feature sets: same rows, seed and parameters; rounds chosen on inner-val; refit on the train rows
    t1 = time.perf_counter()
    boosters, info = {}, {}
    builders = {"q6": lambda: x_tr, "cf": lambda: np.hstack([x_tr, e_cf, lg_cf[:, None]]), "in": lambda: np.hstack([x_tr, e_in, lg_in[:, None]])}  # one copy at a time
    for name, build in builders.items():
        xt = build()
        f = x4.xgb_fit_es(xt[it], y[it], xt[iv], y[iv], org[iv], xgb_p, seed)
        boosters[name] = x4.xgb_refit(xt[keep], y[keep], f["best_round"], xgb_p, seed)
        info[name] = {"rounds": f["best_round"], "inner_val_ap": M(float(f["best_ap"])), "n_features": int(xt.shape[1]), "fit_s": round(f["train_s"], 1)}
        if name == "q6":
            base_iv = f["iv_logit"]  # the inner-train model on inner-val: the base of the fusion-weight choice
        f.pop("booster", None)
        if xt is not x_tr:
            del xt
    seq_iv = G.predict(fit.model, d.x_tr.take(iv), None, None, amp=p.amp).astype(np.float64)
    grid = np.linspace(0, 1, 11)
    aps_iv = [float(gpu_macro_ap(y[iv], (1 - w) * _zs(base_iv) + w * _zs(seq_iv), org[iv])) for w in grid]
    w_best = float(grid[int(np.argmax(aps_iv))])
    del x_tr, e_in, e_cf, lg_in, lg_cf
    t_xgb = time.perf_counter() - t1
    # 3. score the eval rows, one origin at a time and one slice of SCORE_CHUNK rows at a time
    stem = f"preds_{tag}_{oid}_s{seed}"
    parts_dir = (out_dir or Path(".")) / ".parts" / stem
    if parts_dir.exists():
        shutil.rmtree(parts_dir)
    t2 = time.perf_counter()
    pos, k = 0, 0
    mem: list[pl.DataFrame] = []
    for day in ev_o:
        m_ev, x_ev, _ = load_arm(store, cfg, tier_eval, oid, [day], HYBRID_ARM)
        uid_all = d.ev["meta"]["user_id"].to_numpy()
        assert (m_ev["user_id"].to_numpy() == uid_all[pos : pos + m_ev.height]).all(), "eval rows differ"
        for lo in range(0, m_ev.height, SCORE_CHUNK):
            hi = min(lo + SCORE_CHUNK, m_ev.height)
            a = open_mm(d.ev["dir"])
            lg, e = G.predict(full, d.mk(a).take(np.arange(pos + lo, pos + hi)), None, None, emb=True, amp=p.amp)
            del a
            xs = x_ev[lo:hi]
            xe = np.hstack([xs, e, lg[:, None]])
            part = pl.DataFrame({
                "user_id": m_ev["user_id"].to_numpy()[lo:hi], "origin": np.full(hi - lo, day, np.int32), "y": m_ev["y_strict"].to_numpy()[lo:hi].astype(np.int8),
                "s_xgb_q6": x4.xgb_margin(boosters["q6"], xs), "s_seq": lg.astype(np.float64),
                "s_hyb_cf": x4.xgb_margin(boosters["cf"], xe), "s_hyb_in": x4.xgb_margin(boosters["in"], xe)})
            mem.append(part)
            if out_dir is not None:
                write_part(out_dir, stem, k, part)
            k += 1
            del e, xs, xe
        pos += m_ev.height
        del x_ev
    t_score = time.perf_counter() - t2
    df = pl.concat(mem)
    del mem
    if ref_preds is not None:
        base = lgbm_ref_scores(ref_preds, oid, df["user_id"].to_numpy(), df["origin"].to_numpy(), df["y"].to_numpy())
        fusion_base = "lightgbm_q6_main_run"
    else:
        base, fusion_base = df["s_xgb_q6"].to_numpy(), "xgb_q6"
    df = df.with_columns(pl.Series("s_fusion", (1 - w_best) * _zs(base) + w_best * _zs(df["s_seq"].to_numpy())))
    cols = ("s_xgb_q6", "s_seq", "s_hyb_cf", "s_hyb_in", "s_fusion")
    assert all(np.isfinite(df[c].to_numpy()).all() for c in cols), "non-finite scores"
    res = {"outcome": oid, "kind": "sasrec", "tag": tag, "seed": seed, "params": asdict(p), "xgb_params": xgb_p, "xgb_params_source": f"artifacts/x4/params/xgb.json studies[{XGB_HYBRID_KEY}]",
           "k_blocks": k_blocks, "fusion_weight_seq": w_best, "fusion_weight_chosen_on": "inner_val", "fusion_base": fusion_base, "fusion_weight_base_model": "xgb_q6 inner-train",
           "fusion_grid_ap_inner_val": [M(a) for a in aps_iv], "best_epoch": fit.best_epoch, "xgb": info, "split": track_m.EVAL_SPLIT,
           "ap": {c: M(float(gpu_macro_ap(df["y"].to_numpy(), df[c].to_numpy(), df["origin"].to_numpy()))) for c in cols},
           "seq_s": round(t_seq, 1), "xgb_s": round(t_xgb, 1), "score_s": round(t_score, 1), "gpu_hours": round((t_seq + t_xgb) / 3600, 4), "concurrent": concurrent,
           "n_eval_rows": df.height, **torch_info()}
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        df.write_parquet(out_dir / f"{stem}.parquet")  # with the fusion column; the chunk files are the raw scores
        shutil.rmtree(out_dir / ".parts" / stem, ignore_errors=True)
    return res
