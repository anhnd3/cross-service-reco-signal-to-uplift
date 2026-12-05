"""X5 (docs/prereg/a1_x5_payments.md): payments as a source domain. XGBoost-GPU Q5 against Q5 + P, same tuning protocol, GPU only.

Arms (feature sets): ``q5`` = Q5 of the core, ``q5p`` = Q5 + the payments block P (``csr.modules.adoption.payments``), ``q2`` = Q2 (descriptive reference only: the tuned X4
XGBoost Q2 parameters, no tuning here). Protocol of X4 section 3 and 4: Optuna TPE seed 17, objective macro AP of the inner-val origins {1213, 1220}, models fitted on
inner-train (1150..1192) of the S2 train table (negatives kept with w = 0.1), trial 0 = the tuned X4 XGBoost Q5 configuration of the outcome, 50 trials or 0.5 GPU-h per
study; final fits seeds 17 / 23 / 42, refit on all train origins, **boosters are saved** so that the test scores exactly the models that scored val. The split guard
refuses ``test`` unless the tag ``a1-x5-prereg`` exists and the val report is committed.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from csr.core.eval.gpuboot import gpu_macro_ap, require_cuda
from csr.core.models import lgbm
from csr.modules.adoption.config_a1 import A1Config
from csr.modules.adoption.experiments import x4
from csr.modules.adoption.experiments.track_m import torch_info
from csr.modules.adoption.payments import load_pay
from csr.modules.adoption.pipeline import load_arm
from csr.modules.adoption.store import Store

ROOT = Path(__file__).resolve().parents[5]
TAG = "a1-x5-prereg"
VAL_REPORT = "docs/results/x5_val_report.md"
OUTCOMES = ("A1", "B1", "B2")
SEEDS = (17, 23, 42)
FSET = {"q2": "q2_act_tgt", "q5": "q5_all_tab", "q5p": "q5_all_tab"}  # q5p = q5 columns + block P
X4_PARAMS = Path("artifacts/x4/params/xgb.json")
SMOKE = False


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True, stderr=subprocess.DEVNULL).strip()


def split_guard(split: str, root: Path | None = None) -> None:
    """``val`` needs the tag a1-x5-prereg; ``test`` additionally needs the val report committed (tracked, unchanged since its last commit)."""
    root = root or ROOT
    if split not in ("val", "test"):
        raise PermissionError(f"X5 reads val and test only, not '{split}'")
    try:
        tags = _git(root, "tag", "--list", TAG).split()
    except Exception as e:
        raise PermissionError(f"cannot read git tags: {e}") from e
    if TAG not in tags:
        raise PermissionError(f"X5 needs the registration tag {TAG} before any result is produced")
    if split == "test":
        try:
            committed = _git(root, "log", "-1", "--format=%H", "--", VAL_REPORT)
            dirty = _git(root, "status", "--porcelain", "--", VAL_REPORT)
        except Exception as e:
            raise PermissionError(f"cannot check the val report: {e}") from e
        if not committed or dirty:
            raise PermissionError(f"the test needs {VAL_REPORT} committed and unchanged (registered order: val report, then test)")


# ------------------------------------------------------------------------------------------------ data
def load_rows(store: Store, cfg: A1Config, tier: str, oid: str, fs: str, origins: list[int], neg_w: float = 1.0, seed: int = 17, full_origins: tuple[int, ...] = ()):
    """(meta, X float32, columns) of a feature set; ``q5p`` appends the P columns joined on (user_id, origin) (every sample user has a P row: asserted)."""
    meta, x, cols = load_arm(store, cfg, tier, oid, origins, FSET[fs], neg_w, seed, full_origins)
    pay = load_pay(store, cfg, tier, origins)
    pcols = [c for c in pay.columns if c not in ("user_id", "origin")]
    j = meta.select("user_id", pl.col("origin").cast(pl.Int64)).join(pay, on=["user_id", "origin"], how="left", maintain_order="left")
    assert j.height == meta.height and j["pay__has_pay"].null_count() == 0, "a sample user has no payments-block row: the block P is incomplete for this tier and origin set"
    if fs == "q5p":
        x = np.concatenate([x, j.select(pcols).to_numpy(order="c").astype(np.float32)], axis=1)
        cols = [*cols, *pcols]
    return meta, x, cols, j["pay__has_pay"].to_numpy().astype(np.int8)


class PArmData(x4.ArmData):
    """S2 train table (negatives kept with w, inner-val whole) of one (outcome, feature set) and the lazily loaded tier-S3 rows of the evaluation split."""

    def __init__(self, store: Store, cfg: A1Config, oid: str, fs: str, tier_train: str = "S2", tier_eval: str = "S3", neg_w: float = x4.NEG_W, seed: int = 17, split: str = "val",
                 load_train: bool = True):
        self.store, self.cfg, self.oid, self.fs, self.arm, self.tier_eval, self.neg_w, self.seed, self.split = store, cfg, oid, fs, FSET[fs], tier_eval, neg_w, seed, split
        self.ev_o = [o for o in getattr(cfg.cal, split) if cfg.split_of(o) == split]
        assert split in ("val", "test") and self.ev_o and not set(self.ev_o) & set(cfg.cal.gap), "X5 reads val or test origins only (never the gap origin)"
        self.iv_o = tuple(cfg.cal.inner_val)
        if not load_train:
            return
        tr_o = list(cfg.cal.train)
        assert not set(tr_o) & (set(cfg.cal.test) | set(cfg.cal.gap)), "training origins must precede val and test"
        self.meta, self.x, self.cols, _ = load_rows(store, cfg, tier_train, oid, fs, tr_o, neg_w, seed, self.iv_o)
        self.y = self.meta["y_strict"].to_numpy().astype(np.int8)
        self.org = self.meta["origin"].to_numpy()
        self.it = np.flatnonzero(np.isin(self.org, list(cfg.cal.inner_train)))
        self.iv = np.flatnonzero(np.isin(self.org, list(self.iv_o)))
        self.keep = np.flatnonzero(~np.isin(self.org, list(self.iv_o)) | lgbm.negative_mask(self.y, neg_w, seed))
        self.cohort = self.meta["cohort"].to_numpy()

    def eval_chunks(self):
        """(meta of one origin: user_id, origin, y, cohort, has_pay; x float32), origin by origin."""
        for d in self.ev_o:
            m, x, _, has = load_rows(self.store, self.cfg, self.tier_eval, self.oid, self.fs, [d])
            yield m.select("user_id", pl.col("origin").cast(pl.Int32), pl.col("y_strict").cast(pl.Int8).alias("y"), "cohort").with_columns(pl.Series("has_pay", has)), x
            del x


def write_preds(path: Path, meta: pl.DataFrame, logit: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta.select("user_id", "origin", "y", "cohort", "has_pay").with_columns(pl.Series("logit", np.asarray(logit, np.float64))).write_parquet(path)


# ------------------------------------------------------------------------------------------------ tuning
def x4_best(oid: str, fs: str, path: Path = X4_PARAMS) -> dict:
    return json.loads(path.read_text())["studies"][f"{oid}/{fs}"]["best_params"]


def tune_x5(store: Store, cfg: A1Config, studies: list[tuple[str, str]], out_json: Path, max_trials: int = x4.MAX_TRIALS, cap_h: float = x4.CAP_GPU_H, tier: str = "S2",
            x4_params: Path = X4_PARAMS, log=x4.say) -> dict:
    """One Optuna study per (outcome, feature set in {q5, q5p}); the same protocol and the same trial 0 (the X4 tuned Q5 configuration of the outcome) for both arms; restartable."""
    require_cuda()
    split_guard("val")
    res = json.loads(out_json.read_text()) if out_json.exists() else {"arm": "xgb", "protocol": "TPE seed 17; objective macro AP of inner-val {1213,1220}; trial 0 = X4 tuned XGBoost Q5 of the outcome",
                                                                      "studies": {}, **torch_info()}
    for oid, fs in studies:
        key = f"{oid}/{fs}"
        if key in res["studies"]:
            log(f"x5 {key}: study already done, skipped")
            continue
        d = PArmData(store, cfg, oid, fs, tier, "S3", x4.NEG_W, 17, "val", load_train=True)
        L = x4.XGBLearner(d)
        probe = x4_best(oid, "q5", x4_params)

        def objective(p, d=d, L=L):
            f = L.fit_inner(d, p, 17)
            return f["best_ap"], {"best": f["best"], "fit_s": round(f["train_s"], 1)}

        with x4.Mon() as mon:
            st = x4.tune_study(f"x5 {key}", x4.XGB_SPACE, probe, objective, 17, max_trials, cap_h, log)
        st["device"], st["monitor"], st["n_columns"] = torch_info()["device"], mon.summary(), len(d.cols)
        res["studies"][key] = st
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(res, indent=1, default=float))
        del d, L
        torch.cuda.empty_cache()
    res["gpu_hours_total"] = round(sum(s["gpu_hours"] for s in res["studies"].values()), 4)
    out_json.write_text(json.dumps(res, indent=1, default=float))
    return res


# ------------------------------------------------------------------------------------------------ final fits (val) and test scoring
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


def score_cell(d: PArmData, models: dict[int, object]) -> tuple[pl.DataFrame, dict[int, np.ndarray]]:
    metas, logits = [], {s: [] for s in models}
    for meta, x in d.eval_chunks():
        for seed, m in models.items():
            logits[seed].append(np.concatenate([x4.xgb_margin(m, x[lo : lo + x4.SCORE_CHUNK]) for lo in range(0, len(x), x4.SCORE_CHUNK)]))
        metas.append(meta)
        del x
    return pl.concat(metas), {s: np.concatenate(v) for s, v in logits.items()}


def params_for(fs: str, oid: str, x5_params: Path, x4_params: Path = X4_PARAMS) -> dict:
    if fs == "q2":  # descriptive reference arm: the tuned X4 XGBoost Q2 configuration, not tuned again
        return x4_best(oid, "q2", x4_params)
    return json.loads(x5_params.read_text())["studies"][f"{oid}/{fs}"]["best_params"]


def run_x5(store: Store, cfg: A1Config, x5_params: Path, out: Path, outcomes=OUTCOMES, fsets=("q5", "q5p", "q2"), seeds=SEEDS, tier_train: str = "S2", tier_eval: str = "S3",
           x4_params: Path = X4_PARAMS, log=x4.say) -> list[dict]:
    """Val: for every (outcome, feature set, seed) fit on inner-train (early stopping on inner-val), refit on all train origins, save the booster, then score the S3 val rows."""
    require_cuda()
    split_guard("val")
    results = []
    for oid in outcomes:
        for fs in fsets:
            if all(preds_path(out, "val", fs, oid, s).exists() and model_path(out, fs, oid, s).exists() for s in seeds):
                log(f"x5 {oid} {fs}: already done, skipped")
                continue
            p = params_for(fs, oid, x5_params, x4_params)
            d17 = PArmData(store, cfg, oid, fs, tier_train, tier_eval, x4.NEG_W, 17, "val")
            L = x4.XGBLearner(d17)
            models, info = {}, {}
            with x4.Mon() as mon:
                for seed in seeds:
                    d = d17 if seed == 17 else PArmData(store, cfg, oid, fs, tier_train, tier_eval, x4.NEG_W, seed, "val")
                    f = L.fit_inner(d, p, seed)
                    m, t_refit = L.refit(d, p, f, seed)
                    mp = model_path(out, fs, oid, seed)
                    mp.parent.mkdir(parents=True, exist_ok=True)
                    m.save_model(str(mp))
                    models[seed] = m
                    info[seed] = {"best_round": f["best_round"], "inner_val_ap": x4.M(float(f["best_ap"])), "fit_s": round(f["train_s"], 1), "refit_s": round(t_refit, 1), "n_train_rows": int(len(d.keep)),
                                  "n_columns": len(d.cols), "n_pay_columns": sum(c.startswith("pay__") for c in d.cols)}
                    if d is not d17:
                        del d
                    f.pop("booster", None)
                t0 = time.perf_counter()
                meta, lg = score_cell(d17, models)
                t_score = time.perf_counter() - t0
            for seed in seeds:
                assert np.isfinite(lg[seed]).all(), f"x5 {oid} {fs} seed {seed}: non-finite scores"
                write_preds(preds_path(out, "val", fs, oid, seed), meta, lg[seed])
                r = {"arm": "xgb", "outcome": oid, "fs": fs, "seed": seed, "params": p, **info[seed], "n_eval_rows": meta.height, "score_s": round(t_score, 1),
                     "ap_val": x4.M(float(gpu_macro_ap(meta["y"].to_numpy(), lg[seed], meta["origin"].to_numpy()))), "gpu_hours": round((info[seed]["fit_s"] + info[seed]["refit_s"]) / 3600, 4),
                     **mon.summary(), "device": torch_info()["device"], "concurrent": False}
                (out / "runs").mkdir(parents=True, exist_ok=True)
                (out / "runs" / f"{fs}_{oid}_s{seed}.json").write_text(json.dumps(r, indent=1, default=float))
                results.append(r)
            log(f"x5 {oid} {fs}: done, {len(seeds)} seeds, score {t_score:.0f} s, {len(d17.cols)} columns")
            del d17, L, models
            torch.cuda.empty_cache()
    return results


def run_test(store: Store, cfg: A1Config, out: Path, outcomes=OUTCOMES, fsets=("q5", "q5p", "q2"), seeds=SEEDS, tier_eval: str = "S3", log=x4.say) -> list[dict]:
    """Test: loads the boosters that scored val (no retraining, no tuning) and scores the S3 test rows once. A cell with all its test scores is skipped (a restart never rescored one)."""
    require_cuda()
    split_guard("test")
    results = []
    for oid in outcomes:
        for fs in fsets:
            if all(preds_path(out, "test", fs, oid, s).exists() for s in seeds):
                log(f"x5 test {oid} {fs}: already scored, skipped")
                continue
            models = {s: load_booster(model_path(out, fs, oid, s)) for s in seeds}
            d = PArmData(store, cfg, oid, fs, "S2", tier_eval, x4.NEG_W, 17, "test", load_train=False)
            t0 = time.perf_counter()
            meta, lg = score_cell(d, models)
            t = time.perf_counter() - t0
            for s in seeds:
                assert np.isfinite(lg[s]).all(), f"x5 test {oid} {fs} seed {s}: non-finite scores"
                write_preds(preds_path(out, "test", fs, oid, s), meta, lg[s])
            log(f"x5 test {oid} {fs}: {meta.height} rows scored in {t:.0f} s")
            results.append({"outcome": oid, "fs": fs, "rows": meta.height, "score_s": round(t, 1)})
            del d, models
            torch.cuda.empty_cache()
    return results
