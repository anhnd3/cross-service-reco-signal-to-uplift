"""E1.1 information ladder: F_act -> F_act+F_tgt -> F_all, per target, LightGBM.

Primary comparison (pre-registered): act_tgt vs all, PR-AUC weighted macro over
(target, origin) on test origins, paired cluster bootstrap by user, Holm.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import polars as pl

from csr.core.eval.bootstrap import grouped_ap, paired_bootstrap
from csr.core.eval.multitest import holm
from csr.core.features.base import compute_blocks
from csr.core.time.split import TemporalSplit
from csr.core.time.windows import Windows
from csr.modules.adoption.features.blocks import ActBlock, DomainBlock, columns_for
from csr.modules.adoption.labels import LabelDef, build_samples

ARMS: dict[str, tuple[str, ...]] = {
    "act": ("act",),
    "act_tgt": ("act", "tgt"),
    "all": ("act", "tgt", "src"),
}
COMPARISONS = [("act", "act_tgt"), ("act_tgt", "all")]  # second one is primary


@dataclass
class E11Config:
    win: Windows = field(default_factory=Windows)
    label: str = "strict"
    eligibility_label: str = "lenient"
    n_boot: int = 300
    seed: int = 17
    neg_w: float = 1.0  # fraction of train negatives kept; exported so article 2 can correct
    lgb_params: dict = field(
        default_factory=lambda: {
            "objective": "binary",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 50,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "deterministic": True,
            "force_row_wise": True,
            "verbose": -1,
        }
    )


def build_table(events: pl.DataFrame, split: TemporalSplit, ldef: LabelDef, cfg: E11Config) -> pl.DataFrame:
    key = ["user_id", "target", "origin"]
    samples = build_samples(events, split.all, ldef, cfg.win, cfg.label, cfg.eligibility_label)
    confirmed = build_samples(events, split.all, ldef, cfg.win, "confirmed", cfg.eligibility_label)
    samples = samples.join(
        confirmed.rename({"y": "y_confirmed"}), on=key, how="left"
    ).with_columns(pl.col("y_confirmed").fill_null(0))
    feats = compute_blocks(events, split.all, [ActBlock(), DomainBlock()], cfg.win)
    tab = samples.join(feats, on=["user_id", "origin"], how="left")
    num = [c for c in feats.columns if c not in ("user_id", "origin")]
    tab = tab.with_columns(pl.col(num).fill_null(0))
    splits = pl.DataFrame(
        {"origin": split.all, "split": [split.split_of(o) for o in split.all]}
    ).with_columns(pl.col("origin").cast(pl.Datetime("ms", "UTC")))
    return tab.join(splits, on="origin", how="left")


def _fit(tr: pl.DataFrame, va: pl.DataFrame, cols: list[str], cfg: E11Config) -> lgb.Booster:
    if cfg.neg_w < 1.0:
        rng = np.random.default_rng(cfg.seed)
        keep = (tr["y"].to_numpy() == 1) | (rng.random(tr.height) < cfg.neg_w)
        tr = tr.filter(pl.Series(keep))
    params = {**cfg.lgb_params, "seed": cfg.seed, "metric": "average_precision"}
    dtr = lgb.Dataset(tr.select(cols).to_numpy(), tr["y"].to_numpy())
    dva = lgb.Dataset(va.select(cols).to_numpy(), va["y"].to_numpy(), reference=dtr)
    return lgb.train(
        params, dtr, num_boost_round=1000, valid_sets=[dva],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )


def _logit(booster: lgb.Booster, df: pl.DataFrame, cols: list[str]) -> np.ndarray:
    """Raw score (log-odds). Article 2 calibrates on this scale, never on probabilities."""
    return booster.predict(df.select(cols).to_numpy(), num_iteration=booster.best_iteration,
                           raw_score=True).astype(np.float64)


MODEL_NAME = {"all": "lightgbm", "act_tgt": "lightgbm_act_tgt", "act": "lightgbm_act"}
EXPORT_SPLITS = ("val", "gap", "test")


def run(tab: pl.DataFrame, ldef: LabelDef, cfg: E11Config, eval_split: str = "test") -> dict:
    """Train each arm per target; score eval_split; paired bootstrap + Holm."""
    all_cols = [c for c in tab.columns if c.startswith(("act__", "d__"))]
    scored = []
    for target in ldef.targets:
        t = tab.filter(pl.col("target") == target)
        tr, va = t.filter(pl.col("split") == "train"), t.filter(pl.col("split") == "val")
        ev = t.filter(pl.col("split") == eval_split)
        if eval_split == "val":
            # tuning phase: never touch val labels for early stopping; use the last train
            # origin instead, purged so inner-train label windows end before it starts
            last = tr["origin"].max()
            va = tr.filter(pl.col("origin") == last)
            tr = tr.filter(pl.col("origin") + cfg.win.H <= last)
        out_rows = t.filter(pl.col("split").is_in(list(EXPORT_SPLITS))) if eval_split == "test" else ev
        logits = {}
        for arm, blocks in ARMS.items():
            cols = columns_for(all_cols, target, blocks)
            logits[arm] = _logit(_fit(tr, va, cols, cfg), out_rows, cols)
        scored.append(out_rows.select("user_id", "target", "origin", "split", "y", "y_confirmed")
                      .with_columns([pl.Series(f"s_{arm}", z) for arm, z in logits.items()]))
    allsc = pl.concat(scored)
    export = pl.concat([
        allsc.select(
            pl.col("user_id").cast(pl.Int64), pl.col("target").cast(pl.Utf8), "origin",
            pl.col("split").cast(pl.Utf8), pl.lit(MODEL_NAME[arm]).alias("model"),
            pl.lit(cfg.seed, dtype=pl.Int32).alias("seed"),
            pl.col(f"s_{arm}").cast(pl.Float64).alias("logit"),
            pl.col("y").cast(pl.Int8).alias("label_strict"),
            pl.col("y_confirmed").cast(pl.Int8).alias("label_confirmed"),
            pl.lit(cfg.neg_w, dtype=pl.Float64).alias("neg_w"),
        )
        for arm in ARMS
    ])
    scored = [allsc.filter(pl.col("split") == eval_split)]
    sc = pl.concat(scored)
    out: dict = {"eval_split": eval_split, "n_rows": sc.height, "prevalence": float(sc["y"].mean())}
    out["ap"] = {arm: grouped_ap(sc, f"s_{arm}") for arm in ARMS}
    out["ap_by_target"] = {
        tg: {arm: grouped_ap(sc.filter(pl.col("target") == tg), f"s_{arm}") for arm in ARMS}
        for tg in ldef.targets
    }
    res = [paired_bootstrap(sc, f"s_{a}", f"s_{b}", cfg.n_boot, cfg.seed) for a, b in COMPARISONS]
    adj = holm([r.p_value for r in res])
    out["comparisons"] = [
        {"a": a, "b": b, **r.__dict__, "p_holm": p}
        for (a, b), r, p in zip(COMPARISONS, res, adj)
    ]
    out["primary"] = out["comparisons"][-1]
    out["_scored"] = sc
    out["_export"] = export
    return out
