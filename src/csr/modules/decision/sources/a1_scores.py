"""Read the frozen scores exported by article 1 and check the contract before anything runs.

Contract (artifacts/runs/<a1_run_id>/preds.parquet), one row per (user, target, origin, model, seed):
user_id i64, target str, origin datetime, split {train,val,gap,test}, model str, seed i32,
logit f64 (raw score, not a probability), label_strict i8, label_confirmed i8, neg_w f64 in (0, 1].
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

REQUIRED = {
    "user_id": pl.Int64, "target": pl.Utf8, "split": pl.Utf8, "model": pl.Utf8,
    "logit": pl.Float64, "label_strict": pl.Int8, "neg_w": pl.Float64,
}


def correct_negative_sampling(logit: np.ndarray, neg_w: np.ndarray) -> np.ndarray:
    """Keeping a fraction w of negatives multiplies the odds by 1/w, so logit_true = logit + ln w."""
    return np.asarray(logit, float) + np.log(np.asarray(neg_w, float))


def check_inputs(df: pl.DataFrame, required_splits: tuple[str, ...] = ("val", "test")) -> list[str]:
    """Return a list of problems; empty means the export can be used.

    ``required_splits``: article 1 can only score val before its pre-registration is frozen (M1c, M2).
    """
    problems = []
    for col, dtype in REQUIRED.items():
        if col not in df.columns:
            problems.append(f"missing column {col}")
        elif df.schema[col] != dtype:
            problems.append(f"{col} has dtype {df.schema[col]}, expected {dtype}")
    for col in ("origin", "seed"):          # dtype not pinned: Datetime(us|ns), Int32|Int64
        if col not in df.columns:
            problems.append(f"missing column {col}")
    if problems:
        return problems
    if not df["logit"].is_finite().all():
        problems.append("logit has NaN or inf")
    if df["logit"].min() >= 0.0 and df["logit"].max() <= 1.0:
        problems.append("logit looks like a probability in [0, 1]; export raw_score=True")
    if not ((df["neg_w"] > 0) & (df["neg_w"] <= 1)).all():
        problems.append("neg_w outside (0, 1]")
    splits = set(df["split"].unique().to_list())
    for s in required_splits:
        if s not in splits:
            problems.append(f"no rows for split={s}")
    if df.group_by(["user_id", "target", "origin", "model", "seed"]).len()["len"].max() > 1:
        problems.append("duplicate (user, target, origin, model, seed) rows")
    return problems


def load_scores(run_dir: Path, model: str | None = None) -> pl.DataFrame:
    df = pl.read_parquet(Path(run_dir) / "preds.parquet")
    problems = check_inputs(df)
    if problems:
        raise ValueError("article-1 export failed the contract: " + "; ".join(problems))
    if model is not None:
        df = df.filter(pl.col("model") == model)
    return df.with_columns(
        pl.Series("logit_corrected", correct_negative_sampling(df["logit"].to_numpy(), df["neg_w"].to_numpy()))
    )
