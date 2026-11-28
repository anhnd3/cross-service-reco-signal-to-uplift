"""Turn an article-1 export (or the synthetic stand-in) into the arrays every E2.x needs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl


@dataclass
class DecisionFrame:
    df: pl.DataFrame
    z: np.ndarray            # logit after negative-sampling correction
    y: np.ndarray            # strict label of article 1
    target: np.ndarray       # str
    origin: np.ndarray       # datetime64
    split: np.ndarray        # "val" / "gap" / "test"
    user: np.ndarray         # 0..n_users-1
    user_origin: np.ndarray  # key for top-K per user
    target_origin: np.ndarray

    @classmethod
    def from_export(cls, df: pl.DataFrame) -> DecisionFrame:
        if df.height == 0:
            raise ValueError("empty export frame: check the model and seed filters")
        if df.select(pl.struct("user_id", "target", "origin").is_duplicated().any()).item():
            raise ValueError("several rows per (user, target, origin): filter to one model and one seed")
        zcol = "logit_corrected" if "logit_corrected" in df.columns else "logit"
        user = np.unique(df["user_id"].to_numpy(), return_inverse=True)[1]
        origin = df["origin"].to_numpy()
        o_code = np.unique(origin, return_inverse=True)[1]
        t_code = np.unique(df["target"].to_numpy(), return_inverse=True)[1]
        n_o = o_code.max() + 1
        return cls(
            df=df,
            z=df[zcol].to_numpy().astype(float),
            y=df["label_strict"].to_numpy().astype(float),
            target=df["target"].to_numpy(),
            origin=origin,
            split=df["split"].to_numpy(),
            user=user,
            user_origin=user * n_o + o_code,
            target_origin=t_code * n_o + o_code,
        )

    def mask(self, split: str) -> np.ndarray:
        return self.split == split

    @property
    def targets(self) -> list[str]:
        return sorted(set(self.target.tolist()))
