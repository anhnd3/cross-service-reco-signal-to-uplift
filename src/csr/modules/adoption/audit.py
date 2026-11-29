"""Algebraic redundancy audit of a feature matrix (plan section 5.2).

Reports: constant columns, numerical rank, pairs with |rho| > 0.99, and the exact identity
``act total = target total + sum of source totals`` per window (the reason arm Q3 adds explicit
non-target volume: it is a linear function of columns already in Q2 / Q4).
"""
from __future__ import annotations

import numpy as np
import polars as pl


def redundancy_audit(x: np.ndarray, cols: list[str], max_rows: int = 200_000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    if len(x) > max_rows:
        x = x[rng.choice(len(x), max_rows, replace=False)]
    z = np.nan_to_num(x.astype(np.float64), nan=0.0)
    sd = z.std(0)
    const = [c for c, s in zip(cols, sd, strict=True) if s == 0]
    keep = np.flatnonzero(sd > 0)
    zs = (z[:, keep] - z[:, keep].mean(0)) / sd[keep]
    rank = int(np.linalg.matrix_rank(zs, tol=1e-8 * max(zs.shape))) if len(keep) else 0
    pairs = []
    if len(keep) > 1:
        corr = np.corrcoef(zs, rowvar=False)
        iu = np.triu_indices_from(corr, k=1)
        hi = np.flatnonzero(np.abs(corr[iu]) > 0.99)
        names = [cols[i] for i in keep]
        pairs = [(names[iu[0][h]], names[iu[1][h]], round(float(corr[iu][h]), 4)) for h in hi]
    return {"n_cols": len(cols), "n_const": len(const), "const": const[:20], "rank": rank,
            "non_const": len(keep), "rank_deficiency": int(len(keep) - rank),
            "n_pairs_abs_rho_gt_0.99": len(pairs), "pairs_head": pairs[:15]}


def volume_identity(frames: dict[str, pl.DataFrame], windows: tuple[int, ...], domains: tuple[str, ...], tdom: str) -> dict:
    """Max abs violation of act__n_kd == tgt__n_kd + sum(srcvol__{d}__n_kd) over users, per window (0 = exact)."""
    j = frames["act"].join(frames["tgt"], on="user_id").join(frames["srcvol"], on="user_id")
    out = {}
    for k in windows:
        src = pl.sum_horizontal([pl.col(f"srcvol__{d}__n_{k}d") for d in domains if d != tdom])
        out[f"{k}d"] = float(j.select((pl.col(f"act__n_{k}d") - pl.col(f"tgt__n_{k}d") - src).abs().max()).item())
    return out
