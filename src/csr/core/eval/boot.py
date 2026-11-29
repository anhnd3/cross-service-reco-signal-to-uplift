"""Fast paired user-cluster bootstrap on relative AP differences (plan section 6).

Scores are fixed, so each (target, origin) group is sorted once per score column; a replicate only re-weights rows
(integer multiplicity of the row's user) and recomputes a weighted AP with two cumulative sums. All columns and all
row masks share the same resamples, so every difference (ladder step, cohort contrast, interaction) is paired.
The statistic of a pair is ``r = AP_b / AP_a - 1`` and its percentile CI is taken on the replicates of ``r``.
AP follows scikit-learn's definition (tied scores form one threshold) with weights, macro-averaged over groups by weighted positives.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import polars as pl


@dataclass
class _Sorted:
    idx: np.ndarray  # global row ids of one group, sorted by descending score
    last: np.ndarray  # index (within the group) of the last row of each tied-score block


class Boot:
    def __init__(
        self, df: pl.DataFrame, cols: list[str], masks: dict[str, np.ndarray] | None = None
    ):
        """``df``: user_id, target, origin, y and one score column per entry of ``cols``. ``masks``: name -> bool row mask."""
        self.n = df.height
        self.users, inv = np.unique(df["user_id"].to_numpy(), return_inverse=True)
        self.inv = inv.astype(np.int64)
        self.y = df["y"].to_numpy().astype(np.float64)
        self.masks = {"all": np.ones(self.n, bool), **(masks or {})}
        self.groups = [
            np.asarray(r)
            for r in df.with_row_index("_i")
            .group_by(["target", "origin"], maintain_order=True)
            .agg(pl.col("_i"))["_i"]
            .to_list()
        ]
        self.sorted: dict[str, list[_Sorted]] = {}
        for c in cols:
            s = df[c].to_numpy()
            per = []
            for rows in self.groups:
                o = np.argsort(-s[rows], kind="stable")
                ss = s[rows][o]
                per.append(_Sorted(rows[o], np.r_[np.flatnonzero(np.diff(ss) != 0), len(rows) - 1]))
            self.sorted[c] = per

    def _ap(self, col: str, wfull: np.ndarray) -> float:
        vals, wts = [], []
        for g in self.sorted[col]:
            w, y = wfull[g.idx], self.y[g.idx]
            tp = np.cumsum(w * y)
            p = tp[-1]
            if p <= 0:
                continue
            cw = np.cumsum(w)
            cwg = cw[g.last]
            tpg = tp[g.last]
            prec = np.divide(tpg, cwg, out=np.zeros_like(tpg), where=cwg > 0)
            vals.append(float(np.sum(np.diff(np.r_[0.0, tpg / p]) * prec)))
            wts.append(float(p))
        return float(np.average(vals, weights=wts)) if vals else float("nan")

    def _all(self, pairs: list[tuple[str, str]], mult: np.ndarray | None) -> np.ndarray:
        base = np.ones(self.n) if mult is None else mult[self.inv].astype(np.float64)
        cache: dict[str, np.ndarray] = {}
        out = np.empty(len(pairs))
        for i, (m, c) in enumerate(pairs):
            if m not in cache:
                cache[m] = base * self.masks[m]
            out[i] = self._ap(c, cache[m])
        return out

    def run(
        self, pairs: list[tuple[str, str]], n_boot: int, seed: int = 17, threads: int = 8
    ) -> tuple[np.ndarray, np.ndarray]:
        """(point estimates [len(pairs)], replicates [n_boot, len(pairs)]) for (mask, column) pairs."""
        point = self._all(pairs, None)
        u = len(self.users)

        def one(b: int) -> np.ndarray:
            rng = np.random.default_rng([seed, b])
            return self._all(pairs, np.bincount(rng.integers(0, u, u), minlength=u))

        with ThreadPoolExecutor(threads) as ex:
            reps = (
                np.vstack(list(ex.map(one, range(n_boot)))) if n_boot else np.empty((0, len(pairs)))
            )
        return point, reps


def rel_stats(a0: float, b0: float, ra: np.ndarray, rb: np.ndarray) -> dict:
    """r = AP_b / AP_a - 1 with percentile CI (95% and 90%) and two-sided bootstrap p, plus the absolute difference."""
    r0 = b0 / a0 - 1 if a0 else float("nan")
    with np.errstate(divide="ignore", invalid="ignore"):
        r = rb / ra - 1
    if not np.isfinite(r).any():  # stratum without positives: AP is undefined in every replicate
        nan = float("nan")
        return {
            "a": float(a0),
            "b": float(b0),
            "r": r0,
            "r_lo": nan,
            "r_hi": nan,
            "r_lo90": nan,
            "r_hi90": nan,
            "p": nan,
            "delta": nan,
            "delta_lo": nan,
            "delta_hi": nan,
            "undefined": "no positives in the stratum",
        }
    d = rb - ra
    lo, hi = np.nanpercentile(r, [2.5, 97.5])
    lo90, hi90 = np.nanpercentile(r, [5, 95])
    p = max(
        2 * min(np.nanmean(r <= 0), np.nanmean(r >= 0)), 1.0 / (len(r) + 1)
    )  # floor: p is not below one replicate
    dlo, dhi = np.nanpercentile(d, [2.5, 97.5])
    return {
        "a": float(a0),
        "b": float(b0),
        "r": float(r0),
        "r_lo": float(lo),
        "r_hi": float(hi),
        "r_lo90": float(lo90),
        "r_hi90": float(hi90),
        "p": float(min(1.0, p)),
        "delta": float(b0 - a0),
        "delta_lo": float(dlo),
        "delta_hi": float(dhi),
    }
