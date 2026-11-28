"""Net utility of a show/no-show policy. Shared by article 2 (score = p) and article 3 (score = tau).

Two parametrisations of the same economics:

* Per decision (article 2): a correct show earns b, a wrong show costs c, r = c / b.
  U = b TP - c FP, and the Bayes rule is p > p* = c / (b + c) = r / (1 + r).
* Per show (article 3): every show costs c_show, every adoption credited to the show is worth v.
  U = v G - c_show S. The mapping is v = b + c and c_show = c, so k = c_show / v = p*.

Everything is computed through net_value(show, gain, k) = sum w * show * (gain - k), which is U / v.
`gain` is y for attributed utility, the true tau on synthetic data, or an unbiased pseudo-outcome
(see incremental.py) for incremental utility on randomized data. Article 2 reports
NU = (1 + r) * net_value(show, y, p*(r)) / P, which equals decision-curve net benefit / prevalence.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np


def p_star(r: float | np.ndarray) -> float | np.ndarray:
    """Bayes threshold for show iff p > c / (b + c) = r / (1 + r)."""
    r = np.asarray(r, float)
    out = r / (1.0 + r)
    return float(out) if out.ndim == 0 else out


def k_from_vc(v: float, c_show: float) -> float:
    """Per-show economics -> threshold on the probability (or tau) scale: k = c_show / v."""
    return c_show / v


def r_from_vc(v: float, c_show: float) -> float:
    """Per-show economics -> article 2 cost ratio: b = v - c_show, c = c_show, r = c / b."""
    if v <= c_show:
        raise ValueError("v must exceed the per-show cost, otherwise no show can pay off")
    return c_show / (v - c_show)


def r_grid(n: int = 20, lo: float = 0.01, hi: float = 0.5) -> np.ndarray:
    return np.geomspace(lo, hi, n)


def net_value(show: np.ndarray, gain: np.ndarray, k: float, w: np.ndarray | None = None) -> float:
    """U / v = sum w * show * (gain - k). Score-agnostic: `show` can come from p, tau or any rule."""
    show, gain = np.asarray(show, bool), np.asarray(gain, float)
    w = np.ones(len(gain)) if w is None else np.asarray(w, float)
    return float((w * show * (gain - k)).sum())


def utility(show: np.ndarray, y: np.ndarray, r: float, w: np.ndarray | None = None) -> float:
    """Article 2 units (b = 1): sum w * show * (y - r (1 - y)) = (1 + r) * net_value(show, y, p*)."""
    return (1.0 + r) * net_value(show, y, p_star(r), w)


def normalized_utility(show: np.ndarray, y: np.ndarray, r: float, w: np.ndarray | None = None) -> float:
    w_ = np.ones(len(y)) if w is None else np.asarray(w, float)
    pos = float((w_ * np.asarray(y, float)).sum())
    return utility(show, y, r, w) / pos if pos > 0 else float("nan")


def value_utility(show: np.ndarray, y: np.ndarray, r: float, b_rel: np.ndarray) -> float:
    """Heterogeneous value (E2.9): a correct show earns b_rel (value relative to the reference
    service), a wrong show costs r. Normalised by the value of all positives."""
    show, y, b_rel = np.asarray(show, bool), np.asarray(y, float), np.asarray(b_rel, float)
    total = float((y * b_rel).sum())
    return float((show * (y * b_rel - r * (1.0 - y))).sum()) / total if total > 0 else float("nan")


def _per_group(fn: Callable[[np.ndarray], float], n: int, groups: np.ndarray | None) -> float:
    if groups is None:
        return fn(np.ones(n, bool))
    return float(np.nanmean([fn(groups == g) for g in np.unique(groups)]))


def nu_curve(decide, y: np.ndarray, grid: np.ndarray, groups: np.ndarray | None = None) -> np.ndarray:
    """decide(r) -> boolean show mask. With groups (origins), NU is computed per group and
    averaged with equal weight, as in the primary metric."""
    y = np.asarray(y, float)
    out = np.empty(len(grid))
    for i, r in enumerate(grid):
        show = np.asarray(decide(r), bool)
        out[i] = _per_group(lambda m: normalized_utility(show[m], y[m], r), len(y), groups)
    return out


def value_curve(decide, gain: np.ndarray, ks: np.ndarray, groups: np.ndarray | None = None,
                w: np.ndarray | None = None, per_unit: bool = True) -> np.ndarray:
    """Article 3's sweep over k = c / v: decide(k) -> show mask, scored by net_value(show, gain, k).

    per_unit=True divides by the number of rows, so the value is "per user of the population",
    the scale of an IPW policy value. With groups, groups are averaged with equal weight.
    """
    gain = np.asarray(gain, float)
    w_ = np.ones(len(gain)) if w is None else np.asarray(w, float)
    out = np.empty(len(ks))
    for i, k in enumerate(ks):
        show = np.asarray(decide(k), bool)

        def one(m, show=show, k=k):
            v = net_value(show[m], gain[m], k, w_[m])
            return v / m.sum() if per_unit else v

        out[i] = _per_group(one, len(gain), groups)
    return out


def nu_area(curve: np.ndarray) -> float:
    """Primary scalar: mean NU over the log-spaced r grid."""
    return float(np.mean(curve))


class Sweep(NamedTuple):
    cut: np.ndarray     # show iff score > cut; cut[0] = +inf is "show nobody"
    value: np.ndarray   # net_value of that show set
    n_show: np.ndarray  # number of rows shown


def threshold_sweep(score: np.ndarray, gain: np.ndarray, k: float, w: np.ndarray | None = None) -> Sweep:
    """Net value of `score > cut` for every distinct cut, in O(n log n).

    Cuts sit halfway between consecutive distinct scores, so a cut chosen on validation does not
    sit exactly on a validation point. Used for D1t (tuned raw-score threshold), for article 3's
    top-q and q*(k) (q = n_show / n), and for regret against the best cut in hindsight.
    """
    s, g = np.asarray(score, float), np.asarray(gain, float)
    w = np.ones(len(s)) if w is None else np.asarray(w, float)
    order = np.argsort(-s, kind="stable")
    s_sorted = s[order]
    cum = np.cumsum((w * (g - k))[order])
    last = np.r_[np.flatnonzero(s_sorted[1:] != s_sorted[:-1]), len(s) - 1]
    nxt = np.r_[s_sorted[last[:-1] + 1], -np.inf]
    cut = np.where(np.isfinite(nxt), (s_sorted[last] + nxt) / 2.0, -np.inf)
    return Sweep(np.r_[np.inf, cut], np.r_[0.0, cum[last]], np.r_[0, last + 1])


def best_cut(sweep: Sweep) -> float:
    """Cut with the highest net value; ties go to the smaller show set (first in the sweep)."""
    return float(sweep.cut[int(np.argmax(sweep.value))])


class NUAreaBoot:
    """NU-area under user-cluster resampling, computed as matrix products over per-user sums.

    Decisions are fixed before the bootstrap (every rule is fit on validation only), so a
    replicate only reweights test rows by how often their user was drawn. Groups are test
    origins, averaged with equal weight as in the primary metric.
    """

    def __init__(self, y: np.ndarray, grid: np.ndarray, user_idx: np.ndarray, groups: np.ndarray):
        self.y = np.asarray(y, float)
        self.grid = np.asarray(grid, float)
        self.u = np.asarray(user_idx, int)
        self.n_users = int(self.u.max()) + 1
        self.g = np.unique(groups, return_inverse=True)[1]
        self.n_groups = int(self.g.max()) + 1
        self._cell = self.g * self.n_users + self.u
        self.P = self._sum(self.y)                                    # (G, U) positives

    def _sum(self, v: np.ndarray) -> np.ndarray:
        size = self.n_groups * self.n_users
        return np.bincount(self._cell, weights=v, minlength=size).reshape(self.n_groups, self.n_users)

    def contrib(self, shows: np.ndarray) -> np.ndarray:
        """shows: (R, n) masks, or (n,) when the rule ignores r. Returns (R, G, U) utility sums."""
        shows = np.asarray(shows, bool)
        if shows.ndim == 1:
            shows = np.broadcast_to(shows, (len(self.grid), len(self.y)))
        return np.stack([self._sum(shows[i] * (self.y - r * (1.0 - self.y)))
                         for i, r in enumerate(self.grid)])

    def area(self, C: np.ndarray, M: np.ndarray | None = None) -> np.ndarray:
        """NU-area for multiplicity matrix M (U, B); M=None gives the point estimate."""
        M = np.ones((self.n_users, 1)) if M is None else M
        R, G, U = C.shape
        num = (C.reshape(R * G, U) @ M).reshape(R, G, -1)
        den = self.P @ M
        with np.errstate(invalid="ignore", divide="ignore"):
            nu = num / den[None]
        return np.nanmean(nu, axis=1).mean(axis=0)

    def curve(self, C: np.ndarray) -> np.ndarray:
        """NU at each r, averaged over groups (point estimate)."""
        with np.errstate(invalid="ignore", divide="ignore"):
            nu = C.sum(axis=2) / self.P.sum(axis=1)[None]
        return np.nanmean(nu, axis=1)
