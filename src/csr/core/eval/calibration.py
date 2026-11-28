"""Calibration metrics for rare positives.

- log_loss, brier: strictly proper scores (lower is better).
- ece: expected calibration error with equal-mass (quantile) bins by default.
- smooth_ece: kernel-smoothed ECE (Blasiok & Nakkiran, ICLR 2024) with a reflected
  Gaussian kernel and the fixed-point bandwidth sigma* = smECE(sigma*).
- reliability_pav / corp_decomposition: CORP reliability diagram (Dimitriadis, Gneiting
  & Jordan, PNAS 2021). Any proper score S splits as S = MCB - DSC + UNC.

All functions take y in {0, 1} and probabilities p in [0, 1]; optional weights w are
integer multiplicities from the cluster bootstrap.
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression

EPS = 1e-12
_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy < 2 fallback


def _w(y: np.ndarray, w: np.ndarray | None) -> np.ndarray:
    return np.ones(len(y), dtype=float) if w is None else np.asarray(w, dtype=float)


def log_loss(y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> float:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = np.asarray(y, float)
    w = _w(y, w)
    return float(-(w * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum() / w.sum())


def brier(y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    w = _w(y, w)
    return float((w * (p - y) ** 2).sum() / w.sum())


def ece(
    y: np.ndarray,
    p: np.ndarray,
    n_bins: int = 15,
    strategy: str = "quantile",
    w: np.ndarray | None = None,
) -> float:
    """Sum over bins of (bin weight share) * |mean(y) - mean(p)|.

    strategy="quantile" gives equal-mass bins, which is what rare positives need: with
    equal-width bins almost every prediction lands in the first bin.
    """
    y, p = np.asarray(y, float), np.asarray(p, float)
    w = _w(y, w)
    if strategy == "quantile":
        order = np.argsort(p, kind="stable")
        cw = np.cumsum(w[order])
        edges = np.searchsorted(cw, np.linspace(0, cw[-1], n_bins + 1)[1:-1], side="right")
        bins = np.empty(len(p), dtype=int)
        bins[order] = np.searchsorted(edges, np.arange(len(p)), side="right")
    elif strategy == "uniform":
        bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    else:
        raise ValueError(strategy)
    tot = w.sum()
    out = 0.0
    for b in np.unique(bins):
        m = bins == b
        wb = w[m].sum()
        if wb == 0:
            continue
        out += wb / tot * abs((w[m] * y[m]).sum() / wb - (w[m] * p[m]).sum() / wb)
    return float(out)


def _reflected_kernel_matrix(grid: np.ndarray, centers: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian kernel reflected at 0 and 1, so mass near the edges is not lost."""
    def phi(d: np.ndarray) -> np.ndarray:
        return np.exp(-0.5 * (d / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))

    g, c = grid[:, None], centers[None, :]
    return phi(g - c) + phi(g + c) + phi(g - (2 - c))


def smooth_ece_at(y: np.ndarray, p: np.ndarray, sigma: float, n_grid: int = 512,
                  n_hist: int = 2048) -> float:
    """smECE_sigma = integral over t in [0,1] of |(1/n) sum_i K_sigma(t, p_i) (y_i - p_i)| dt.

    Predictions are histogrammed into n_hist bins first, so cost does not grow with n.
    """
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 0.0, 1.0)
    edges = np.linspace(0, 1, n_hist + 1)
    idx = np.minimum(np.searchsorted(edges, p, side="right") - 1, n_hist - 1)
    resid = np.bincount(idx, weights=y - p, minlength=n_hist) / len(p)
    centers = (edges[:-1] + edges[1:]) / 2
    grid = np.linspace(0, 1, n_grid)
    smoothed = _reflected_kernel_matrix(grid, centers, sigma) @ resid
    return float(_trapezoid(np.abs(smoothed), grid))


def smooth_ece(y: np.ndarray, p: np.ndarray, tol: float = 1e-4) -> float:
    """Fixed point sigma* = smECE_{sigma*}, found by bisection (smECE decreases in sigma)."""
    lo, hi = 1e-4, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if smooth_ece_at(y, p, mid) > mid:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return float((lo + hi) / 2)


def reliability_pav(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """CORP reliability curve: isotonic (PAV) regression of y on p. Returns (p_sorted, cep)."""
    order = np.argsort(p, kind="stable")
    ps, ys = np.asarray(p, float)[order], np.asarray(y, float)[order]
    cep = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit_transform(ps, ys)
    return ps, cep


def corp_decomposition(y: np.ndarray, p: np.ndarray, score: str = "brier") -> dict[str, float]:
    """S(p) = MCB - DSC + UNC for the mean proper score S (brier or log).

    MCB = S(p) - S(recalibrated p), DSC = S(climatology) - S(recalibrated p), UNC = S(climatology).
    """
    f = brier if score == "brier" else log_loss
    y = np.asarray(y, float)
    order = np.argsort(p, kind="stable")
    cep = np.empty(len(p))
    cep[order] = reliability_pav(y, p)[1]
    s_p, s_c = f(y, p), f(y, cep)
    s_r = f(y, np.full(len(y), y.mean()))
    return {"score": s_p, "MCB": s_p - s_c, "DSC": s_r - s_c, "UNC": s_r}


def calibration_report(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Everything E2.1 logs per (model, calibrator, target, origin)."""
    prev = float(np.mean(y))
    e = ece(y, p)
    return {
        "prevalence": prev,
        "mean_p": float(np.mean(p)),
        "log_loss": log_loss(y, p),
        "brier": brier(y, p),
        "ece_q15": e,
        "ece_over_prev": e / prev if prev > 0 else float("nan"),
        "smooth_ece": smooth_ece(y, p),
        **{f"corp_{k}": v for k, v in corp_decomposition(y, p, "log").items()},
    }
