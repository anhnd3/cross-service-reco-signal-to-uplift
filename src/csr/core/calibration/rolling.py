"""Rolling recalibration under label delay (D2r).

At decision origin t_k, only origins whose label window has closed (t + H <= t_k) may be
used to fit the calibrator. Anything else leaks future labels into the decision.
"""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta

import numpy as np

from csr.core.calibration.base import Calibrator


def closed_origins(all_origins: list[datetime], t_k: datetime, horizon: timedelta) -> list[datetime]:
    return sorted(o for o in all_origins if o + horizon <= t_k)


def rolling_predict(
    make: Callable[[], Calibrator],
    z: np.ndarray,
    y: np.ndarray,
    origin: np.ndarray,
    decision_origins: list[datetime],
    horizon: timedelta,
    n_fit_origins: int = 1,
) -> tuple[np.ndarray, dict[datetime, list[datetime]]]:
    """For each decision origin, fit on the latest n_fit_origins closed origins and predict.

    Returns probabilities for rows of the decision origins (NaN elsewhere) and, for audit,
    which origins each fit used.
    """
    out = np.full(len(z), np.nan)
    used: dict[datetime, list[datetime]] = {}
    labelled = sorted(set(origin.tolist()))
    for t_k in decision_origins:
        fit_on = closed_origins(labelled, t_k, horizon)[-n_fit_origins:]
        if not fit_on:
            raise ValueError(f"no closed origin before {t_k}")
        assert all(o + horizon <= t_k for o in fit_on)
        m_fit = np.isin(origin, np.array(fit_on, dtype=origin.dtype))
        cal = make().fit(z[m_fit], y[m_fit])
        m_k = origin == t_k
        out[m_k] = cal.predict(z[m_k])
        used[t_k] = fit_on
    return out, used
