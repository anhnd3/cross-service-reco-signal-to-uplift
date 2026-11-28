"""Choose the anchor calibrator by leave-one-origin-out log loss on validation origins."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from csr.core.calibration.base import Calibrator
from csr.core.eval.calibration import log_loss


def leave_one_origin_out(
    makers: dict[str, Callable[[], Calibrator]],
    z: np.ndarray,
    y: np.ndarray,
    origin: np.ndarray,
) -> dict[str, float]:
    """Mean held-out log loss per calibrator: fit on all val origins but one, score the rest."""
    out: dict[str, float] = {}
    origins = np.unique(origin)
    if len(origins) < 2:
        raise ValueError("need at least two validation origins")
    for name, make in makers.items():
        losses = []
        for o in origins:
            fit_m, eval_m = origin != o, origin == o
            cal = make().fit(z[fit_m], y[fit_m])
            losses.append(log_loss(y[eval_m], cal.predict(z[eval_m])))
        out[name] = float(np.mean(losses))
    return out


def pick(scores: dict[str, float]) -> str:
    return min(scores, key=scores.get)
