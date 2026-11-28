"""Utility of a policy on randomized data (E2.8 in article 2, E3.7 in article 3).

Same economics as utility.py in the per-show form U = v G - c_show S, with v = b + c and
c_show = c, so the threshold k = c_show / v equals p*. Values are per user of the population, in
units of v. Attributed utility credits every treated adopter that was shown (what the outcome
model of article 2 believes); incremental utility credits only adoptions the show caused.
Both use the randomized assignment T with known e = P(T = 1).
"""
from __future__ import annotations

import numpy as np

from csr.core.decision.utility import net_value


def ipw_gain(t: np.ndarray, y: np.ndarray, e: float) -> np.ndarray:
    """Unbiased pseudo-outcome for tau(x): E[T Y / e - (1 - T) Y / (1 - e) | x] = tau(x)."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    return t * y / e - (1.0 - t) * y / (1.0 - e)


def incremental_utility(show: np.ndarray, t: np.ndarray, y: np.ndarray, e: float, k: float) -> float:
    """IPW estimate of E[show(x) (tau(x) - k)]: value created by the policy, per user."""
    return net_value(show, ipw_gain(t, y, e), k) / len(np.asarray(y))


def attributed_utility(show: np.ndarray, t: np.ndarray, y: np.ndarray, e: float, k: float) -> float:
    """IPW estimate of E[show(x) (mu_1(x) - k)]: the value an outcome model would claim."""
    t = np.asarray(t, float)
    return net_value(show, y, k, w=t / e) / len(t)


def organic_rate(show: np.ndarray, t: np.ndarray, y: np.ndarray) -> float:
    """Adoption rate of the selected users when NOT shown: the share of sure things."""
    m = np.asarray(show, bool) & (np.asarray(t) == 0)
    return float(np.asarray(y, float)[m].mean()) if m.any() else float("nan")
