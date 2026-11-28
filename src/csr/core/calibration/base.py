"""Calibrator protocol and numerically safe sigmoid / logit."""
from __future__ import annotations

from typing import Protocol

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def logit(p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p) - np.log1p(-p)


class Calibrator(Protocol):
    """fit on (logit, y) from validation origins only; predict returns probabilities."""

    name: str

    def fit(self, z: np.ndarray, y: np.ndarray) -> Calibrator: ...

    def predict(self, z: np.ndarray) -> np.ndarray: ...

    def params(self) -> dict: ...
