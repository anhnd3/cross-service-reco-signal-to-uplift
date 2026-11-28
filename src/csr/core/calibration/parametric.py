"""Parametric calibrators on the logit scale: identity, Platt, temperature, beta."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from csr.core.calibration.base import sigmoid


def _nll(y: np.ndarray, z: np.ndarray) -> float:
    # mean binary log loss written on the logit scale: log(1 + e^z) - y z
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


@dataclass
class Identity:
    name: str = "identity"

    def fit(self, z: np.ndarray, y: np.ndarray) -> Identity:
        return self

    def predict(self, z: np.ndarray) -> np.ndarray:
        return sigmoid(z)

    def params(self) -> dict:
        return {}


@dataclass
class Platt:
    """p = sigmoid(A z + B), fit by L-BFGS on Platt's smoothed targets.

    Same objective as sklearn's _sigmoid_calibration (which reports a = -A, b = -B).
    With millions of rows the target smoothing is negligible.
    """

    name: str = "platt"
    A: float = 1.0
    B: float = 0.0

    def fit(self, z: np.ndarray, y: np.ndarray) -> Platt:
        z, y = np.asarray(z, float), np.asarray(y, float)
        n1 = float(y.sum())
        n0 = len(y) - n1
        t = np.where(y > 0, (n1 + 1) / (n1 + 2), 1 / (n0 + 2))

        def f(ab: np.ndarray) -> tuple[float, np.ndarray]:
            s = ab[0] * z + ab[1]
            q = sigmoid(s)
            loss = np.sum(np.logaddexp(0.0, s) - t * s)
            g = q - t
            return float(loss), np.array([np.sum(g * z), np.sum(g)])

        x0 = np.array([1.0, np.log((n1 + 1) / (n0 + 1))])
        res = minimize(f, x0, jac=True, method="L-BFGS-B",
                       options={"gtol": 1e-8, "ftol": 64 * np.finfo(float).eps})
        self.A, self.B = float(res.x[0]), float(res.x[1])
        return self

    def predict(self, z: np.ndarray) -> np.ndarray:
        return sigmoid(self.A * np.asarray(z, float) + self.B)

    def params(self) -> dict:
        return {"A": self.A, "B": self.B}


@dataclass
class Temperature:
    """p = sigmoid(z / T). One parameter: fixes over- or under-confidence, not base-rate shift."""

    name: str = "temperature"
    T: float = 1.0

    def fit(self, z: np.ndarray, y: np.ndarray) -> Temperature:
        z, y = np.asarray(z, float), np.asarray(y, float)
        res = minimize_scalar(lambda lt: _nll(y, z / np.exp(lt)), bounds=(-4.0, 4.0),
                              method="bounded", options={"xatol": 1e-6})
        self.T = float(np.exp(res.x))
        return self

    def predict(self, z: np.ndarray) -> np.ndarray:
        return sigmoid(np.asarray(z, float) / self.T)

    def params(self) -> dict:
        return {"T": self.T}


@dataclass
class Beta:
    """Beta calibration (Kull et al., AISTATS 2017): logit p' = a ln p - b ln(1-p) + c, a, b >= 0.

    a = b = 1, c = 0 is the identity, so a calibrated input stays put.
    """

    name: str = "beta"
    coef: list[float] = field(default_factory=lambda: [1.0, 1.0, 0.0])

    @staticmethod
    def _feats(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = np.asarray(z, float)
        ln_p = -np.logaddexp(0.0, -z)          # ln sigmoid(z)
        neg_ln_1mp = np.logaddexp(0.0, z)      # -ln(1 - sigmoid(z))
        return ln_p, neg_ln_1mp

    def fit(self, z: np.ndarray, y: np.ndarray) -> Beta:
        y = np.asarray(y, float)
        f1, f2 = self._feats(z)

        def f(v: np.ndarray) -> tuple[float, np.ndarray]:
            s = v[0] * f1 + v[1] * f2 + v[2]
            g = sigmoid(s) - y
            loss = np.mean(np.logaddexp(0.0, s) - y * s)
            return float(loss), np.array([np.mean(g * f1), np.mean(g * f2), np.mean(g)])

        res = minimize(f, np.array([1.0, 1.0, 0.0]), jac=True, method="L-BFGS-B",
                       bounds=[(0.0, None), (0.0, None), (None, None)])
        self.coef = [float(c) for c in res.x]
        return self

    def predict(self, z: np.ndarray) -> np.ndarray:
        f1, f2 = self._feats(z)
        a, b, c = self.coef
        return sigmoid(a * f1 + b * f2 + c)

    def params(self) -> dict:
        return {"a": self.coef[0], "b": self.coef[1], "c": self.coef[2]}
