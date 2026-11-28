"""Isotonic calibration (PAV) on the logit scale; monotone, so ranking metrics do not change
except through ties it creates inside flat steps."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.isotonic import IsotonicRegression


@dataclass
class Isotonic:
    name: str = "isotonic"
    _iso: IsotonicRegression | None = field(default=None, repr=False)

    def fit(self, z: np.ndarray, y: np.ndarray) -> Isotonic:
        self._iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self._iso.fit(np.asarray(z, float), np.asarray(y, float))
        return self

    def predict(self, z: np.ndarray) -> np.ndarray:
        assert self._iso is not None, "fit first"
        return self._iso.predict(np.asarray(z, float))

    def params(self) -> dict:
        assert self._iso is not None
        return {"n_steps": len(self._iso.X_thresholds_)}
