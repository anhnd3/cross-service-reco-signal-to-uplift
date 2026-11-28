"""Field-aware calibration: one calibrator per group (target, or target x activity decile),
with a pooled fallback for groups that have too few positives (Pan et al., WWW 2020)."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from csr.core.calibration.base import Calibrator


@dataclass
class PerGroup:
    make: Callable[[], Calibrator]
    min_pos: int = 200
    name: str = "per_group"
    pooled: Calibrator | None = field(default=None, repr=False)
    by_group: dict = field(default_factory=dict, repr=False)

    def fit(self, z: np.ndarray, y: np.ndarray, groups: np.ndarray) -> PerGroup:
        z, y, groups = np.asarray(z, float), np.asarray(y, float), np.asarray(groups)
        self.pooled = self.make().fit(z, y)
        self.by_group = {}
        for g in np.unique(groups):
            m = groups == g
            if y[m].sum() >= self.min_pos and (1 - y[m]).sum() >= self.min_pos:
                self.by_group[g] = self.make().fit(z[m], y[m])
        return self

    def predict(self, z: np.ndarray, groups: np.ndarray) -> np.ndarray:
        assert self.pooled is not None, "fit first"
        z, groups = np.asarray(z, float), np.asarray(groups)
        out = self.pooled.predict(z)
        for g, cal in self.by_group.items():
            m = groups == g
            if m.any():
                out[m] = cal.predict(z[m])
        return out

    def params(self) -> dict:
        return {"groups_fitted": [str(g) for g in self.by_group], "min_pos": self.min_pos}
