"""Post-hoc calibrators shared by articles 2-4 (scores -> probabilities).

Every calibrator takes logits (log-odds scores) because Platt, temperature and beta
work on that scale, and storing probabilities loses precision near 0 and 1.
"""
from csr.core.calibration.base import Calibrator, logit, sigmoid
from csr.core.calibration.field import PerGroup
from csr.core.calibration.isotonic import Isotonic
from csr.core.calibration.parametric import Beta, Identity, Platt, Temperature

REGISTRY = {
    "identity": Identity,
    "platt": Platt,
    "temperature": Temperature,
    "beta": Beta,
    "isotonic": Isotonic,
}

__all__ = [
    "REGISTRY",
    "Beta",
    "Calibrator",
    "Identity",
    "Isotonic",
    "PerGroup",
    "Platt",
    "Temperature",
    "logit",
    "sigmoid",
]
