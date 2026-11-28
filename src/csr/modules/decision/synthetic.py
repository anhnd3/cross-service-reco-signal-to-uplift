"""Synthetic article-1 export with a known truth, for E2.0 and the smoke tests.

Each (user, target, origin) has a true adoption probability. The "model" sees the true logit
through noise (imperfect ranking), then distorts it: overconfident slope kappa and a per-target
offset, like a GBDT whose scores were never calibrated. Test origins can get a base-rate shift
the model never saw (drift). Values b_j differ by target for E2.9.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from csr.core.calibration.base import logit, sigmoid

T0 = datetime(2026, 1, 1)


def day(d: int) -> datetime:
    return T0 + timedelta(days=d)


@dataclass
class SynthConfig:
    n_users: int = 8000
    targets: tuple[str, ...] = ("retail", "marketplace", "offers", "payments")
    base_rate: tuple[float, ...] = (0.03, 0.015, 0.04, 0.01)
    value: tuple[float, ...] = (1.0, 2.5, 0.4, 4.0)       # b_j relative to the reference service
    beta_act: tuple[float, ...] = (0.9, 1.1, 0.7, 1.3)     # how much activity drives adoption
    kappa: float = 1.6                                     # >1: overconfident raw scores
    offset: tuple[float, ...] = (0.8, -0.6, 0.3, 1.2)      # per-target miscalibration (logit)
    noise: float = 0.8                                     # model noise on the true logit
    origins_val: tuple[int, ...] = (154, 161, 168)
    origins_gap: tuple[int, ...] = (175,)
    origins_test: tuple[int, ...] = (182, 189, 196)
    test_odds_shift: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0)  # >1: more adoption in test than val
    seed: int = 7
    extra: dict = field(default_factory=dict)


def generate(cfg: SynthConfig = SynthConfig()) -> pl.DataFrame:
    rng = np.random.default_rng(cfg.seed)
    activity = rng.normal(0, 1, cfg.n_users)
    taste = rng.normal(0, 1, (cfg.n_users, len(cfg.targets)))
    rows = []
    plan = ([("val", o) for o in cfg.origins_val] + [("gap", o) for o in cfg.origins_gap]
            + [("test", o) for o in cfg.origins_test])
    for split, o in plan:
        drift_u = rng.normal(0, 0.3, cfg.n_users)
        for j, tgt in enumerate(cfg.targets):
            true_logit = (logit(np.array(cfg.base_rate[j])) - 0.5
                          + cfg.beta_act[j] * (activity + drift_u) * 0.8 + 0.9 * taste[:, j])
            shift = np.log(cfg.test_odds_shift[j]) if split == "test" else 0.0
            p_true = sigmoid(true_logit + shift)
            y = rng.binomial(1, p_true)
            seen = true_logit + rng.normal(0, cfg.noise, cfg.n_users)   # model never sees the shift
            raw = cfg.kappa * seen + cfg.offset[j]
            rows.append(pl.DataFrame({
                "user_id": np.arange(cfg.n_users, dtype=np.int64),
                "target": [tgt] * cfg.n_users,
                "origin": [day(o)] * cfg.n_users,
                "split": [split] * cfg.n_users,
                "model": ["lightgbm"] * cfg.n_users,
                "seed": np.zeros(cfg.n_users, dtype=np.int32),
                "logit": raw.astype(np.float64),
                "label_strict": y.astype(np.int8),
                "neg_w": np.ones(cfg.n_users),
                "p_true": p_true,
                "b_rel": np.full(cfg.n_users, cfg.value[j]),
            }))
    return pl.concat(rows)


def features_for_head(n: int = 40000, d: int = 12, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frozen-representation stand-in for D4: X, y and the true probability (nonlinear truth)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (n, d))
    true_logit = -3.2 + 1.1 * X[:, 0] - 0.8 * X[:, 1] + 0.9 * np.tanh(2 * X[:, 2]) + 0.6 * X[:, 3] * X[:, 4]
    p = sigmoid(true_logit)
    return X, rng.binomial(1, p).astype(float), p
