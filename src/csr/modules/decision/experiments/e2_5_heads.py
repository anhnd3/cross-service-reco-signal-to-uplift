"""E2.5 (H-D3): does an RLCD-style objective beat cross-entropy once both are temperature-scaled?

Same frozen inputs, same head, same early stopping; only the objective changes. ECE is always
reported before and after temperature scaling fit on validation (Deka 2026 found the raw-ECE gap
of policy-gradient objectives disappears after scaling). The decision metric is NU-area of the
Bayes rule on the scaled probabilities.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import numpy as np

from csr.core.calibration import Temperature
from csr.core.decision.rules import bayes_threshold
from csr.core.decision.utility import normalized_utility, nu_area, r_grid
from csr.core.eval.calibration import ece, log_loss, smooth_ece
from csr.core.eval.metrics import pr_auc
from csr.modules.decision.heads.rlcd import DecisionHead, HeadConfig


@dataclass
class E25Config:
    objectives: tuple[str, ...] = ("ce", "rlcd", "pg_loo")
    seeds: tuple[int, ...] = (0, 1, 2)
    head: HeadConfig = field(default_factory=HeadConfig)
    fractions: tuple[float, float] = (0.6, 0.2)   # train, val; the rest is test


def _split(n: int, fr: tuple[float, float], seed: int = 123) -> tuple[np.ndarray, ...]:
    idx = np.random.default_rng(seed).permutation(n)
    a, b = int(fr[0] * n), int((fr[0] + fr[1]) * n)
    return idx[:a], idx[a:b], idx[b:]


def evaluate(p: np.ndarray, y: np.ndarray) -> dict:
    grid = r_grid()
    nu = [normalized_utility(bayes_threshold(p, r), y, r) for r in grid]
    return {"log_loss": log_loss(y, p), "ece_q15": ece(y, p), "smooth_ece": smooth_ece(y, p),
            "ap": pr_auc(y, p), "nu_area": nu_area(np.asarray(nu))}


def run(X: np.ndarray, y: np.ndarray, cfg: E25Config = E25Config(), p_true: np.ndarray | None = None) -> dict:
    tr, va, te = _split(len(y), cfg.fractions)
    out: dict = {"config": asdict(cfg), "by_objective": {}}
    if p_true is not None:
        out["oracle"] = evaluate(p_true[te], y[te])
    for obj in cfg.objectives:
        rows = []
        for seed in cfg.seeds:
            head = DecisionHead(replace(cfg.head, objective=obj, seed=seed))
            head.fit(X[tr], y[tr], X[va], y[va])
            z_va, z_te = head.logit(X[va]), head.logit(X[te])
            ts = Temperature().fit(z_va, y[va])
            raw, scaled = evaluate(1 / (1 + np.exp(-z_te)), y[te]), evaluate(ts.predict(z_te), y[te])
            rows.append({"seed": seed, "epochs": len(head.history), "T": ts.T, "raw": raw, "scaled": scaled})
        mean = {stage: {k: float(np.mean([r[stage][k] for r in rows])) for k in rows[0][stage]}
                for stage in ("raw", "scaled")}
        out["by_objective"][obj] = {"runs": rows, "mean": mean}
    return out

