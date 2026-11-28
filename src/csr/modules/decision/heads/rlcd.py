"""D4: RLCD-inspired decision head on a frozen representation (numpy, CPU).

One hidden layer MLP -> logit z. Objectives:

- "ce":        cross-entropy only (the log score, already a strictly proper rule)
- "rlcd":      lam * CE + policy-gradient term, as in the released recipe studied by Deka (2026):
               G Gaussian draws on the logit, sigma annealed 0.4 -> 0.1, reward = log score
               + 0.75 * spherical score, advantage = (R - item mean) / std of centred rewards
- "pg_loo":    same, but leave-one-out baseline and no division (unbiased; Deka's fix)
- "rlcd_cost": "rlcd" plus the realised utility of the draw's show/no-show decision at a cost
               ratio r sampled log-uniform per row and fed to the head as an extra input
               (exploratory; the output is then a decision score, not necessarily a probability)

Policy: action a = z + eps, eps ~ N(0, sigma^2), so d log pi(a | z) / dz = eps / sigma^2.
The head is labelled "RLCD-inspired": it reproduces the published description, not the
vendor's training code.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from csr.core.calibration.base import sigmoid

OBJECTIVES = ("ce", "rlcd", "pg_loo", "rlcd_cost")


@dataclass
class HeadConfig:
    objective: str = "ce"
    hidden: int = 64
    lam_ce: float = 1.0
    G: int = 4
    sigma_start: float = 0.4
    sigma_end: float = 0.1
    w_sph: float = 0.75
    log_floor: float = 1e-6
    w_util: float = 1.0
    r_range: tuple[float, float] = (0.01, 0.5)
    lr: float = 3e-3
    epochs: int = 60          # early stopping decides; comparing objectives before convergence is a confound
    batch: int = 1024
    patience: int = 4
    seed: int = 0


def proper_reward(p: np.ndarray, y: np.ndarray, w_sph: float, log_floor: float) -> np.ndarray:
    """Binary log score (floored) + w_sph * spherical score; both strictly proper."""
    py = np.where(y > 0, p, 1.0 - p)
    log_s = np.log(np.maximum(py, log_floor))
    sph = py / np.sqrt(p ** 2 + (1.0 - p) ** 2)
    return log_s + w_sph * sph


@dataclass
class DecisionHead:
    cfg: HeadConfig = field(default_factory=HeadConfig)
    params: dict = field(default_factory=dict, repr=False)
    history: list = field(default_factory=list, repr=False)

    # ---- model -------------------------------------------------------------------------
    def _init(self, d: int, rng: np.random.Generator) -> None:
        h = self.cfg.hidden
        self.params = {
            "W1": rng.normal(0, np.sqrt(2.0 / d), (d, h)),
            "b1": np.zeros(h),
            "w2": rng.normal(0, np.sqrt(1.0 / h), h),
            "b2": np.zeros(1),
        }

    def _forward(self, X: np.ndarray, params: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
        P = self.params if params is None else params
        a = X @ P["W1"] + P["b1"]
        hdn = np.maximum(a, 0.0)
        z = hdn @ P["w2"] + P["b2"][0]
        return z, hdn

    def _backward(self, X: np.ndarray, hdn: np.ndarray, dz: np.ndarray) -> dict:
        P = self.params
        g = {"w2": hdn.T @ dz, "b2": np.array([dz.sum()])}
        dh = np.outer(dz, P["w2"]) * (hdn > 0)
        g["W1"], g["b1"] = X.T @ dh, dh.sum(axis=0)
        return g

    def _augment(self, X: np.ndarray, r: np.ndarray | None) -> np.ndarray:
        if self.cfg.objective != "rlcd_cost":
            return X
        assert r is not None, "rlcd_cost needs r"
        return np.column_stack([X, np.log(r)])

    # ---- loss gradient wrt the logit -----------------------------------------------------
    def dloss_dz(self, z: np.ndarray, y: np.ndarray, sigma: float, rng: np.random.Generator,
                 r: np.ndarray | None = None) -> np.ndarray:
        c = self.cfg
        n = len(z)
        grad = c.lam_ce * (sigmoid(z) - y) if c.objective != "ce" else (sigmoid(z) - y)
        if c.objective == "ce":
            return grad / n
        eps = rng.normal(0.0, sigma, (n, c.G))
        pg = sigmoid(z[:, None] + eps)
        R = proper_reward(pg, y[:, None], c.w_sph, c.log_floor)
        if c.objective == "rlcd_cost":
            show = pg > (r / (1.0 + r))[:, None]
            R = R + c.w_util * show * (y[:, None] - r[:, None] * (1.0 - y[:, None]))
        if c.objective == "pg_loo":
            A = R - (R.sum(axis=1, keepdims=True) - R) / (c.G - 1)
        else:
            centred = R - R.mean(axis=1, keepdims=True)
            A = centred / (centred.std() + 1e-8)
        # L_pg = -(1/G) sum_g A_g log pi(z + eps_g | z)  ->  dL/dz = -(1/G) sum_g A_g eps_g / sigma^2
        grad = grad - (A * eps).mean(axis=1) / sigma ** 2
        return grad / n

    # ---- training ----------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray | None = None,
            y_val: np.ndarray | None = None) -> DecisionHead:
        c = self.cfg
        if c.objective not in OBJECTIVES:
            raise ValueError(c.objective)
        rng = np.random.default_rng(c.seed)
        X, y = np.asarray(X, float), np.asarray(y, float)
        lo, hi = np.log(c.r_range[0]), np.log(c.r_range[1])
        r_all = np.exp(rng.uniform(lo, hi, len(y))) if c.objective == "rlcd_cost" else None
        Xa = self._augment(X, r_all)
        self._init(Xa.shape[1], rng)
        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(v_) for k, v_ in self.params.items()}
        steps_per_epoch = int(np.ceil(len(y) / c.batch))
        total, step = c.epochs * steps_per_epoch, 0
        best, best_params, bad = np.inf, None, 0
        for _ in range(c.epochs):
            order = rng.permutation(len(y))
            for s in range(steps_per_epoch):
                idx = order[s * c.batch:(s + 1) * c.batch]
                sigma = c.sigma_start + (c.sigma_end - c.sigma_start) * step / max(1, total - 1)
                z, hdn = self._forward(Xa[idx])
                dz = self.dloss_dz(z, y[idx], sigma, rng, None if r_all is None else r_all[idx])
                g = self._backward(Xa[idx], hdn, dz)
                step += 1
                for k in self.params:  # Adam
                    m[k] = 0.9 * m[k] + 0.1 * g[k]
                    v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
                    mh, vh = m[k] / (1 - 0.9 ** step), v[k] / (1 - 0.999 ** step)
                    self.params[k] = self.params[k] - c.lr * mh / (np.sqrt(vh) + 1e-8)
            if X_val is not None and y_val is not None:
                loss = self.val_log_loss(X_val, y_val)
                self.history.append(loss)
                if loss < best - 1e-6:
                    best, best_params, bad = loss, {k: w.copy() for k, w in self.params.items()}, 0
                else:
                    bad += 1
                    if bad >= c.patience:
                        break
        if best_params is not None:
            self.params = best_params
        return self

    def logit(self, X: np.ndarray, r: float | None = None) -> np.ndarray:
        X = np.asarray(X, float)
        r_arr = None if r is None else np.full(len(X), r)
        z, _ = self._forward(self._augment(X, r_arr))
        return z

    def predict_proba(self, X: np.ndarray, r: float | None = None) -> np.ndarray:
        return sigmoid(self.logit(X, r))

    def val_log_loss(self, X: np.ndarray, y: np.ndarray) -> float:
        r_mid = float(np.sqrt(self.cfg.r_range[0] * self.cfg.r_range[1]))
        z = self.logit(X, r_mid if self.cfg.objective == "rlcd_cost" else None)
        return float(np.mean(np.logaddexp(0.0, z) - y * z))
