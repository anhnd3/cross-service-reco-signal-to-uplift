"""TabM-mini on the tabular features (X1, arm 2): an ensemble of k MLPs that share all weights except a per-member scaling of the input
(BatchEnsemble with the adapter on the first layer only, as in TabM_mini, Gorishniy et al. 2024) and a per-member output layer. Training minimises the mean
of the k member losses; the prediction averages the k probabilities. Features: column-wise quantile transform to a normal (fit on the train rows),
median imputation and a missing flag for the columns that have NaN in train. Own implementation (the `tabm` package is not a dependency of the project)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from csr.core.models.lgbm import macro_ap


@dataclass
class TabParams:
    lr: float = 1e-3
    d: int = 256
    blocks: int = 2
    dropout: float = 0.1
    batch: int = 1024
    k: int = 32
    weight_decay: float = 1e-5
    patience: int = 3
    max_epochs: int = 20
    min_epochs: int = 2


class Scaler:
    def __init__(self, x: np.ndarray, n_q: int = 256, sample: int = 500_000, seed: int = 17):
        rng = np.random.default_rng(seed)
        xs = x[rng.choice(len(x), min(sample, len(x)), replace=False)]
        self.q = np.nanquantile(xs, np.linspace(0, 1, n_q + 1), axis=0).astype(np.float32)  # [n_q+1, F]
        self.med = np.nan_to_num(np.nanmedian(xs, axis=0), nan=0.0).astype(np.float32)
        self.nan_cols = np.flatnonzero(np.isnan(xs).any(0))
        self.u = np.linspace(0, 1, n_q + 1).astype(np.float32)
        from scipy.special import ndtri

        self.ndtri = ndtri
        self.F = x.shape[1]

    def transform(self, x: np.ndarray) -> np.ndarray:
        out = np.empty((len(x), self.F + len(self.nan_cols)), np.float32)
        for j in range(self.F):
            c = np.where(np.isnan(x[:, j]), self.med[j], x[:, j])
            q = self.q[:, j]
            u = np.interp(c, q, self.u) if q[-1] > q[0] else np.full(len(c), 0.5, np.float32)  # constant column -> 0
            out[:, j] = self.ndtri(np.clip(u, 1e-4, 1 - 1e-4))
        out[:, self.F :] = np.isnan(x[:, self.nan_cols]).astype(np.float32)
        return out


class TabMMini(nn.Module):
    def __init__(self, n_in: int, p: TabParams):
        super().__init__()
        self.r = nn.Parameter(torch.sign(torch.randn(p.k, n_in)))
        layers: list[nn.Module] = []
        d_in = n_in
        for _ in range(p.blocks):
            layers += [nn.Linear(d_in, p.d), nn.ReLU(), nn.Dropout(p.dropout)]
            d_in = p.d
        self.mlp = nn.Sequential(*layers)
        self.w = nn.Parameter(torch.randn(p.k, p.d) / p.d**0.5)
        self.b = nn.Parameter(torch.zeros(p.k))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, F] -> member logits [B, k]
        b, k = x.shape[0], self.r.shape[0]
        h = self.mlp((x[:, None, :] * self.r[None]).reshape(b * k, -1)).reshape(b, k, -1)
        return (h * self.w[None]).sum(-1) + self.b


def mean_logit(member_logits: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(member_logits).mean(1).clamp(1e-7, 1 - 1e-7)
    return torch.log(p / (1 - p))


@torch.no_grad()
def predict(model: TabMMini, x: np.ndarray, batch: int = 8192) -> np.ndarray:
    model.eval()
    dev = next(model.parameters()).device
    out = [mean_logit(model(torch.from_numpy(x[i : i + batch]).to(dev))).float().cpu().numpy() for i in range(0, len(x), batch)]
    return np.concatenate(out) if out else np.empty(0, np.float32)


@dataclass
class FitTab:
    model: TabMMini
    best_epoch: int
    best_ap: float
    curve: list[float] = field(default_factory=list)
    train_s: float = 0.0
    peak_gpu_gb: float = 0.0


def _init(seed: int, n_in: int, p: TabParams):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = TabMMini(n_in, p).to(dev)
    return m, torch.optim.AdamW(m.parameters(), lr=p.lr, weight_decay=p.weight_decay), dev


def _epoch(model, opt, x, y, rows, p: TabParams, rng, dev) -> None:
    model.train()
    perm = rng.permutation(rows)
    lossf = nn.BCEWithLogitsLoss()
    for i in range(0, len(perm), p.batch):
        idx = np.sort(perm[i : i + p.batch])
        xb = torch.from_numpy(x[idx]).to(dev, non_blocking=True)
        yb = torch.from_numpy(y[idx].astype(np.float32)).to(dev)[:, None].expand(-1, p.k)
        opt.zero_grad(set_to_none=True)
        lossf(model(xb), yb).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()


def fit(x, y, fit_rows, val_rows, origin_val, seed: int, p: TabParams) -> FitTab:
    model, opt, dev = _init(seed, x.shape[1], p)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    best, best_state, curve, bad = (-1.0, 0), None, [], 0
    for ep in range(1, p.max_epochs + 1):
        _epoch(model, opt, x, y, fit_rows, p, rng, dev)
        ap = macro_ap(y[val_rows], predict(model, x[val_rows]), origin_val)
        curve.append(float(ap))
        if ap > best[0]:
            best, best_state, bad = (ap, ep), {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if ep >= p.min_epochs and bad >= p.patience:
                break
    model.load_state_dict(best_state)
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    return FitTab(model, best[1], float(best[0]), curve, time.perf_counter() - t0, peak)


def refit(x, y, rows, epochs: int, seed: int, p: TabParams) -> tuple[TabMMini, float]:
    model, opt, dev = _init(seed, x.shape[1], p)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    for _ in range(epochs):
        _epoch(model, opt, x, y, rows, p, rng, dev)
    return model, time.perf_counter() - t0
