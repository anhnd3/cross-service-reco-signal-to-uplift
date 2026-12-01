"""GRU + adoption head (Track M, Tier 1; plan 7).

Input: the F_seq tokens of ``modules/adoption/sequences.py`` (vocabulary cell id + age bucket, left-padded, newest last). One GRU layer, the last hidden
state and log(1 + length) go through a small head (BCE, no class weights). Same protocol as LightGBM: negatives subsampled in train only,
early stop on the macro AP of the inner-val origins, refit on the whole train for the selected number of epochs. GPU if available.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from csr.core.models.lgbm import macro_ap


@dataclass
class GRUParams:
    d_cell: int = 32
    d_dt: int = 8
    hidden: int = 128
    head: int = 32
    dropout: float = 0.1
    lr: float = 1e-3
    batch: int = 512
    max_epochs: int = 12
    patience: int = 2
    min_epochs: int = 2


class GRUAdopt(nn.Module):
    def __init__(self, n_cells: int, n_dt: int, p: GRUParams):
        super().__init__()
        self.cell = nn.Embedding(n_cells + 1, p.d_cell, padding_idx=0)
        self.dt = nn.Embedding(n_dt, p.d_dt)
        self.gru = nn.GRU(p.d_cell + p.d_dt, p.hidden, batch_first=True)
        self.drop = nn.Dropout(p.dropout)
        self.h1 = nn.Linear(p.hidden + 1, p.head)
        self.h2 = nn.Linear(p.head, 1)

    def forward(self, tok: torch.Tensor, dt: torch.Tensor, length: torch.Tensor, emb: bool = False):
        x = torch.cat([self.cell(tok), self.dt(dt)], -1) * (tok > 0).unsqueeze(-1)
        out, _ = self.gru(x)
        z = torch.cat([out[:, -1], torch.log1p(length.float()).unsqueeze(1) / 6.2], 1)
        e = torch.relu(self.h1(self.drop(z)))
        logit = self.h2(e).squeeze(1)
        return (logit, e) if emb else logit


def require_cuda() -> None:
    """Tuning and the tuned refits must not fall back to the CPU silently (plan 27.3)."""
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False: refusing to run a GPU stage on the CPU")


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _batch(tok, dt, ln, idx, dev):
    t = torch.from_numpy(tok[idx].astype(np.int64)).to(dev, non_blocking=True)
    d = torch.from_numpy(dt[idx].astype(np.int64)).to(dev, non_blocking=True)
    n = torch.from_numpy(ln[idx].astype(np.int64)).to(dev, non_blocking=True)
    return t, d, n


@torch.no_grad()
def predict(model: GRUAdopt, tok, dt, ln, batch: int = 1024, emb: bool = False):
    """Logits (and the head's hidden layer when ``emb``) for every row, in order."""
    model.eval()
    dev = next(model.parameters()).device
    lg, em = [], []
    for i in range(0, len(tok), batch):
        idx = np.arange(i, min(i + batch, len(tok)))
        out = model(*_batch(tok, dt, ln, idx, dev), emb=emb)
        if emb:
            lg.append(out[0].float().cpu().numpy())
            em.append(out[1].float().cpu().numpy())
        else:
            lg.append(out.float().cpu().numpy())
    logit = np.concatenate(lg) if lg else np.empty(0, np.float32)
    return (logit, np.concatenate(em)) if emb else logit


@dataclass
class FitGRU:
    model: GRUAdopt
    best_epoch: int
    best_ap: float
    curve: list[float] = field(default_factory=list)
    train_s: float = 0.0
    peak_gpu_gb: float = 0.0


def _train_epochs(model, opt, tok, dt, ln, y, rows, p: GRUParams, rng, dev) -> None:
    model.train()
    perm = rng.permutation(rows)
    lossf = nn.BCEWithLogitsLoss()
    for i in range(0, len(perm), p.batch):
        idx = np.sort(perm[i : i + p.batch])
        t, d, n = _batch(tok, dt, ln, idx, dev)
        yy = torch.from_numpy(y[idx].astype(np.float32)).to(dev)
        opt.zero_grad(set_to_none=True)
        loss = lossf(model(t, d, n), yy)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()


def _init(seed: int, n_cells: int, n_dt: int, p: GRUParams):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    dev = device()
    model = GRUAdopt(n_cells, n_dt, p).to(dev)
    return model, torch.optim.Adam(model.parameters(), lr=p.lr), dev


def fit(
    tok, dt, ln, y, fit_rows: np.ndarray, val_rows: np.ndarray, origin_val: np.ndarray, seed: int, n_cells: int, n_dt: int, p: GRUParams | None = None
) -> FitGRU:
    """Train on ``fit_rows`` (already subsampled), pick the epoch with the best macro AP on ``val_rows`` (whole inner-val), keep the best weights."""
    p = p or GRUParams()
    model, opt, dev = _init(seed, n_cells, n_dt, p)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    best, best_state, curve, bad = (-1.0, 0), None, [], 0
    for ep in range(1, p.max_epochs + 1):
        _train_epochs(model, opt, tok, dt, ln, y, fit_rows, p, rng, dev)
        s = predict(model, tok[val_rows], dt[val_rows], ln[val_rows])
        ap = macro_ap(y[val_rows], s, origin_val)
        curve.append(float(ap))
        if ap > best[0]:
            best, best_state, bad = (ap, ep), {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if ep >= p.min_epochs and bad >= p.patience:
                break
    model.load_state_dict(best_state)
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    return FitGRU(model, best[1], float(best[0]), curve, time.perf_counter() - t0, peak)


def refit(tok, dt, ln, y, rows: np.ndarray, epochs: int, seed: int, n_cells: int, n_dt: int, p: GRUParams | None = None) -> tuple[GRUAdopt, float]:
    """Fresh model on ``rows`` for exactly ``epochs`` epochs (the epoch selected on inner-val)."""
    p = p or GRUParams()
    model, opt, dev = _init(seed, n_cells, n_dt, p)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    for _ in range(epochs):
        _train_epochs(model, opt, tok, dt, ln, y, rows, p, rng, dev)
    return model, time.perf_counter() - t0
