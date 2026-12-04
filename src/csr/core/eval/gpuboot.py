"""GPU re-implementation of the paired user-cluster bootstrap of ``boot.py`` (X4, plan 36.2; docs/prereg/a1_x4_learners.md section 4).

It is a **reimplementation, not the CPU code**: replicate multiplicities come from ``torch.Generator(device="cuda")`` (fixed seed), so its random numbers
differ from the numpy replicates and the two agree only within Monte-Carlo error; the point estimates are the same up to float64 rounding. Replicates are
processed in batches (``[B, n_rows]`` float64 tensors). AP is the weighted AP of ``Boot`` (tied scores form one threshold, groups = (target, origin),
macro by weighted positives), cumulative sums in float64.

Every entry point asserts CUDA (``require_cuda``): a silent CPU fallback would hide hours of slow work.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import torch

from csr.core.eval.boot import rel_stats


def require_cuda() -> torch.device:
    assert torch.cuda.is_available(), "CUDA is required for this X4 stage (no CPU fallback)"
    return torch.device("cuda")


def _sort_group(s: torch.Tensor):
    """Order by descending score (stable) and the index of the last row of each tied-score block."""
    o = torch.sort(s, descending=True, stable=True).indices
    ss = s[o]
    last = torch.cat([torch.nonzero(ss[1:] != ss[:-1]).flatten(), torch.tensor([len(s) - 1], device=s.device)])
    return o, last


def _group_ap(w: torch.Tensor, y: torch.Tensor, last: torch.Tensor):
    """Weighted AP of one sorted group for a batch of weight vectors ``w`` [B, n]; returns (ap [B], weighted positives [B])."""
    tp = torch.cumsum(w * y, 1)
    cw = torch.cumsum(w, 1)
    tpg, cwg = tp[:, last], cw[:, last]
    p = tp[:, -1]
    rec = tpg / p.clamp_min(1e-300)[:, None]
    prev = torch.cat([torch.zeros_like(rec[:, :1]), rec[:, :-1]], 1)
    prec = torch.where(cwg > 0, tpg / cwg.clamp_min(1e-300), torch.zeros_like(cwg))
    ap = ((rec - prev) * prec).sum(1)
    return torch.where(p > 0, ap, torch.zeros_like(ap)), p


def gpu_macro_ap(y: np.ndarray, s: np.ndarray, origin: np.ndarray) -> float:
    """Macro AP over origins weighted by positives, on the GPU (same definition as ``lgbm.macro_ap``)."""
    dev = require_cuda()
    yt = torch.as_tensor(np.asarray(y), dtype=torch.float64, device=dev)
    st = torch.as_tensor(np.asarray(s), dtype=torch.float64, device=dev)
    og = torch.as_tensor(np.asarray(origin), device=dev)
    num = torch.zeros((), dtype=torch.float64, device=dev)
    den = torch.zeros((), dtype=torch.float64, device=dev)
    for o in torch.unique(og):
        m = og == o
        ys, ss = yt[m], st[m]
        if ys.sum() <= 0:
            continue
        idx, last = _sort_group(ss)
        ap, p = _group_ap(torch.ones(1, len(ys), dtype=torch.float64, device=dev), ys[idx], last)
        num += ap[0] * p[0]
        den += p[0]
    return float(num / den) if float(den) > 0 else float("nan")


class GBoot:
    """Same interface as ``Boot``: ``df`` has user_id, target, origin, y and one score column per entry of ``cols``; ``masks`` name -> bool row mask."""

    def __init__(self, df: pl.DataFrame, cols: list[str], masks: dict[str, np.ndarray] | None = None, device: torch.device | None = None):
        self.dev = device or require_cuda()
        self.n = df.height
        users, inv = np.unique(df["user_id"].to_numpy(), return_inverse=True)
        self.n_users = len(users)
        self.inv = torch.as_tensor(inv.astype(np.int64), device=self.dev)
        self.y = torch.as_tensor(df["y"].to_numpy().astype(np.float64), device=self.dev)
        self.masks = {"all": None}
        for k, m in (masks or {}).items():
            self.masks[k] = torch.as_tensor(np.asarray(m, dtype=np.float64), device=self.dev)
        groups = [np.asarray(r) for r in df.with_row_index("_i").group_by(["target", "origin"], maintain_order=True).agg(pl.col("_i"))["_i"].to_list()]
        self.groups = [torch.as_tensor(g, device=self.dev) for g in groups]
        self.sorted: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        for c in cols:
            s = torch.as_tensor(df[c].to_numpy().astype(np.float64), device=self.dev)
            per = []
            for rows in self.groups:
                o, last = _sort_group(s[rows])
                per.append((rows[o], last))
            self.sorted[c] = per
            del s

    def _all(self, pairs: list[tuple[str, str]], mult: torch.Tensor | None) -> np.ndarray:
        """AP of each (mask, column) pair for every weight vector of ``mult`` [B, n_users] (``None``: all weights 1, B = 1) -> [B, len(pairs)]."""
        b = 1 if mult is None else mult.shape[0]
        out = torch.empty(b, len(pairs), dtype=torch.float64, device=self.dev)
        for i, (m, c) in enumerate(pairs):
            num = torch.zeros(b, dtype=torch.float64, device=self.dev)
            den = torch.zeros_like(num)
            for rows, last in self.sorted[c]:
                w = torch.ones(1, len(rows), dtype=torch.float64, device=self.dev) if mult is None else mult[:, self.inv[rows]]
                if self.masks[m] is not None:
                    w = w * self.masks[m][rows]
                ap, p = _group_ap(w, self.y[rows], last)
                num += ap * p
                den += p
                del w
            out[:, i] = torch.where(den > 0, num / den.clamp_min(1e-300), torch.full_like(num, float("nan")))
        return out.cpu().numpy()

    def run(self, pairs: list[tuple[str, str]], n_boot: int, seed: int = 17, batch: int = 16) -> tuple[np.ndarray, np.ndarray]:
        """(point estimates [len(pairs)], replicates [n_boot, len(pairs)]). The replicates depend on ``seed`` and ``batch`` only through the generator stream
        (``batch`` is part of the definition: the default is fixed so that results are reproducible)."""
        point = self._all(pairs, None)[0]
        gen = torch.Generator(device=self.dev)
        gen.manual_seed(seed)
        reps = np.empty((n_boot, len(pairs)))
        u = self.n_users
        for b0 in range(0, n_boot, batch):
            bb = min(batch, n_boot - b0)
            idx = torch.randint(0, u, (bb, u), generator=gen, device=self.dev)
            mult = torch.zeros(bb, u, dtype=torch.float64, device=self.dev).scatter_add_(1, idx, torch.ones(bb, u, dtype=torch.float64, device=self.dev))
            del idx
            reps[b0 : b0 + bb] = self._all(pairs, mult)
            del mult
        return point, reps


def check_gate(df: pl.DataFrame, col_a: str, col_b: str, cpu: dict, seeds: tuple[int, ...] = (17, 23, 42, 101, 202), n_boot: int = 1000,
               tol: float = 0.10, rel_tol_point: float = 1e-6) -> dict:
    """Validation gate (prereg section 4): reproduce the CPU result r = AP_b / AP_a - 1 of ``cpu`` (keys r, r_lo, r_hi).

    Pass if the point estimate equals the CPU value to a relative ``rel_tol_point`` and each CI endpoint of GPU seed 17 is within ``tol`` x the CPU CI width.
    The other seeds are reported (spread of the endpoints, and their own pass flags) and do not decide the gate.
    """
    gb = GBoot(df, [col_a, col_b])
    width = cpu["r_hi"] - cpu["r_lo"]
    runs = {}
    for sd in seeds:
        point, reps = gb.run([("all", col_a), ("all", col_b)], n_boot, sd)
        st = rel_stats(point[0], point[1], reps[:, 0], reps[:, 1])
        runs[str(sd)] = {"r": st["r"], "r_lo": st["r_lo"], "r_hi": st["r_hi"], "lo_diff_in_widths": (st["r_lo"] - cpu["r_lo"]) / width,
                         "hi_diff_in_widths": (st["r_hi"] - cpu["r_hi"]) / width,
                         "endpoints_ok": bool(abs(st["r_lo"] - cpu["r_lo"]) <= tol * width and abs(st["r_hi"] - cpu["r_hi"]) <= tol * width)}
    h = runs[str(seeds[0])]
    point_ok = bool(abs(h["r"] - cpu["r"]) <= rel_tol_point * abs(cpu["r"]))
    los, his = [v["r_lo"] for v in runs.values()], [v["r_hi"] for v in runs.values()]
    return {"cpu": {k: cpu[k] for k in ("r", "r_lo", "r_hi")}, "cpu_width": width, "tolerance_widths": tol, "n_boot": n_boot, "headline_seed": seeds[0],
            "point_rel_diff": abs(h["r"] - cpu["r"]) / abs(cpu["r"]), "point_ok": point_ok, "endpoints_ok": h["endpoints_ok"], "pass": bool(point_ok and h["endpoints_ok"]),
            "seeds": runs, "spread": {"r_lo_min": min(los), "r_lo_max": max(los), "r_hi_min": min(his), "r_hi_max": max(his),
                                      "r_lo_range_in_widths": (max(los) - min(los)) / width, "r_hi_range_in_widths": (max(his) - min(his)) / width}}
