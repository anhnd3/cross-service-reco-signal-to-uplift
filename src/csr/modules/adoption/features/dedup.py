"""Deterministic removal of F_transition columns that repeat F_act / F_tgt / F_src information (plan 18.5).

Rule (label-free, on the pooled train rows of tier S1, negatives not subsampled): a ``trn__*`` column is dropped for
an outcome when |Pearson rho| >= ``RHO`` with any non-transition column of arm Q5 for that outcome. Exact equality is
too strict: ``trn__retail_to_retail`` counts consecutive pairs, i.e. events minus runs, so it differs from the volume
column by the number of retail runs (rho 0.99987-0.99999) while carrying no extra information.
The result is stored in ``configs/experiments/a1/trans_drop.json``; the registry reads it and hashes it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RHO = 0.999
DROP_FILE = Path(__file__).resolve().parents[5] / "configs" / "experiments" / "a1" / "trans_drop.json"


def load_drop(path: Path = DROP_FILE) -> dict[str, list[str]]:
    if not path.exists():
        return {}
    return {k: sorted(v) for k, v in json.loads(path.read_text())["drop"].items()}


def derive_drop(x: np.ndarray, cols: list[str], rho: float = RHO) -> dict[str, dict]:
    """Columns of ``x`` starting with ``trn__`` that match a non-transition column; ``{col: {of, rho}}``."""
    z = np.nan_to_num(x.astype(np.float64), nan=0.0)
    sd = z.std(0)
    zs = (z - z.mean(0)) / np.where(sd > 0, sd, 1.0)
    other = [i for i, c in enumerate(cols) if not c.startswith("trn__") and sd[i] > 0]
    out = {}
    for i, c in enumerate(cols):
        if not c.startswith("trn__") or sd[i] == 0:
            continue
        r = (zs[:, other].T @ zs[:, i]) / len(z)
        j = int(np.argmax(np.abs(r)))
        if abs(r[j]) >= rho:
            out[c] = {"of": cols[other[j]], "rho": round(float(r[j]), 6)}
    return out


def write_drop(per_outcome: dict[str, dict[str, dict]], rows: dict[str, int], path: Path = DROP_FILE) -> None:
    doc = {"rule": f"|rho| >= {RHO} with a non-transition column of Q5, pooled train origins, tier S1, no negative subsampling",
           "rows": rows, "detail": per_outcome, "drop": {k: sorted(v) for k, v in per_outcome.items()}}
    path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
