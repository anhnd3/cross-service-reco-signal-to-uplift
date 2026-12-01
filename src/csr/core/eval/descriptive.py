"""Descriptive ranking metrics on rows of several origins: AP, the AP of a random ranking, their ratio and AUC.

All averages over origins are weighted by the number of positives, like the macro AP of the ladder. The random-ranking AP of an origin equals its
prevalence, so the baseline of the macro AP is the positives-weighted mean of the prevalences.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def describe(y: np.ndarray, s: np.ndarray, origin: np.ndarray) -> dict:
    y = np.asarray(y)
    rows = []
    for o in np.unique(origin):
        m = origin == o
        yo, so = y[m], s[m]
        pos, n = int(yo.sum()), int(m.sum())
        if pos == 0 or pos == n:
            continue
        rows.append(
            {
                "origin": int(o),
                "n": n,
                "pos": pos,
                "prevalence": pos / n,
                "ap": float(average_precision_score(yo, so)),
                "auc": float(roc_auc_score(yo, so)),
            }
        )
    if not rows:
        nan = float("nan")
        return {"n": len(y), "pos": int(y.sum()), "ap": nan, "baseline_ap": nan, "ap_over_baseline": nan, "auc": nan, "per_origin": []}
    w = np.array([r["pos"] for r in rows], float)
    avg = lambda k: float(np.average([r[k] for r in rows], weights=w))
    ap, base = avg("ap"), avg("prevalence")
    return {
        "n": int(sum(r["n"] for r in rows)),
        "pos": int(w.sum()),
        "prevalence": float(w.sum() / sum(r["n"] for r in rows)),
        "ap": ap,
        "baseline_ap": base,
        "ap_over_baseline": ap / base,
        "auc": avg("auc"),
        "per_origin": rows,
    }
