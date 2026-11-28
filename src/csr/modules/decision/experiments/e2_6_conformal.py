"""E2.6 (H-D4): does conformal selection keep the show set's false discovery rate at alpha
when calibration rows (val origins) and decision rows (test origins) are weeks apart?

Exchangeability is the only assumption behind the guarantee, and time breaks it. The table
reports realised FDP per (target, test origin) for fixed targets alpha in {0.1, 0.2, 0.3}
(precision 0.9 / 0.8 / 0.7) and for the break-even level alpha = 1 - p*(r). FDR averages FDP
over all cells with FDP = 0 for empty selections; averaging only non-empty cells inflates it.
"""
from __future__ import annotations

import numpy as np

from csr.core.decision.conformal import conformal_select, fdp
from csr.core.decision.utility import p_star
from csr.modules.decision.experiments.common import DecisionFrame


def run(fr: DecisionFrame, alphas=(0.1, 0.2, 0.3), rs=(0.05, 0.1, 0.2)) -> dict:
    val, test = fr.mask("val"), fr.mask("test")
    levels = [("fixed", a) for a in alphas] + [("break_even", 1.0 - p_star(r)) for r in rs]
    rows = []
    for t in fr.targets:
        mv = val & (fr.target == t)
        for o in np.unique(fr.origin[test & (fr.target == t)]):
            mk = test & (fr.target == t) & (fr.origin == o)
            for kind, a in levels:
                sel = conformal_select(fr.z[mv], fr.y[mv], fr.z[mk], a)
                rows.append({"target": t, "origin": str(o), "kind": kind, "alpha": float(a),
                             "n_selected": int(sel.sum()), "fdp": fdp(sel, fr.y[mk]) if sel.any() else 0.0})
    summary = {}
    for kind, a in levels:
        cell = [r for r in rows if r["kind"] == kind and r["alpha"] == float(a)]
        f = np.array([r["fdp"] for r in cell])          # FDP = 0 when nothing is selected, as in FDR
        summary[f"{kind}_{a:.3f}"] = {"fdr": float(f.mean()), "fdr_minus_alpha": float(f.mean() - a),
                                      "se": float(f.std() / np.sqrt(len(f))),
                                      "share_empty": float(np.mean([r["n_selected"] == 0 for r in cell])),
                                      "n_cells": len(cell)}
    return {"summary": summary, "cells": rows}
