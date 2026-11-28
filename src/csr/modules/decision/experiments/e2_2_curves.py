"""E2.2 (primary, H-D1) and E2.3 (K_u = 0) on frozen scores; D5 is the conformal arm of E2.6.

Every rule is fit on validation origins only, then test origins are scored once. Primary:
NU-area(D2) - NU-area(D0*), paired cluster bootstrap over users. D1t is the hard baseline.
Runs on the synthetic stand-in (smoke) and on a real article-1 export with the same code.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import timedelta

import numpy as np

from csr.core.calibration import REGISTRY, Isotonic, PerGroup, sigmoid
from csr.core.calibration.rolling import rolling_predict
from csr.core.calibration.select import leave_one_origin_out, pick
from csr.core.decision.conformal import conformal_select, fdp
from csr.core.decision.rules import capacity, topk_per_user, topq_per_target, tune_threshold
from csr.core.decision.utility import NUAreaBoot, p_star, r_grid
from csr.core.eval.bootstrap import paired_from_replicates, user_multiplicities
from csr.core.eval.calibration import calibration_report
from csr.core.eval.multitest import holm
from csr.modules.decision.experiments.common import DecisionFrame


@dataclass
class E22Config:
    n_r: int = 20
    r_lo: float = 0.01
    r_hi: float = 0.5
    k_list: tuple[int, ...] = (1, 3)
    q_list: tuple[float, ...] = (0.01, 0.05, 0.10)
    calibrators: tuple[str, ...] = ("platt", "temperature", "beta", "isotonic")
    min_pos: int = 200
    d3_q: float = 0.05
    horizon_days: int = 14
    n_boot: int = 1000
    boot_chunk: int = 200
    seed: int = 0
    r_report: float = 0.1
    secondary: tuple[tuple[str, str], ...] = (("D1t", "D2"), ("D1", "D2"), ("D2", "D2r"))


def select_calibrator(fr: DecisionFrame, names: tuple[str, ...]) -> tuple[str, dict[str, float]]:
    """Leave-one-origin-out log loss on validation, per target, pooled with row weights."""
    val = fr.mask("val")
    makers = {k: REGISTRY[k] for k in names}
    total, n = dict.fromkeys(makers, 0.0), 0
    for t in fr.targets:
        m = val & (fr.target == t)
        for k, v in leave_one_origin_out(makers, fr.z[m], fr.y[m], fr.origin[m]).items():
            total[k] += v * m.sum()
        n += int(m.sum())
    scores = {k: v / n for k, v in total.items()}
    return pick(scores), scores


def _d0_variants(fr: DecisionFrame, m: np.ndarray, cfg: E22Config) -> dict[str, np.ndarray]:
    out = {f"D0a_k{k}": topk_per_user(fr.z[m], fr.user_origin[m], k) for k in cfg.k_list}
    out.update({f"D0b_q{int(q * 100)}": topq_per_target(fr.z[m], fr.target_origin[m], q) for q in cfg.q_list})
    return out


def build_rules(fr: DecisionFrame, cfg: E22Config) -> dict:
    """All show masks on test rows, shape (R, n_test) or (n_test,), plus what was chosen on val."""
    grid = r_grid(cfg.n_r, cfg.r_lo, cfg.r_hi)
    val, test = fr.mask("val"), fr.mask("test")
    zt, tt = fr.z[test], fr.target[test]
    family, ll = select_calibrator(fr, cfg.calibrators)
    cal = PerGroup(REGISTRY[family], cfg.min_pos).fit(fr.z[val], fr.y[val], fr.target[val])
    p_test = cal.predict(zt, tt)
    shows: dict[str, np.ndarray] = {}
    shows["D1"] = np.stack([sigmoid(zt) > p_star(r) for r in grid])
    shows["D2"] = np.stack([p_test > p_star(r) for r in grid])

    d1t = np.zeros((len(grid), int(test.sum())), bool)
    for t in fr.targets:
        mv, mt = val & (fr.target == t), tt == t
        for i, r in enumerate(grid):
            d1t[i, mt] = zt[mt] > tune_threshold(fr.z[mv], fr.y[mv], r)
    shows["D1t"] = d1t

    # D0*: the top-K / top-q variant with the best NU-area on validation
    vboot = NUAreaBoot(fr.y[val], grid, fr.user[val], fr.origin[val])
    d0_val = {k: float(vboot.area(vboot.contrib(s))[0]) for k, s in _d0_variants(fr, val, cfg).items()}
    d0_name = max(d0_val, key=d0_val.get)
    d0_test = _d0_variants(fr, test, cfg)
    shows.update(d0_test)
    shows["D0*"] = d0_test[d0_name]

    # D2r: per target, refit on the latest origin whose labels closed before each test origin
    keep = fr.split != "train"
    p_roll = np.full(len(fr.z), np.nan)
    test_origins = sorted(set(fr.origin[test].tolist()))
    used = {}
    for t in fr.targets:
        m = keep & (fr.target == t)
        idx = np.flatnonzero(m)
        pr, u = rolling_predict(REGISTRY[family], fr.z[m], fr.y[m], fr.origin[m], test_origins,
                                timedelta(days=cfg.horizon_days))
        p_roll[idx] = pr
        used[t] = {str(k): [str(o) for o in v] for k, v in u.items()}
    shows["D2r"] = np.stack([p_roll[test] > p_star(r) for r in grid])

    # D3: capacity per (target, origin): at most d3_q of users, only among rows above p*
    d3 = np.zeros((len(grid), int(test.sum())), bool)
    keys = fr.target_origin[test]
    for key in np.unique(keys):
        mk = keys == key
        budget = int(np.ceil(cfg.d3_q * mk.sum()))
        for i, r in enumerate(grid):
            d3[i, mk] = capacity(p_test[mk], r, budget)
    shows["D3"] = d3

    # D5: conformal selection per (target, test origin), calibration set = val rows of the target
    d5 = np.zeros((len(grid), int(test.sum())), bool)
    fdr_rows = []
    ot = fr.origin[test]
    yt = fr.y[test]
    for t in fr.targets:
        mv = val & (fr.target == t)
        for o in np.unique(ot[tt == t]):
            mk = (tt == t) & (ot == o)
            for i, r in enumerate(grid):
                alpha = 1.0 - p_star(r)
                sel = conformal_select(fr.z[mv], fr.y[mv], zt[mk], alpha)
                d5[i, mk] = sel
                fdr_rows.append((t, str(o), float(r), alpha, int(sel.sum()), fdp(sel, yt[mk]) if sel.any() else 0.0))
    shows["D5"] = d5

    # Ceilings: oracle probabilities (synthetic only) and in-sample isotonic on test (optimistic)
    if "p_true" in fr.df.columns:
        pt = fr.df["p_true"].to_numpy()[test]
        shows["oracle"] = np.stack([pt > p_star(r) for r in grid])
    iso = np.zeros(int(test.sum()))
    for t in fr.targets:
        mt = tt == t
        iso[mt] = Isotonic().fit(zt[mt], yt[mt]).predict(zt[mt])
    shows["ceiling_iso"] = np.stack([iso > p_star(r) for r in grid])

    return {"grid": grid, "shows": shows, "p_test": p_test, "p_roll": p_roll[test],
            "calibrator": family, "calibrator_logloss": ll, "d0_val": d0_val, "d0_star": d0_name,
            "d2r_used": used, "conformal": fdr_rows}


def k_distribution(fr: DecisionFrame, show: np.ndarray) -> dict:
    """E2.3: how many targets each (user, origin) is shown; K = 0 is a valid outcome (UC08)."""
    test = fr.mask("test")
    keys = np.unique(fr.user_origin[test], return_inverse=True)[1]
    k = np.bincount(keys, weights=show.astype(float)).astype(int)
    return {"share_k0": float(np.mean(k == 0)), "mean_k": float(k.mean()),
            "hist": np.bincount(k, minlength=len(fr.targets) + 1).tolist()}


def run(fr: DecisionFrame, cfg: E22Config = E22Config()) -> dict:
    built = build_rules(fr, cfg)
    grid, shows = built["grid"], built["shows"]
    test = fr.mask("test")
    boot = NUAreaBoot(fr.y[test], grid, fr.user[test], fr.origin[test])
    C = {k: boot.contrib(s) for k, s in shows.items()}
    area = {k: float(boot.area(c)[0]) for k, c in C.items()}
    curves = {k: boot.curve(c).tolist() for k, c in C.items()}

    arms = sorted({a for pair in (("D0*", "D2"),) + cfg.secondary for a in pair})
    reps = {a: [] for a in arms}
    for start in range(0, cfg.n_boot, cfg.boot_chunk):
        nb = min(cfg.boot_chunk, cfg.n_boot - start)
        M = user_multiplicities(boot.n_users, nb, cfg.seed + start)
        for a in arms:
            reps[a].append(boot.area(C[a], M))
    reps = {a: np.concatenate(v) for a, v in reps.items()}

    def compare(a: str, b: str) -> dict:
        return asdict(paired_from_replicates(area[a], area[b], reps[a], reps[b], boot.n_users))

    primary = compare("D0*", "D2")
    secondary = {f"{b}-{a}": compare(a, b) for a, b in cfg.secondary}
    adj = holm([v["p_value"] for v in secondary.values()])
    for (name, v), p in zip(secondary.items(), adj):
        v["p_holm"] = float(p)

    i_rep = int(np.argmin(np.abs(grid - cfg.r_report)))
    yt = fr.y[test]
    conf = np.array([row[3:] for row in built["conformal"]], float)   # alpha, n_sel, fdp
    return {
        "nu_area": area,
        "curves": {"r": grid.tolist(), **curves},
        "primary": primary,
        "secondary": secondary,
        "calibrator": built["calibrator"],
        "calibrator_logloss": built["calibrator_logloss"],
        "d0_star": built["d0_star"],
        "d0_val": built["d0_val"],
        "k_dist": {"D2": k_distribution(fr, shows["D2"][i_rep]), "r": float(grid[i_rep])},
        "calibration_test": {"raw": calibration_report(yt, sigmoid(fr.z[test])),
                             "D2": calibration_report(yt, built["p_test"])},
        "conformal": {"fdr_minus_alpha": float(np.mean(conf[:, 2] - conf[:, 0])),
                      "share_empty": float(np.mean(conf[:, 1] == 0)), "n_cells": len(conf)},
        "d2r_used": built["d2r_used"],
        "config": asdict(cfg),
    }
