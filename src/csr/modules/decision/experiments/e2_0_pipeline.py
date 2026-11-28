"""E2.0: pipeline checks on data whose true probabilities are known. Every check must pass
before any real score is touched; a failure means the harness is wrong, not the hypothesis."""
from __future__ import annotations

import numpy as np

from csr.core.calibration import REGISTRY, PerGroup, Platt, sigmoid
from csr.core.decision.conformal import conformal_select, fdp
from csr.core.decision.utility import normalized_utility, p_star, threshold_sweep
from csr.core.eval.calibration import ece
from csr.modules.decision.sources.a1_scores import correct_negative_sampling
from csr.modules.decision.synthetic import SynthConfig, generate


def platt_parity(seed: int = 0, n: int = 20000) -> dict:
    """Our Platt vs scikit-learn's _sigmoid_calibration on the same logits (same smoothed targets)."""
    from sklearn.calibration import _sigmoid_calibration  # private but stable since 0.24

    rng = np.random.default_rng(seed)
    z = rng.normal(-2.0, 1.5, n)
    y = rng.binomial(1, sigmoid(0.6 * z - 0.4)).astype(float)
    ours = Platt().fit(z, y).params()
    a_sk, b_sk = _sigmoid_calibration(z, y)
    diff = max(abs(ours["A"] + a_sk), abs(ours["B"] + b_sk))   # sklearn returns -A, -B
    return {"ours": ours, "sklearn": {"A": -float(a_sk), "B": -float(b_sk)}, "max_abs_diff": float(diff),
            "pass": diff < 1e-3}


def bayes_optimal(cfg: SynthConfig = SynthConfig(), rs=(0.02, 0.1, 0.3)) -> dict:
    """With true probabilities, p > p* must be (near) the best cut in hindsight on test rows."""
    df = generate(cfg)
    test = (df["split"] == "test").to_numpy()
    p, y = df["p_true"].to_numpy()[test], df["label_strict"].to_numpy()[test].astype(float)
    out = {}
    for r in rs:
        sw = threshold_sweep(p, y, p_star(r))
        bayes = normalized_utility(p > p_star(r), y, r)
        best = sw.value.max() * (1 + r) / y.sum()
        out[str(r)] = {"bayes": bayes, "best_in_hindsight": float(best), "ratio": float(bayes / best)}
    worst = min(v["ratio"] for v in out.values())
    return {"by_r": out, "min_ratio": worst, "pass": worst > 0.9}


def calibration_recovers(cfg: SynthConfig = SynthConfig()) -> dict:
    """Per-target Platt fit on val brings test ECE close to the ECE of the true probabilities."""
    df = generate(cfg)
    val, test = (df["split"] == "val").to_numpy(), (df["split"] == "test").to_numpy()
    z, y, tg = df["logit"].to_numpy(), df["label_strict"].to_numpy().astype(float), df["target"].to_numpy()
    cal = PerGroup(REGISTRY["platt"]).fit(z[val], y[val], tg[val])
    e_raw = ece(y[test], sigmoid(z[test]))
    e_cal = ece(y[test], cal.predict(z[test], tg[test]))
    e_true = ece(y[test], df["p_true"].to_numpy()[test])
    return {"ece_raw": e_raw, "ece_calibrated": e_cal, "ece_true_p": e_true,
            "pass": e_cal < 0.25 * e_raw and e_cal < e_true + 0.003}


def conformal_fdr(alphas=(0.3, 0.7, 0.9), reps: int = 400, n: int = 2000, seed: int = 0) -> dict:
    """i.i.d. calibration and test rows: mean realised FDP must stay at or below alpha."""
    rng = np.random.default_rng(seed)
    out = {}
    for a in alphas:
        f = []
        for _ in range(reps):
            x = rng.normal(size=2 * n)
            y = rng.binomial(1, sigmoid(-3.0 + 1.5 * x))
            s = x + rng.normal(0, 0.5, 2 * n)
            sel = conformal_select(s[:n], y[:n], s[n:], a)
            f.append(fdp(sel, y[n:]) if sel.any() else 0.0)
        f = np.asarray(f)
        out[str(a)] = {"mean_fdp": float(f.mean()), "se": float(f.std() / np.sqrt(reps))}
    ok = all(v["mean_fdp"] <= float(a) + 3 * v["se"] for a, v in out.items())
    return {"by_alpha": out, "pass": ok}


def negative_sampling(seed: int = 0, n: int = 400000, w: float = 0.1) -> dict:
    """Keep negatives with probability w; the corrected logit must recover the true base rate."""
    rng = np.random.default_rng(seed)
    p = sigmoid(rng.normal(-4.0, 1.0, n))
    y = rng.binomial(1, p)
    keep = (y == 1) | (rng.random(n) < w)
    q = p[keep] / (p[keep] + (1 - p[keep]) * w)          # what a model trained on the sample learns
    z_corr = correct_negative_sampling(np.log(q / (1 - q)), np.full(keep.sum(), w))
    err = float(np.max(np.abs(sigmoid(z_corr) - p[keep])))
    inflated = float(q.mean() / p[keep].mean())
    return {"max_abs_err": err, "uncorrected_over_true": inflated, "pass": err < 1e-9}


def run() -> dict:
    checks = {"platt_parity": platt_parity(), "bayes_optimal": bayes_optimal(),
              "calibration_recovers": calibration_recovers(), "conformal_fdr": conformal_fdr(),
              "negative_sampling": negative_sampling()}
    checks["all_pass"] = all(v["pass"] for v in checks.values())
    return checks
