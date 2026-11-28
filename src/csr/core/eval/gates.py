"""Promotion gates PG1–PG5 for Track M (deep-dive doc, section 6.3).

All decisions use VAL origins and are frozen in docs/prereg/a1_signal.md before
test is opened. Each function returns (passed, details) so the report can show why.
Thresholds live in GateThresholds and must match the prereg.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from csr.core.calibration import Temperature
from csr.core.eval.bootstrap import grouped_ap
from csr.core.eval.calibration import brier, ece


@dataclass(frozen=True)
class GateThresholds:
    oracle_ratio_min: float = 0.90        # PG1: >= 90% of oracle PR-AUC on synthetic data
    repro_rel_tol: float = 0.10           # PG1: public number reproduced within ±10% relative
    delta_rel_min: float = 0.02           # PG3: δ_min = max(2% relative, 2 × seed SD of anchor)
    delta_seed_sd_mult: float = 2.0
    origin_win_frac: float = 2 / 3        # PG4: wins on >= 2/3 val origins
    seed_sd_max_frac_of_delta: float = 0.5  # PG4: seed SD < Δ/2
    calib_rel_max: float = 0.10           # PG5: ECE and Brier <= anchor × 1.10 after temp scaling
    gpu_hours_max: float = 24.0           # PG2/PG5
    score_hours_max: float = 1.0          # PG5


def delta_min(anchor_ap: float, anchor_seed_aps: list[float], th: GateThresholds) -> float:
    sd = float(np.std(anchor_seed_aps, ddof=1)) if len(anchor_seed_aps) > 1 else 0.0
    return max(th.delta_rel_min * anchor_ap, th.delta_seed_sd_mult * sd)


def pg1(oracle_ap: float, model_ap: float, repro_rel_err: float | None, leakage_green: bool,
        th: GateThresholds) -> tuple[bool, dict]:
    ratio = model_ap / oracle_ap if oracle_ap > 0 else float("nan")
    ok = leakage_green and ratio >= th.oracle_ratio_min and (
        repro_rel_err is None or abs(repro_rel_err) <= th.repro_rel_tol)
    return ok, {"oracle_ratio": ratio, "repro_rel_err": repro_rel_err, "leakage_green": leakage_green}


def pg3(delta: float, ci_low: float, p_holm: float, dmin: float) -> tuple[bool, dict]:
    ok = delta >= dmin and ci_low > 0 and p_holm < 0.05
    return ok, {"delta": delta, "delta_min": dmin, "ci_low": ci_low, "p_holm": p_holm}


def pg4(scored: pl.DataFrame, s_model: str, s_anchor: str, delta_confirmed: float,
        seed_deltas: list[float], decile_ci_highs: list[float], th: GateThresholds) -> tuple[bool, dict]:
    """scored: user_id, target, origin, y, s_model, s_anchor (val, label used for tuning)."""
    wins, n = 0, 0
    for o in scored["origin"].unique().to_list():
        d = scored.filter(pl.col("origin") == o)
        wins += grouped_ap(d, s_model) > grouped_ap(d, s_anchor)
        n += 1
    mean_delta = float(np.mean(seed_deltas)) if seed_deltas else float("nan")
    seed_sd = float(np.std(seed_deltas, ddof=1)) if len(seed_deltas) > 1 else 0.0
    checks = {
        "origin_win_frac": wins / n if n else 0.0,
        "confirmed_same_sign": delta_confirmed > 0,
        "no_decile_significantly_negative": all(h >= 0 for h in decile_ci_highs),
        "seed_sd_ok": seed_sd < th.seed_sd_max_frac_of_delta * abs(mean_delta),
    }
    ok = (checks["origin_win_frac"] >= th.origin_win_frac and checks["confirmed_same_sign"]
          and checks["no_decile_significantly_negative"] and checks["seed_sd_ok"])
    return ok, {**checks, "seed_sd": seed_sd, "mean_delta": mean_delta}


def calibration_after_temp(z_fit, y_fit, z_eval, y_eval) -> dict:
    """PG5: temperature fit on one val origin (logits), ECE/Brier on the other val origins.

    Uses the shared calibrators of article 2 so both articles report the same ECE.
    """
    cal = Temperature().fit(z_fit, y_fit)
    q = cal.predict(z_eval)
    return {"temperature": cal.T, "ece": ece(y_eval, q), "brier": brier(y_eval, q)}


def pg5(model_cal: dict, anchor_cal: dict, gpu_hours: float, score_hours: float, fits_ram: bool,
        th: GateThresholds) -> tuple[bool, dict]:
    lim = 1 + th.calib_rel_max
    checks = {
        "ece_ok": model_cal["ece"] <= anchor_cal["ece"] * lim,
        "brier_ok": model_cal["brier"] <= anchor_cal["brier"] * lim,
        "gpu_ok": gpu_hours <= th.gpu_hours_max,
        "score_ok": score_hours <= th.score_hours_max,
        "ram_ok": fits_ram,
    }
    return all(checks.values()), checks
