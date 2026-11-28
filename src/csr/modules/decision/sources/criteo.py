"""Criteo Uplift v2.1 (13,979,592 rows, CC BY-NC-SA 4.0) for E2.8.

Article 3 downloads the raw file once (its section 3.2) into data/raw/uplift/criteo/; article 2
only reads it. scikit-uplift's fetch_criteo is not used: its bucket returned 404 when checked on
2026-11-28. Treatment is the randomized assignment; exposure is not randomized and is never used
as the treatment. There are no timestamps, so the split is random, stratified by
(treatment, outcome), and identical to article 3's because both call core.causal.design.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import polars as pl

from csr.core.causal.design import stratified_split

FEATURES = [f"f{i}" for i in range(12)]
COLUMNS = FEATURES + ["treatment", "conversion", "visit", "exposure"]
RAW = Path("data/raw/uplift/criteo/criteo-research-uplift-v2.1.csv.gz")
E_TREAT = 0.85  # design value from the dataset card; check_design() compares it with the data
SPLIT_SEED = 20261128  # configs/datasets/criteo.yaml, shared with article 3


def verify_sha256(path: Path, expected: str | None) -> str:
    """The split follows row order, so it only reproduces on the exact same file.

    A mirror (for example a parquet copy) may store rows in another order. Fill the sha256 in
    configs/datasets/criteo.yaml before E2.8 and pass it here.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    got = h.hexdigest()
    if expected is not None and got != expected:
        raise ValueError(f"{path} sha256 {got} != {expected}: different file, the shared split would differ")
    return got


def load_criteo(path: Path = RAW) -> pl.DataFrame:
    """Read the raw csv.gz in file order (the split depends on row order)."""
    df = pl.read_csv(path, columns=COLUMNS)
    return df.with_columns(pl.col(FEATURES).cast(pl.Float32),
                           pl.col(["treatment", "conversion", "visit", "exposure"]).cast(pl.Int8))


def split_criteo(df: pl.DataFrame, outcome: str = "visit", seed: int = SPLIT_SEED,
                 fractions: tuple[float, float, float] = (0.6, 0.2, 0.2)) -> pl.DataFrame:
    strata = df["treatment"].to_numpy().astype(int) * 2 + df[outcome].to_numpy().astype(int)
    return df.with_columns(pl.Series("split", stratified_split(strata, fractions, seed)))


def check_design(df: pl.DataFrame, tol: float = 0.01) -> dict:
    """Treatment share and exposure in control, the two facts IPW relies on."""
    e = float(df["treatment"].mean())
    exp_ctrl = float(df.filter(pl.col("treatment") == 0)["exposure"].mean())
    return {"e_observed": e, "e_design": E_TREAT, "ok_e": abs(e - E_TREAT) < tol,
            "exposure_in_control": exp_ctrl, "ok_exposure": exp_ctrl == 0.0}
