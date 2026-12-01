"""Matched comparator for the replication (plan 25.2.4): the gain of the cross-domain blocks inside the naive cohort of T-ECD, on val.

The replication population has no event in the target service before the cutoff, which corresponds to the T-ECD cohort ``naive``. This module reads the
exported scores of an official ladder run (``preds.parquet``) and reports, for the naive cohort and for all rows,
the relative gain r of Q4 -> Q5 and Q3 -> Q5 (and Q2 -> Q5 as a check against the run's own cohort table) and AP, AP of a random ranking, their ratio and AUC.
Descriptive, val only.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from csr.core.eval.boot import Boot, rel_stats
from csr.core.eval.descriptive import describe

ARMS = {  # arm -> model name in preds.parquet
    "q2": "lightgbm_act_tgt",
    "q3": "lightgbm_act_tgt_ntv",
    "q4": "lightgbm_act_tgt_srcvol",
    "q5": "lightgbm",
}
STEPS = (("q4", "q5"), ("q3", "q5"), ("q2", "q5"))


def _wide(pr: pl.DataFrame, oid: str) -> pl.DataFrame:
    sub = pr.filter(pl.col("target") == oid)
    y = sub.filter(pl.col("model") == ARMS["q5"]).select(
        "user_id", "origin_day", pl.col("label_strict").alias("y")
    )
    df = y
    for a, name in ARMS.items():
        s = sub.filter(pl.col("model") == name).select(
            "user_id", "origin_day", pl.col("logit").alias(f"s_{a}")
        )
        df = df.join(s, on=["user_id", "origin_day"], how="inner")
    return df.rename({"origin_day": "origin"}).with_columns(pl.lit(oid).alias("target"))


def cohort_comparator(
    run_dir: Path, cohort: str | None = "naive", n_boot: int = 1000, seed: int = 17
) -> dict:
    """``cohort=None`` uses all rows."""
    lf = pl.scan_parquet(run_dir / "preds.parquet").filter(
        pl.col("model").is_in(list(ARMS.values()))
    )
    if cohort is not None:
        lf = lf.filter(pl.col("cohort") == cohort)
    pr = lf.select("user_id", "target", "origin_day", "model", "logit", "label_strict").collect()
    out: dict = {"run": run_dir.name, "cohort": cohort or "all", "n_boot": n_boot, "outcomes": {}}
    for oid in sorted(pr["target"].unique().to_list()):
        df = _wide(pr, oid)
        cols = [f"s_{a}" for a in ARMS]
        bt = Boot(df, cols)
        pairs = [("all", c) for c in cols]
        point, reps = bt.run(pairs, n_boot, seed)
        ix = {c: i for i, c in enumerate(cols)}
        steps = {}
        for a, b in STEPS:
            ia, ib = ix[f"s_{a}"], ix[f"s_{b}"]
            steps[f"{a}->{b}"] = rel_stats(point[ia], point[ib], reps[:, ia], reps[:, ib])
        y, origin = df["y"].to_numpy(), df["origin"].to_numpy()
        out["outcomes"][oid] = {
            "n": df.height,
            "pos": int(y.sum()),
            "steps": steps,
            "descriptive": {a: describe(y, df[f"s_{a}"].to_numpy(), origin) for a in ARMS},
        }
    return out


def md_table(res: dict) -> str:
    pct = lambda x: f"{100 * x:+.1f}%"
    lines = [
        "| Outcome | n | positives | Q4 -> Q5 r [95% CI] | Q3 -> Q5 r [95% CI] | Q2 -> Q5 r [95% CI] |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for oid, o in res["outcomes"].items():
        cells = []
        for k in ("q4->q5", "q3->q5", "q2->q5"):
            s = o["steps"][k]
            cells.append(f"{pct(s['r'])} [{pct(s['r_lo'])}, {pct(s['r_hi'])}]")
        lines.append(f"| {oid} | {o['n']:,} | {o['pos']:,} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "| Outcome | Arm | AP | AP of a random ranking | AP / random | AUC |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for oid, o in res["outcomes"].items():
        for a in ("q4", "q5"):
            d = o["descriptive"][a]
            lines.append(
                f"| {oid} | {a.upper()} | {d['ap']:.4f} | {d['baseline_ap']:.4f} | {d['ap_over_baseline']:.2f} | {d['auc']:.3f} |"
            )
    return "\n".join(lines)

