"""M1b protocol-closure diagnostics (plan sections 15-16).

* ``drift_diagnosis``  what drives the ~2.4x rise of retail ``view`` volume near day 1208. Uses only
  ``view`` rows and volume statistics (integrity level, all days up to 1308). No outcome is read.
* ``order_jitter``  spacing of consecutive retail ``order`` rows of a user (days < 1264).
* ``reprofile``  G1a tables on the drift-aware calendar, ``confirmed`` = second order >= 24 h later,
  plus cohort thresholds fixed on the **train** origins only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from csr.modules.adoption import calendar_a1 as cal
from csr.modules.adoption.m1a import (
    DAY_US,
    TARGETS,
    a2_coverage,
    first_events,
    gates,
    load_outcomes,
    md,
    origin_stats,
    scan_halfday,
)
from csr.modules.adoption.sources.tecd import day_files


# ---------------------------------------------------------------- drift diagnosis
def drift_diagnosis(root: Path) -> dict:
    """Decompose retail view volume per day: users, intensity, new users, subdomain mix, catalog."""
    rows, items = [], []
    for f in day_files(root, "retail"):  # all 227 days, `view` rows only
        lf = pl.scan_parquet(f).filter(pl.col("action_type") == "view")
        d = int(f.stem)
        ud = lf.group_by("user_id", "subdomain").agg(pl.len().alias("n")).collect(engine="streaming")
        rows.append(ud.with_columns(pl.lit(d).alias("day")))
        items.append({"day": d, "items": lf.select(pl.col("item_id").n_unique()).collect().item()})
    ud = pl.concat(rows)  # (user, subdomain, day) -> n   ~ a few thousand rows per day
    first_view = ud.group_by("user_id").agg(pl.col("day").min().alias("first_day"))
    ud = ud.join(first_view, on="user_id")
    per_user = ud.group_by("day", "user_id").agg(pl.col("n").sum(), pl.col("first_day").first())
    daily = per_user.group_by("day").agg(
        pl.col("n").sum().alias("rows"), pl.len().alias("users"),
        pl.col("n").median().alias("rows_per_user_p50"), pl.col("n").quantile(0.9).alias("rows_per_user_p90"),
        pl.col("n").filter(pl.col("first_day") < 1200).sum().alias("rows_old_users"),
        (pl.col("first_day") < 1200).sum().alias("users_old"),
        pl.col("n").filter(pl.col("first_day") >= 1200).sum().alias("rows_new_users"),
    ).join(pl.DataFrame(items), on="day").sort("day")
    sub = ud.group_by("day", "subdomain").agg(pl.col("n").sum()).pivot(on="subdomain", index="day", values="n").fill_null(0).sort("day")
    # single change point on log rows (least squares, two levels)
    y = np.log(daily["rows"].to_numpy().astype(float))
    days = daily["day"].to_numpy()
    sse = [(((y[:k] - y[:k].mean()) ** 2).sum() + ((y[k:] - y[k:].mean()) ** 2).sum(), k) for k in range(10, len(y) - 10)]
    k = min(sse)[1]
    cp = int(days[k])

    def seg(a: int, b: int) -> dict:
        s = daily.filter((pl.col("day") >= a) & (pl.col("day") <= b))
        ss = sub.filter((pl.col("day") >= a) & (pl.col("day") <= b))
        tot = ss.drop("day").sum_horizontal().sum()
        return {
            "days": [a, b], "rows_per_day": round(float(s["rows"].mean())), "users_per_day": round(float(s["users"].mean())),
            "rows_per_user_mean": round(float(s["rows"].sum() / s["users"].sum()), 1),
            "rows_per_user_p50": round(float(s["rows_per_user_p50"].mean()), 1), "rows_per_user_p90": round(float(s["rows_per_user_p90"].mean()), 1),
            "share_rows_new_users(first view>=1200)": round(float(s["rows_new_users"].sum() / s["rows"].sum()), 4),
            "rows_per_old_user": round(float(s["rows_old_users"].sum() / s["users_old"].sum()), 1),
            "distinct_items_per_day": round(float(s["items"].mean())),
            "subdomain_share": {c: round(float(ss[c].sum() / tot), 4) for c in ss.columns if c != "day"},
        }

    blocks = (
        daily.with_columns(((pl.col("day") - cal.T_START) // 7).alias("w")).group_by("w")
        .agg(pl.col("day").min().alias("from_day"), pl.col("rows").mean().round(0).alias("rows/day"),
             pl.col("users").mean().round(0).alias("users/day"), (pl.col("rows").sum() / pl.col("users").sum()).round(1).alias("rows/user"))
        .sort("w").drop("w")
    )
    return {
        "change_point_day": cp,
        "before": seg(1180, cp - 1 if cp > 1180 else 1207), "after": seg(max(cp, 1215), 1263), "tail_1264_1308": seg(1264, 1308),
        "weekly": blocks,
    }


# ---------------------------------------------------------------- order spacing
def order_jitter(orders: pl.DataFrame) -> dict:
    """Gaps (seconds) between consecutive retail order rows of the same user."""
    o = orders.sort("user_id", "ts").with_columns(
        ((pl.col("ts") - pl.col("ts").shift(1).over("user_id")) / 1e6).alias("gap_s")
    ).drop_nulls("gap_s")
    g = o["gap_s"]
    bounds = [("<=1s", 1), ("<=1min", 60), ("<=1h", 3600), ("<=12h", 43_200), ("<=24h", 86_400)]
    shares, prev = {}, -1.0
    for name, b in bounds:
        shares[name] = round(float(((g > prev) & (g <= b)).mean()), 4)
        prev = b
    shares[">24h"] = round(float((g > 86_400).mean()), 4)
    day_part = orders.with_columns(((pl.col("ts") % DAY_US) / 3.6e9).floor().alias("hour")).group_by("hour").len().sort("hour")
    return {
        "gap_quantiles_s": {str(q): round(float(g.quantile(q)), 3) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)},
        "gap_share": shares,
        "orders_by_hour_share_max": round(float(day_part["len"].max() / day_part["len"].sum()), 4),
        "pairs": g.len(),
    }


# ---------------------------------------------------------------- cohorts
def _hi_rule(tid: str) -> tuple[str, str | None]:
    """(click column, optional extra high-intent column) of the target."""
    return {"A1": ("clk_ret_30", "atc_30"), "B1": ("clk_mkt_30", "like_mkt_30"), "B2": ("clk_off_30", "like_off_30")}[tid]


def cohort_tables(slim: dict[int, pl.DataFrame], firsts: dict, splits: dict[int, str], train_origins: tuple[int, ...]) -> tuple[dict, pl.DataFrame]:
    """Click thresholds from the pooled **train** distribution, then cohort sizes and prevalence."""
    thr = {}
    for tid in TARGETS:
        col, _ = _hi_rule(tid)
        pooled = pl.concat([slim[d].filter(pl.col(col) > 0)[col] for d in train_origins])
        thr[tid] = {"click_col": col, "n_users_with_click_pooled": pooled.len(),
                    "quantiles": {str(q): float(pooled.quantile(q)) for q in (0.5, 0.75, 0.9, 0.95, 0.99)},
                    "threshold_p90": int(np.ceil(float(pooled.quantile(0.9))))}
    out = []
    for d, base in slim.items():
        t, c = d * DAY_US, d * DAY_US - DAY_US // 2
        for tid, (dom, _) in TARGETS.items():
            col, extra = _hi_rule(tid)
            x = base.join(firsts[tid], on="user_id", how="left").filter(pl.col("fo_ts").is_null() | (pl.col("fo_ts") >= c))
            y = ((pl.col("fo_ts") >= t) & (pl.col("fo_ts") < t + cal.H_DAYS * DAY_US)).fill_null(False)
            hi = (pl.col(col) >= thr[tid]["threshold_p90"]) | (pl.col(extra) > 0)
            naive = pl.col(f"n_{dom}") == 0
            x = x.with_columns(
                pl.when(naive).then(pl.lit("C-Naive")).when(hi).then(pl.lit("C-HighIntent")).otherwise(pl.lit("C-Aware")).alias("cohort"),
                y.alias("y"),
            )
            g = x.group_by("cohort").agg(pl.len().alias("eligible"), pl.col("y").sum().alias("pos"))
            for r in g.iter_rows(named=True):
                out.append({"target": tid, "origin": d, "split": splits[d], **r, "prevalence": round(r["pos"] / max(r["eligible"], 1), 6)})
    df = pl.DataFrame(out)
    agg = (
        df.group_by("target", "split", "cohort").agg(pl.col("eligible").sum(), pl.col("pos").sum())
        .with_columns((pl.col("pos") / pl.col("eligible")).round(6).alias("prevalence")).sort("target", "split", "cohort")
    )
    return thr, agg


# ---------------------------------------------------------------- re-profile on the new calendar
SLIM_COLS = ["user_id", "first_ts", "n_retail", "n_marketplace", "n_offers", "atc_30", "clk_ret_30", "clk_mkt_30", "like_mkt_30",
             "clk_off_30", "like_off_30"]


def reprofile(root: Path, hd_dir: Path, out_md: Path, out_json: Path, calendar: str = "main") -> dict:
    c = cal.SENSITIVITY.get(calendar) or cal.MAIN
    problems = cal.check_all()
    assert not any(problems.values()), problems
    hd = scan_halfday(hd_dir)
    first_ev = first_events(hd)
    outcomes = load_outcomes(root)
    firsts = {k: v.group_by("user_id").agg(pl.col("ts").min().alias("fo_ts")) for k, v in outcomes.items()}

    stats_rows, slim, bases, splits, prev, posu = [], {}, {}, {}, {}, {}
    for split, origins in (("train", c.train), ("val", c.val)):
        for d in origins:
            rows, pu, base = origin_stats(hd, first_ev, outcomes, firsts, d, split, prev.get(d - 7, {}), conf_mode="24h")
            prev[d] = pu
            posu[d] = pu
            stats_rows += rows
            slim[d] = base.select(SLIM_COLS)
            bases[d] = base.select("user_id")
            splits[d] = split
    stats = pl.DataFrame(stats_rows, infer_schema_length=None)
    gate = gates(stats)
    uniq = []
    for tid in TARGETS:
        for split, origins in (("train", c.train), ("val", c.val)):
            ids = pl.concat([posu[d][tid] for d in origins])
            uniq.append({"target": tid, "split": split, "positive_rows": ids.len(), "unique_positive_users": ids.n_unique(),
                         "repeat_rate": round(1 - ids.n_unique() / max(ids.len(), 1), 4)})
    uniq_df = pl.DataFrame(uniq)
    thr, cohorts = cohort_tables(slim, firsts, splits, c.train)
    last_train = stats.filter((pl.col("target") == "A1") & (pl.col("origin") == c.train[-1]))["eligible"].item()
    pop = stats.filter(pl.col("target") == "A1").select(
        "origin", "split", "active_burn_users", "eligible", (pl.col("eligible") / last_train).round(3).alias("share_of_last_train"))
    a2 = a2_coverage(root, outcomes["A1"], bases)
    a2 = {k: v for k, v in a2.items() if k in ("orders_with_category", "category", "subcategory")}
    drop_origins = pop.filter(pl.col("share_of_last_train") < 0.25)["origin"].to_list()
    res = {"unique": uniq, "calendar": c.name, "train": c.train, "val": c.val, "origins_below_25pct": drop_origins, "gates": gate,
           "cohort_thresholds": thr, "a2": a2}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1, default=str))
    sec = [f"# T-ECD Small: M1b re-profile on calendar `{c.name}` (train + val only)", "",
           (
               "`confirmed` = a second outcome at least 24 h after the first one inside [t, t + 28d); it is null when that window "
               f"would reach day {cal.DISCOVERY_END}."
           ), "",
           "## G1a on the new calendar", "", "```json", json.dumps(gate, indent=1), "```", "",
           "## Eligible population and burn-in rule (25% of the last train origin)", "", md(pop), "",
           "## Per origin x target", "", md(stats), "",
           "## Unique positive users", "", md(uniq_df), "",
           "## Cohort thresholds (pooled train only)", "", "```json", json.dumps(thr, indent=1), "```", "",
           "## Cohort sizes and prevalence", "", md(cohorts), "",
           "## A2 coverage", "", "```json", json.dumps(a2, indent=1, default=str), "```", ""]
    out_md.write_text("\n".join(sec))
    return res
