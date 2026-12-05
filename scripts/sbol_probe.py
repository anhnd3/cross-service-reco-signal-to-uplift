#!/usr/bin/env python3
"""SBOL probe for X3 (read-only; no model, no metric). Answers what a row is, the time span and granularity, what ``is_sold`` means, whether first adoption is definable,
whether the 1,345 features move with ``timestamp``, whether other products can be source domains, and how many positives a weekly landmarking design would have.

    python scripts/run_guarded.py --limit-gb 28 -- uv run python scripts/sbol_probe.py        (POLARS_MAX_THREADS=6, nice 19)

Never loads the 1,345 feature columns at once: the four key columns are read whole, the features only for ~2,000 users and ~50 random columns. Writes
artifacts/x3/sbol_probe.json.
"""
import json
import resource
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/raw/sbol/sbolpro_merged_final.pqt"
OUT = ROOT / "artifacts/x3/sbol_probe.json"
SEED = 17
DAY_US = 86_400_000_000


def vc(s: pl.Series, top: int = 30) -> dict:
    d = s.value_counts(sort=True).head(top)
    return {str(a): int(b) for a, b in zip(d[s.name], d["count"], strict=True)}


def q(a: np.ndarray, qs=(0, 1, 5, 25, 50, 75, 95, 99, 100)) -> dict:
    return {str(x): float(np.percentile(a, x)) for x in qs} if len(a) else {}


def main() -> None:
    res: dict = {"file": str(SRC.relative_to(ROOT)), "file_bytes": SRC.stat().st_size}
    schema = pl.scan_parquet(SRC).collect_schema()
    res["n_columns"] = len(schema)
    res["non_feature_columns"] = [c for c in schema if not c.startswith("feature_")]
    res["n_feature_columns"] = sum(c.startswith("feature_") for c in schema)
    k = pl.scan_parquet(SRC).select("timestamp", "user_id", "product_id", "is_sold").collect()
    ts_us = k["timestamp"].dt.epoch("us")
    k = k.with_columns(ts_us.alias("t"))
    n = k.height
    res["rows"], res["users"], res["products"] = n, k["user_id"].n_unique(), sorted(k["product_id"].unique().to_list())

    # ---- time span and granularity
    tmin, tmax = k["timestamp"].min(), k["timestamp"].max()
    res["time"] = {"min": str(tmin), "max": str(tmax), "span_days": (tmax - tmin).days + 1, "distinct_timestamps": k["timestamp"].n_unique(),
                   "distinct_dates": k["timestamp"].dt.date().n_unique(), "rows_with_nonmidnight_time": int((k["timestamp"] != k["timestamp"].dt.truncate("1d")).sum()),
                   "hour_of_day": vc(k["timestamp"].dt.hour().alias("hour"), 24), "weekday": vc(k["timestamp"].dt.weekday().alias("wd"), 7)}
    dates = np.sort(k["timestamp"].dt.date().unique().to_numpy())
    gaps = np.diff(dates).astype("timedelta64[D]").astype(int)
    res["time"]["date_gap_days"] = {str(a): int(b) for a, b in zip(*np.unique(gaps, return_counts=True), strict=True)} if len(gaps) else {}
    per_date = k.group_by(k["timestamp"].dt.date().alias("d")).agg(pl.len().alias("n"), pl.col("user_id").n_unique().alias("u")).sort("d")
    res["time"]["rows_per_date"] = q(per_date["n"].to_numpy())
    res["time"]["users_per_date"] = q(per_date["u"].to_numpy())
    res["time"]["rows_by_month"] = {str(a): int(b) for a, b in k.group_by(k["timestamp"].dt.strftime("%Y-%m").alias("m")).agg(pl.len()).sort("m").iter_rows()}

    # ---- what a row is
    ut = k.group_by("user_id", "timestamp").agg(pl.len().alias("n"), pl.col("product_id").n_unique().alias("np"))
    res["row_identity"] = {
        "distinct_user_timestamp": ut.height, "rows_per_user_timestamp": q(ut["n"].to_numpy()), "dup_user_timestamp_product_rows": int(n - k.select("user_id", "timestamp", "product_id").unique().height),
        "distinct_user_product": k.select("user_id", "product_id").unique().height, "rows_per_user": q(k.group_by("user_id").len()["len"].to_numpy()),
        "users_with_one_row": int((k.group_by("user_id").len()["len"] == 1).sum()),
        "timestamps_per_user": q(k.group_by("user_id").agg(pl.col("timestamp").n_unique().alias("n"))["n"].to_numpy()),
        "products_per_user": q(k.group_by("user_id").agg(pl.col("product_id").n_unique().alias("n"))["n"].to_numpy()),
    }
    tpu = k.group_by("user_id").agg(pl.col("timestamp").n_unique().alias("n"))["n"].to_numpy()
    res["row_identity"]["users_with_ge2_timestamps"] = int((tpu >= 2).sum())

    # ---- is_sold
    res["is_sold"] = {"values": vc(k["is_sold"]), "rate": float(k["is_sold"].mean())}
    pp = k.group_by("product_id").agg(pl.len().alias("rows"), pl.col("user_id").n_unique().alias("users"), pl.col("is_sold").sum().alias("sold_rows"),
                                      pl.col("is_sold").mean().alias("rate"), pl.col("user_id").filter(pl.col("is_sold") == 1).n_unique().alias("users_with_sale")).sort("product_id")
    res["per_product"] = {str(r["product_id"]): {kk: (float(v) if kk == "rate" else int(v)) for kk, v in r.items() if kk != "product_id"} for r in pp.iter_rows(named=True)}
    up = k.group_by("user_id", "product_id").agg(pl.len().alias("rows"), pl.col("is_sold").sum().alias("sold_rows"), pl.col("t").filter(pl.col("is_sold") == 1).min().alias("t_first_sale"),
                                                  pl.col("t").filter(pl.col("is_sold") == 1).n_unique().alias("sale_timestamps"), pl.col("t").min().alias("t_first_row"),
                                                  pl.col("t").max().alias("t_last_row"))
    sold = up.filter(pl.col("sold_rows") > 0)
    res["first_adoption"] = {
        "user_product_pairs": up.height, "pairs_with_sale": sold.height, "pairs_with_ge2_sale_rows": int((sold["sold_rows"] >= 2).sum()), "pairs_with_ge2_sale_timestamps": int((sold["sale_timestamps"] >= 2).sum()),
        "sold_rows_per_sold_pair": vc(sold["sold_rows"].alias("sold_rows"), 10), "rows_per_pair": q(up["rows"].to_numpy()), "rows_per_sold_pair": q(sold["rows"].to_numpy()),
        "users_with_any_sale": int(sold["user_id"].n_unique()), "users_with_sale_in_ge2_products": int((sold.group_by("user_id").len()["len"] >= 2).sum()),
        "products_sold_per_selling_user": vc(sold.group_by("user_id").len()["len"].alias("n_products"), 19),
    }
    # does the product keep being offered after a sale (rows after the first sale of the same user and product)?
    after = k.join(sold.select("user_id", "product_id", "t_first_sale"), on=["user_id", "product_id"]).filter(pl.col("t") > pl.col("t_first_sale"))
    res["first_adoption"]["rows_after_first_sale_same_pair"] = after.height
    res["first_adoption"]["pairs_with_rows_after_first_sale"] = after.select("user_id", "product_id").unique().height
    res["first_adoption"]["pairs_with_sale_not_on_last_row_time"] = int((sold["t_first_sale"] < sold["t_last_row"]).sum())
    res["first_adoption"]["sale_rows_at_first_row_time"] = int((sold["t_first_sale"] == sold["t_first_row"]).sum())
    # is a sold row preceded by unsold rows of the same pair (an offer that converts) or is the first row already a sale?
    res["first_adoption"]["sold_pairs_with_unsold_row_before_sale"] = int(
        k.join(sold.select("user_id", "product_id", "t_first_sale"), on=["user_id", "product_id"]).filter((pl.col("t") < pl.col("t_first_sale")) & (pl.col("is_sold") == 0))
        .select("user_id", "product_id").unique().height)

    # ---- cross-product histories: first-sale and first-row matrices (users x products)
    uids = np.sort(k["user_id"].unique().to_numpy())
    prods = res["products"]
    pix = {p: i for i, p in enumerate(prods)}
    big = np.iinfo(np.int64).max
    fs = np.full((len(uids), len(prods)), big, np.int64)
    fr = np.full((len(uids), len(prods)), big, np.int64)
    ui = np.searchsorted(uids, up["user_id"].to_numpy())
    pi = np.array([pix[p] for p in up["product_id"].to_numpy()])
    fr[ui, pi] = up["t_first_row"].to_numpy()
    m = up["t_first_sale"].is_not_null().to_numpy()
    fs[ui[m], pi[m]] = up["t_first_sale"].to_numpy()[m]

    def other_min(a: np.ndarray, j: int) -> np.ndarray:
        return np.delete(a, j, axis=1).min(1)

    cross = {}
    for p in prods:
        j = pix[p]
        ev = fs[:, j] < big
        if not ev.any():
            continue
        t = fs[ev, j]
        om_sale, om_row = other_min(fs, j)[ev], other_min(fr, j)[ev]
        cross[str(p)] = {"first_sales": int(ev.sum()), "with_other_product_sale_strictly_before": int((om_sale < t).sum()), "with_other_product_row_strictly_before": int((om_row < t).sum()),
                         "with_other_product_row_at_or_before": int((om_row <= t).sum()), "with_any_earlier_row_of_own_product": int((fr[ev, j] < t).sum())}
    res["cross_product"] = cross

    # ---- landmarking: weekly origins, first sale of product P in (o, o+H] among users with no sale of P at or before o and a row at or before o
    t0 = int(k["t"].min()) // DAY_US * DAY_US
    t1 = int(k["t"].max())
    land: dict = {}
    for H in (7, 14, 28):
        origins = [o for o in range(t0 + 7 * DAY_US, t1 - H * DAY_US + 1, 7 * DAY_US)]
        per = {}
        any_row = np.minimum(fr.min(1), big)
        for p in prods:
            j = pix[p]
            pos, elig = [], []
            for o in origins:
                seen = any_row <= o
                not_yet = fs[:, j] > o
                pos.append(int((seen & not_yet & (fs[:, j] <= o + H * DAY_US)).sum()))
                elig.append(int((seen & not_yet).sum()))
            per[str(p)] = {"origins": len(origins), "positives_per_origin": pos, "eligible_per_origin": elig, "positives_total": int(sum(pos)), "positives_median": float(np.median(pos)) if pos else 0.0,
                           "origins_ge30": int(sum(x >= 30 for x in pos)), "origins_ge100": int(sum(x >= 100 for x in pos))}
        land[f"H{H}"] = per
    res["landmarking"] = land
    res["landmarking_note"] = "weekly origins from the first date + 7 days; positive = first sale of the product in (origin, origin + H days] by a user observed (any row) at or before the origin and with no sale of it at or before the origin"
    del fs, fr

    # ---- features: static snapshot or time-stamped? ~2,000 users with >= 2 timestamps, ~50 random columns, read for those users only
    rng = np.random.default_rng(SEED)
    multi = k.group_by("user_id").agg(pl.col("timestamp").n_unique().alias("n")).filter(pl.col("n") >= 2)["user_id"].to_numpy()
    sample = rng.choice(multi, size=min(2000, len(multi)), replace=False)
    feat_cols = [f"feature_{i}" for i in sorted(rng.choice(res["n_feature_columns"], 50, replace=False).tolist())]
    f = pl.scan_parquet(SRC).filter(pl.col("user_id").is_in(sample.tolist())).select(["user_id", "timestamp", "product_id", "is_sold", *feat_cols]).collect()
    res["features"] = {"sample_users": len(sample), "sample_users_ge2_timestamps_pool": len(multi), "columns": feat_cols, "rows_read": f.height}
    # between timestamps: one value per (user, timestamp) (first row), then n_unique over the timestamps of the user
    first = f.sort("timestamp").group_by("user_id", "timestamp", maintain_order=True).agg([pl.col(c).first() for c in feat_cols])
    nu_t = first.group_by("user_id").agg([pl.col(c).n_unique().alias(c) for c in feat_cols])
    vary_t = nu_t.select(feat_cols).to_numpy() > 1                      # users x columns
    # within a timestamp: values differ between the product rows of the same (user, timestamp)
    nu_w = f.group_by("user_id", "timestamp").agg([pl.col(c).n_unique().alias(c) for c in feat_cols])
    multi_row = f.group_by("user_id", "timestamp").len().filter(pl.col("len") >= 2)
    vary_w = nu_w.join(multi_row.select("user_id", "timestamp"), on=["user_id", "timestamp"]).select(feat_cols).to_numpy() > 1
    res["features"].update({
        "frac_user_column_pairs_varying_between_timestamps": float(vary_t.mean()), "frac_columns_varying_for_any_sampled_user": float(vary_t.any(0).mean()),
        "frac_columns_varying_for_ge10pct_of_users": float((vary_t.mean(0) >= 0.10).mean()), "frac_columns_varying_for_ge50pct_of_users": float((vary_t.mean(0) >= 0.50).mean()),
        "per_column_frac_users_varying": q(vary_t.mean(0)), "frac_users_with_any_varying_column": float(vary_t.any(1).mean()), "frac_columns_never_varying": float((~vary_t.any(0)).mean()),
        "user_timestamp_groups_with_ge2_rows": int(vary_w.shape[0]), "frac_group_column_pairs_varying_within_timestamp": float(vary_w.mean()) if vary_w.size else None,
        "frac_columns_varying_within_timestamp_for_any_group": float(vary_w.any(0).mean()) if vary_w.size else None,
        "null_rate_per_column": q(np.array([f[c].null_count() / f.height for c in feat_cols])),
        "nan_rate_per_column": q(np.array([float(f[c].is_nan().sum()) / f.height for c in feat_cols])),
        "frac_columns_integer_valued": float(np.mean([bool(((f[c].drop_nulls().drop_nans() % 1) == 0).all()) for c in feat_cols])),
        "frac_columns_binary": float(np.mean([f[c].drop_nulls().drop_nans().n_unique() <= 2 for c in feat_cols])),
    })
    # timing of the features around a sale: share of consecutive-timestamp transitions of a user with >= 1 changed sampled column, by whether the later timestamp has a sale row,
    # and by whether the earlier one had (a feature that encodes "has bought" would change at or just after the sale day)
    ft = f.sort("timestamp").group_by("user_id", "timestamp", maintain_order=True).agg([pl.col(c).first() for c in feat_cols] + [pl.col("is_sold").max().alias("sale")])
    chg = ft.with_columns([(pl.col(c) != pl.col(c).shift(1).over("user_id")).fill_null(False).alias(f"d_{c}") for c in feat_cols])
    chg = chg.with_columns(pl.any_horizontal([f"d_{c}" for c in feat_cols]).alias("changed"), pl.col("sale").shift(1).over("user_id").alias("sale_prev"),
                           pl.col("timestamp").shift(1).over("user_id").alias("t_prev")).filter(pl.col("t_prev").is_not_null())
    res["features"]["transitions"] = {"n": chg.height,
                                      "changed_share_when_later_timestamp_has_sale": float(chg.filter(pl.col("sale") == 1)["changed"].mean()), "n_later_has_sale": int((chg["sale"] == 1).sum()),
                                      "changed_share_when_later_timestamp_has_no_sale": float(chg.filter(pl.col("sale") == 0)["changed"].mean()),
                                      "changed_share_when_earlier_timestamp_had_sale": float(chg.filter(pl.col("sale_prev") == 1)["changed"].mean()), "n_earlier_had_sale": int((chg["sale_prev"] == 1).sum()),
                                      "changed_share_when_earlier_timestamp_had_no_sale": float(chg.filter(pl.col("sale_prev") == 0)["changed"].mean()),
                                      "median_days_between_timestamps": float(chg.select((pl.col("timestamp") - pl.col("t_prev")).dt.total_days().median()).item())}
    # same, restricted to the users whose timestamps are spread over >= 14 days (a month-long snapshot would show drift there)
    span = f.group_by("user_id").agg(((pl.col("timestamp").max() - pl.col("timestamp").min()).dt.total_days()).alias("span"))
    wide = span.filter(pl.col("span") >= 14)["user_id"].to_numpy()
    sel = np.isin(nu_t["user_id"].to_numpy(), wide)
    res["features"]["users_with_span_ge14d_in_sample"] = int(sel.sum())
    res["features"]["frac_pairs_varying_between_timestamps_span_ge14d"] = float(vary_t[sel].mean()) if sel.any() else None

    res["peak_rss_gb_ru_maxrss"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576, 2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"rows": res["rows"], "users": res["users"], "peak_rss_gb": res["peak_rss_gb_ru_maxrss"]}))


if __name__ == "__main__":
    sys.exit(main())
