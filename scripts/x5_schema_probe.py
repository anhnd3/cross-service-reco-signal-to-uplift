#!/usr/bin/env python3
"""X5 Step 1: read-only schema probe of the 7 local T-ECD Full payments days (1082..1088), restricted to Small users.

No outcome, label or feature table is touched. Run capped:
    POLARS_MAX_THREADS=4 OMP_NUM_THREADS=4 nice -n 19 uv run python scripts/run_guarded.py --limit-gb 8 -- \
        uv run python scripts/x5_schema_probe.py
Writes docs/dataset_cards/tecd_payments_schema.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import polars as pl

FULL = Path("data/raw/tecd_full/dataset/full")
SMALL = Path("data/raw/tecd/dataset/small")
DAYS = range(1082, 1089)
DAY_US = 86_400_000_000
QS = [0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999]


def qd(s: pl.Series) -> dict:
    return {str(q): round(float(s.quantile(q, "linear")), 6) for q in QS}


def main() -> None:
    su = pl.read_parquet(SMALL / "users.pq", columns=["user_id"])
    n_small = su.height
    lazy_users = su.lazy()
    brands_small = set(pl.read_parquet(SMALL / "brands.pq", columns=["brand_id"])["brand_id"].to_list())
    dom_brands = {dom: set(pl.read_parquet(SMALL / dom / "items.pq", columns=["brand_id"])["brand_id"].drop_nulls().to_list()) for dom in ("retail", "marketplace", "offers")}
    clip = {"rows": 0, "at_min": 0, "at_max": 0, "brand_rows": 0, "brand_in": {k: 0 for k in dom_brands}}
    out: dict = {"days": [DAYS.start, DAYS.stop - 1], "small_users": n_small, "per_day": []}
    users_with_pay: set = set()
    all_rows = 0
    price_parts, rpu_parts = [], []
    brand_counts = pl.DataFrame({"brand_id": [], "n": []}, schema={"brand_id": pl.UInt64, "n": pl.UInt32})
    user_brand_parts = []
    tx_stats = {"rows": 0, "hashes": 0, "hashes_mixed_sign": 0, "hashes_multi_user": 0, "dup_rows": 0, "hash_len": None}
    ts_ok = True
    ts_min_us_in_day, res_checks = None, {}
    for d in DAYS:
        f = FULL / "payments/events" / f"{d:05d}.pq"
        df = (
            pl.scan_parquet(f)
            .join(lazy_users, on="user_id", how="semi")
            .with_columns(pl.col("timestamp").dt.total_microseconds().alias("ts"))
            .drop("timestamp")
            .collect(engine="streaming")
        )
        n = df.height
        all_rows += n
        ts_ok &= bool(((df["ts"] // DAY_US) == d).all())
        us_part = df["ts"] % 1_000_000
        res_checks[d] = {"share_ts_multiple_of_1s": round(float((us_part == 0).mean()), 4), "share_ts_multiple_of_1ms": round(float(((df["ts"] % 1000) == 0).mean()), 4),
                         "distinct_ts_share": round(df["ts"].n_unique() / n, 4)}
        clip["rows"] += n
        clip["at_min"] += int((df["price"] <= -10.0).sum())
        clip["at_max"] += int((df["price"] >= 10.0).sum())
        bb = df["brand_id"].drop_nulls()
        clip["brand_rows"] += bb.len()
        for k, st in dom_brands.items():
            clip["brand_in"][k] += int(bb.is_in(list(st)).sum())
        per_user = df.group_by("user_id").agg(pl.len().alias("n"), (pl.col("price") < 0).sum().alias("neg"), (pl.col("price") > 0).sum().alias("pos"), pl.col("price").sum().alias("sum"),
                                              pl.col("brand_id").n_unique().alias("n_brand"))
        users_with_pay |= set(per_user["user_id"].to_list())
        rpu_parts.append(per_user["n"])
        price_parts.append(df["price"].sample(min(n, 400_000), seed=17))
        bc = df.filter(pl.col("brand_id").is_not_null()).group_by("brand_id").agg(pl.len().cast(pl.UInt32).alias("n"))
        brand_counts = pl.concat([brand_counts, bc]).group_by("brand_id").agg(pl.col("n").sum())
        user_brand_parts.append(per_user.select("n_brand"))
        g = df.group_by("transaction_hash").agg(pl.len().alias("rows"), pl.col("user_id").n_unique().alias("nu"), (pl.col("price") < 0).sum().alias("neg"), (pl.col("price") > 0).sum().alias("pos"))
        tx_stats["rows"] += n
        tx_stats["hashes"] += g.height
        tx_stats["hashes_mixed_sign"] += int(((g["neg"] > 0) & (g["pos"] > 0)).sum())
        tx_stats["hashes_multi_user"] += int((g["nu"] > 1).sum())
        tx_stats["dup_rows"] += n - df.unique().height
        tx_stats["hash_len"] = int(df["transaction_hash"].str.len_chars().max())
        tx_stats.setdefault("rows_per_hash", []).append(g["rows"].value_counts().sort("rows").head(6).rows())
        out["per_day"].append({
            "day": d, "rows": n, "users": per_user.height, "share_of_small_users": round(per_user.height / n_small, 4),
            "rows_per_active_user": {"mean": round(float(per_user["n"].mean()), 3), **qd(per_user["n"].cast(pl.Float64))},
            "neg_share": round(float((df["price"] < 0).mean()), 4), "pos_share": round(float((df["price"] > 0).mean()), 4), "zero_share": round(float((df["price"] == 0).mean()), 6),
            "null_brand_share": round(float(df["brand_id"].is_null().mean()), 4), "null_price": int(df["price"].null_count()), "nan_price": int(df["price"].is_nan().sum()),
            "inf_price": int(df["price"].is_infinite().sum()), "distinct_hash_per_user_mean": round(g.height / per_user.height, 3), "hash_per_row": round(g.height / n, 4),
        })
        del df, per_user, g
    price = pl.concat(price_parts)
    neg, pos = price.filter(price < 0), price.filter(price > 0)
    rpu = pl.concat(rpu_parts)
    ubr = pl.concat(user_brand_parts)["n_brand"]
    bsorted = brand_counts.sort("n", descending=True)
    tot_b = int(bsorted["n"].sum())
    top = [int(bsorted["n"].head(k).sum()) / tot_b for k in (1, 10, 100, 1000)]
    out.update({
        "rows_small_users_total": all_rows,
        "users_with_payment_in_7_days": len(users_with_pay), "share_of_small_users_with_payment_7d": round(len(users_with_pay) / n_small, 4),
        "price_sample_all": {"n": price.len(), "mean": float(price.mean()), "std": float(price.std()), "min": float(price.min()), "max": float(price.max()), **qd(price)},
        "price_negative_sample": {"share": round(neg.len() / price.len(), 4), "quantiles": qd(neg)},
        "price_positive_sample": {"share": round(pos.len() / price.len(), 4), "quantiles": qd(pos)},
        "abs_price_quantiles": qd(price.abs()),
        "price_distinct_in_sample": int(price.n_unique()),
        "rows_per_user_per_day_pooled": {"mean": float(rpu.mean()), **qd(rpu.cast(pl.Float64))},
        "brand": {"distinct_brands": bsorted.height, "brands_in_small_brands_pq": int(bsorted["brand_id"].is_in(list(brands_small)).sum()),
                  "top1_top10_top100_top1000_share_of_nonnull_rows": [round(x, 4) for x in top],
                  "distinct_brands_per_user_day_mean": round(float(ubr.mean()), 3), "distinct_brands_per_user_day_q": qd(ubr.cast(pl.Float64))},
        "transactions": {k: v for k, v in tx_stats.items()},
        "price_clipping": {"share_at_minus10": clip["at_min"] / clip["rows"], "share_at_plus10": clip["at_max"] / clip["rows"]},
        "brand_overlap_with_small_item_catalogs": {k: round(v / clip["brand_rows"], 4) for k, v in clip["brand_in"].items()},
        "timestamp": {"unit": "us", "all_inside_own_day": ts_ok, "resolution_checks": res_checks},
    })
    dst = Path("docs/dataset_cards/tecd_payments_schema.json")
    dst.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out[k] for k in ("rows_small_users_total", "users_with_payment_in_7_days", "share_of_small_users_with_payment_7d")}))


if __name__ == "__main__":
    main()
