#!/usr/bin/env python3
"""Facts-only probe of the T-ECD Small reviews domain (and schema checks of the other local history/receipts files).

No label, outcome, cohort, model or score; no val, gap or test origin is read (coverage numbers use the train origins 1150 and 1220 only).
Run:  POLARS_MAX_THREADS=6 OMP_NUM_THREADS=6 nice -n 19 python scripts/run_guarded.py --limit-gb 8 -- .venv/bin/python scripts/tecd_reviews_probe.py
Output: docs/dataset_cards/tecd_reviews_probe.json (the markdown card is written by hand from it).
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/tecd/dataset/small"
HIST = ROOT / "data/interim/history_small"
RCPT = ROOT / "data/interim/receipts_small"
DAY_US = 86_400_000_000
OUT = ROOT / "docs/dataset_cards/tecd_reviews_probe.json"
res: dict = {}


def day_of(p: Path) -> int:
    return int(re.match(r"(\d+)", p.name).group(1))


def schema_of(p: Path) -> tuple:
    return tuple((f.name, str(f.type)) for f in pq.read_schema(p))


def inventory(files: list[Path]) -> dict:
    days = sorted(day_of(f) for f in files)
    schemas = Counter(schema_of(f) for f in files)
    rows = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    missing = sorted(set(range(days[0], days[-1] + 1)) - set(days))
    return {"files": len(files), "day_lo": days[0], "day_hi": days[-1], "missing_days": missing[:20], "n_missing": len(missing),
            "rows": rows, "bytes": sum(f.stat().st_size for f in files),
            "n_distinct_schemas": len(schemas), "schema": [list(x) for x in next(iter(schemas))],
            "schema_counts": [c for c in schemas.values()]}


def manifest(dirp: Path) -> dict:
    last = {}
    for ln in (dirp / "manifest.jsonl").read_text().splitlines():
        if ln.strip():
            e = json.loads(ln)
            last[e["day"]] = e
    st = Counter(e["status"] for e in last.values())
    rows = [e["rows"] for e in last.values() if e["status"] == "ok"]
    raw_rows = sum(e["raw_rows"] for e in last.values() if e["status"] == "ok")
    s = pl.Series(rows)
    return {"days": len(last), "status": dict(st), "rows_total": int(s.sum()), "raw_rows_total": raw_rows,
            "small_share_of_full": round(float(s.sum()) / raw_rows, 5),
            "rows_per_day": {"min": int(s.min()), "p5": float(s.quantile(0.05)), "median": float(s.median()), "p95": float(s.quantile(0.95)), "max": int(s.max())},
            "days_with_zero_rows": sorted(d for d, e in last.items() if e["status"] == "ok" and e["rows"] == 0)[:20],
            "hf_revisions": sorted({e.get("hf_revision", "") for e in last.values()})}


# ---------------------------------------------------------------- 1. reviews: inventory
rev_hist = sorted(HIST.joinpath("reviews").glob("*.parquet"))
rev_small = sorted(RAW.joinpath("reviews").glob("*.pq"))
res["reviews_files"] = {"history_0_1081": inventory(rev_hist), "small_1082_plus": inventory(rev_small)}
res["reviews_history_manifest"] = manifest(HIST / "reviews")

# embedding null counts from parquet statistics (no embedding is read)
def emb_nulls(files: list[Path]) -> dict:
    n = nn = nnone = 0
    for f in files:
        md = pq.ParquetFile(f).metadata
        ci = [i for i in range(md.num_columns) if md.schema.column(i).path.startswith("embedding")][0]
        for rg in range(md.num_row_groups):
            c = md.row_group(rg).column(ci)
            n += md.row_group(rg).num_rows
            if c.statistics is not None and c.statistics.has_null_count:
                nn += c.statistics.null_count
            else:
                nnone += md.row_group(rg).num_rows
    return {"rows": n, "null": nn, "rows_without_stats": nnone}


res["embedding_nulls_from_stats"] = {"history": emb_nulls(rev_hist), "small": emb_nulls(rev_small)}

# ---------------------------------------------------------------- 2. reviews: contents (no embedding column is read)
frames = []
for f in rev_hist + rev_small:
    d = day_of(f)
    df = pl.read_parquet(f, columns=["timestamp", "user_id", "brand_id", "rating", "text"]).with_columns(
        pl.col("timestamp").dt.total_microseconds().alias("ts"),
        pl.lit(d, dtype=pl.Int32).alias("fday"),
        pl.col("text").str.len_chars().alias("text_len"),
        pl.lit(f.parent.name == "reviews" and f.suffix == ".pq").alias("is_small_file"),
    ).drop("timestamp", "text")
    frames.append(df)
rv = pl.concat(frames)
users = pl.read_parquet(RAW / "users.pq", columns=["user_id"])
n_users_small = users.height
rv = rv.with_columns((pl.col("ts") // DAY_US).cast(pl.Int32).alias("day"))
res["reviews_all"] = {
    "rows": rv.height, "users": rv["user_id"].n_unique(), "brands": rv["brand_id"].n_unique(),
    "small_users_total": n_users_small,
    "nulls": {c: int(rv[c].null_count()) for c in ("user_id", "brand_id", "rating", "ts", "text_len")},
    "ts_outside_own_day_rows": int((rv["day"] != rv["fday"]).sum()),
    "ts_min_day": int(rv["day"].min()), "ts_max_day": int(rv["day"].max()),
    "users_not_in_small_users": int(rv.select("user_id").unique().join(users, on="user_id", how="anti").height),
    "rating_counts": {int(r["rating"]): int(r["n"]) for r in rv.group_by("rating").agg(pl.len().alias("n")).sort("rating").iter_rows(named=True)},
    "rating_mean": float(rv["rating"].mean()),
    "text_non_null_share": float(rv["text_len"].is_not_null().mean()),
    "text_len_quantiles_nonnull": {str(q): float(rv["text_len"].drop_nulls().quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
    "exact_duplicate_rows_user_ts_brand_rating": int(rv.height - rv.select("user_id", "ts", "brand_id", "rating").unique().height),
}
uc = rv.group_by("user_id").agg(pl.len().alias("n"), pl.col("brand_id").n_unique().alias("nb"), pl.col("day").n_unique().alias("nd"))
res["reviews_per_user"] = {
    "rows_q": {str(q): float(uc["n"].quantile(q)) for q in (0.25, 0.5, 0.75, 0.95, 0.99)}, "rows_max": int(uc["n"].max()),
    "share_users_1_review": float((uc["n"] == 1).mean()),
    "brands_q": {str(q): float(uc["nb"].quantile(q)) for q in (0.5, 0.95)},
    "active_days_q": {str(q): float(uc["nd"].quantile(q)) for q in (0.5, 0.95)},
    "share_users_with_repeat_brand": float((uc["n"] > uc["nb"]).mean()),
}
pd = rv.group_by("day").agg(pl.len().alias("rows"), pl.col("user_id").n_unique().alias("users")).sort("day")
def qs(s: pl.Series) -> dict:
    return {"min": int(s.min()), "p5": float(s.quantile(0.05)), "median": float(s.median()), "p95": float(s.quantile(0.95)), "max": int(s.max())}
res["reviews_per_day"] = {
    "days_with_rows": pd.height, "rows": qs(pd["rows"]), "users": qs(pd["users"]),
    "rows_in_days_0_364": qs(pd.filter(pl.col("day") < 365)["rows"]),
    "rows_in_days_365_729": qs(pd.filter((pl.col("day") >= 365) & (pl.col("day") < 730))["rows"]),
    "rows_in_days_730_1081": qs(pd.filter((pl.col("day") >= 730) & (pl.col("day") < 1082))["rows"]),
    "rows_in_days_1082_1308": qs(pd.filter(pl.col("day") >= 1082)["rows"]),
    "days_below_100_rows_in_1082_1308": int(pd.filter((pl.col("day") >= 1082) & (pl.col("rows") < 100)).height),
    "mean_rows_per_day_by_quarter_of_history": {
        f"{lo}-{lo + 269}": float(pd.filter((pl.col("day") >= lo) & (pl.col("day") < lo + 270))["rows"].sum() / 270) for lo in range(0, 1350, 270)},
    "rows_by_day_sample": {int(r["day"]): int(r["rows"]) for r in pd.filter(pl.col("day").is_in([0, 1, 2, 3, 4, 5, 6, 7, 30, 100, 300, 516, 730, 1022, 1081, 1082, 1150, 1220])).iter_rows(named=True)},
}

# ---------------------------------------------------------------- 3. what an event refers to: brand ids against the catalogues
cat = {}
for d in ("retail", "marketplace", "offers"):
    it = pl.read_parquet(RAW / d / "items.pq", columns=["brand_id"])
    cat[d] = set(it["brand_id"].drop_nulls().unique().to_list())
emb_tbl = pl.read_parquet(RAW / "brands.pq", columns=["brand_id"]).with_columns(
    pl.read_parquet(RAW / "brands.pq", columns=["embedding"])["embedding"].is_not_null().alias("has_emb"))
small_brands = set(emb_tbl["brand_id"].to_list())
small_emb = set(emb_tbl.filter(pl.col("has_emb"))["brand_id"].to_list())
full_brands = ROOT / "data/raw/tecd_full/dataset/full/brands.pq"
full_set, full_emb = set(), set()
if full_brands.exists():
    fb = pl.read_parquet(full_brands, columns=["brand_id"])
    fb = fb.with_columns(pl.read_parquet(full_brands, columns=["embedding"])["embedding"].is_not_null().alias("has_emb"))
    full_set = set(fb["brand_id"].to_list())
    full_emb = set(fb.filter(pl.col("has_emb"))["brand_id"].to_list())
bc = rv.group_by("brand_id").agg(pl.len().alias("n"), pl.col("user_id").n_unique().alias("u")).sort("n", descending=True)
tot = int(bc["n"].sum())
def share(s: set) -> dict:
    m = bc.filter(pl.col("brand_id").is_in(list(s)))
    return {"brands": int(m.height), "brand_share": round(m.height / bc.height, 5), "row_share": round(int(m["n"].sum()) / tot, 5) if m.height else 0.0}
anyset = cat["retail"] | cat["marketplace"] | cat["offers"]
res["reviews_brand_match"] = {
    "distinct_review_brands": int(bc.height),
    "catalogue_brand_set_sizes": {k: len(v) for k, v in cat.items()},
    "in_retail_items_brands": share(cat["retail"]), "in_marketplace_items_brands": share(cat["marketplace"]), "in_offers_items_brands": share(cat["offers"]),
    "in_any_of_three": share(anyset),
    "in_small_brands_pq": share(small_brands), "in_small_brands_pq_with_embedding": share(small_emb),
    "in_full_brands_pq": share(full_set) if full_set else None, "in_full_brands_pq_with_embedding": share(full_emb) if full_emb else None,
    "top_brand_row_share": {str(k): round(int(bc["n"].head(k).sum()) / tot, 5) for k in (1, 10, 100, 1000)},
    "brands_with_>=100_rows": int(bc.filter(pl.col("n") >= 100).height),
}

# ---------------------------------------------------------------- 4. coverage of the reviews windows at the two train origins 1150 and 1220 (no label)
cov = {}
for o in (1150, 1220):
    c = o * DAY_US - DAY_US // 2
    for name, (a, b) in {"W_0_60": (0, 60), "L_60_180": (60, 180), "L_180_365": (180, 365), "any_0_365": (0, 365)}.items():
        w = rv.filter((pl.col("ts") >= c - b * DAY_US) & (pl.col("ts") < c - a * DAY_US))
        cov[f"origin_{o}_{name}"] = {"rows": w.height, "users": int(w["user_id"].n_unique()), "share_of_small_users": round(w["user_id"].n_unique() / n_users_small, 5)}
res["reviews_window_coverage_train_origins"] = cov

# ---------------------------------------------------------------- 5. other domains: schema of history vs Small daily files, vocabulary cells, ts-in-own-day
dom = {}
for d in ("retail", "marketplace", "offers"):
    hf = sorted(HIST.joinpath(d).glob("*.parquet"))
    sf = sorted(RAW.joinpath(d, "events").glob("*.pq"))
    inv_h, inv_s = inventory(hf), inventory(sf)
    cells: Counter = Counter()
    bad_day = 0
    per_day = {}
    for f in hf:
        lf = pl.scan_parquet(f)
        names = lf.collect_schema().names()
        sub = pl.col("subdomain") if "subdomain" in names else pl.lit("-")
        g = lf.group_by(sub.alias("sub"), "action_type").agg(pl.len().alias("n"), (pl.col("timestamp").dt.total_microseconds() // DAY_US).min().alias("lo"),
                                                              (pl.col("timestamp").dt.total_microseconds() // DAY_US).max().alias("hi")).collect()
        for r in g.iter_rows(named=True):
            cells[(r["sub"], r["action_type"])] += r["n"]
        if g.height and (int(g["lo"].min()) != day_of(f) or int(g["hi"].max()) != day_of(f)):
            bad_day += 1
        per_day[day_of(f)] = int(g["n"].sum()) if g.height else 0
    pdv = pl.Series(list(per_day.values()))
    dom[d] = {"history": inv_h, "small_daily_schema": inv_s["schema"], "small_n_schemas": inv_s["n_distinct_schemas"],
              "schema_equal_history_vs_small": inv_h["schema"] == inv_s["schema"] and inv_h["n_distinct_schemas"] == 1 and inv_s["n_distinct_schemas"] == 1,
              "history_manifest": manifest(HIST / d),
              "history_files_with_ts_outside_own_day": bad_day,
              "history_cells(subdomain,action_type)": {f"{k[0]}|{k[1]}": v for k, v in sorted(cells.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1])))},
              "history_rows_per_day": {"min": int(pdv.min()), "median": float(pdv.median()), "max": int(pdv.max())},
              "history_rows_first_days": {k: per_day[k] for k in sorted(per_day)[:3]},
              "history_rows_last_days": {k: per_day[k] for k in sorted(per_day)[-3:]}}
res["domains_history_vs_small"] = dom

# ---------------------------------------------------------------- 6. receipts_small
rf = sorted(RCPT.glob("*.parquet"))
inv_r = inventory(rf)
man_r = manifest(RCPT)
rows_day = {day_of(f): pq.ParquetFile(f).metadata.num_rows for f in rf}
med = float(pl.Series(list(rows_day.values())).median())
cover = {d: rows_day.get(d) for d in range(1089, 1292)}
thin = sorted(d for d, n in cover.items() if n is None or n < 0.25 * med)
f1150 = RCPT / "01150.parquet"
r1 = pl.read_parquet(f1150, columns=["transaction_hash", "approximate_item_id", "user_id"])
res["receipts_small"] = {
    "inventory": inv_r, "manifest": man_r, "median_rows_per_day_all": med,
    "days_1089_1291_present": sum(1 for d in range(1089, 1292) if d in rows_day), "days_1089_1291_expected": 203,
    "days_below_25pct_of_median_in_1089_1291": thin, "n_thin_days": len(thin),
    "rows_per_day_1089_1291": qs(pl.Series([n for n in cover.values() if n is not None])),
    "day_1150": {"rows": r1.height, "users": int(r1["user_id"].n_unique()),
                 "sentinel_55cc577396e77d0e_share": float((r1["transaction_hash"] == "55cc577396e77d0e").mean()),
                 "item_prefix_counts": {k: int(v) for k, v in r1["approximate_item_id"].str.extract(r"^([a-z]+)_").value_counts().iter_rows()}},
}

# ---------------------------------------------------------------- 7. supplement: embedding null rows, per-bucket volume ramp, window coverage of block L at the train origins 1150 and 1220
hm = {}
for ln in (HIST / "reviews" / "manifest.jsonl").read_text().splitlines():
    if ln.strip():
        e = json.loads(ln); hm[e["day"]] = e
res["reviews_embedding_text_nulls"] = {
    "history_rows": sum(e["rows"] for e in hm.values()), "history_text_null": sum(e["nulls"]["text"] for e in hm.values()),
    "history_embedding_null_rows": sum(e["nulls"]["embedding"] for e in hm.values()),
    "small_rows": sum(pq.ParquetFile(f).metadata.num_rows for f in rev_small),
    "small_text_null": sum(pl.read_parquet(f, columns=["text"])["text"].null_count() for f in rev_small),
    "small_embedding_null_rows": sum(pl.read_parquet(f, columns=["embedding"])["embedding"].null_count() for f in rev_small),
}
ramp = {}
for d in ("retail", "marketplace", "offers", "reviews"):
    m = {}
    for ln in (HIST / d / "manifest.jsonl").read_text().splitlines():
        if ln.strip():
            e = json.loads(ln); m[e["day"]] = e["rows"]
    lo = min(m)
    ramp[d] = {f"{b}-{b + 59}": round(sum(v for k, v in m.items() if b <= k < b + 60) / max(1, sum(1 for k in m if b <= k < b + 60)), 1) for b in range(lo - lo % 60, 1082, 60)}
res["history_mean_rows_per_day_per_60d_bucket"] = ramp

def window_cov(d: str, o: int, a: int, b: int) -> dict:
    c = o * DAY_US - DAY_US // 2
    lo, hi = c - b * DAY_US, c - a * DAY_US
    d_lo, d_hi = int(lo // DAY_US), int((hi - 1) // DAY_US)
    first = {"retail": 730, "marketplace": 516, "offers": 1022, "reviews": 0}[d]
    fs = [HIST / d / f"{x:05d}.parquet" for x in range(max(d_lo, first), min(d_hi, 1081) + 1)]
    fs += [(RAW / d / f"{x:05d}.pq") if d == "reviews" else (RAW / d / "events" / f"{x:05d}.pq") for x in range(max(d_lo, 1082), d_hi + 1)]
    lf = pl.scan_parquet(fs, schema=None).select("user_id", (pl.col("timestamp").dt.total_microseconds()).alias("ts")).filter((pl.col("ts") >= lo) & (pl.col("ts") < hi))
    g = lf.select(pl.len().alias("rows"), pl.col("user_id").n_unique().alias("users")).collect(engine="streaming")
    return {"window_days_from": a, "to": b, "first_day_of_history": first, "window_first_day": d_lo, "fully_covered": d_lo >= first, "rows": int(g["rows"][0]), "users": int(g["users"][0]),
            "share_of_small_users": round(int(g["users"][0]) / n_users_small, 5)}

wc = {}
for o in (1150, 1220):
    for d in ("retail", "marketplace", "reviews"):
        wc[f"origin_{o}_{d}_L_60_180"] = window_cov(d, o, 60, 180)
        wc[f"origin_{o}_{d}_L_180_365"] = window_cov(d, o, 180, 365)
    wc[f"origin_{o}_offers_L_60_120"] = window_cov("offers", o, 60, 120)
res["history_window_coverage_train_origins"] = wc
res["history_window_coverage_origin_1150_first_day_needed"] = {"c_minus_365": 1149.5 - 365, "c_minus_180": 1149.5 - 180, "c_minus_120": 1149.5 - 120}

OUT.write_text(json.dumps(res, indent=1, default=str))
print("wrote", OUT, "rows reviews", rv.height)
