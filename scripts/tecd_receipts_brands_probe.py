#!/usr/bin/env python3
"""Read-only probe of T-ECD Full brands.pq, payments receipts (3 days) and pre-1082 history sizes.

Facts only, no labels/outcomes/models. Subcommands: list, download, analyze.
Run (capped):
  POLARS_MAX_THREADS=6 OMP_NUM_THREADS=6 nice -n 19 .venv/bin/python scripts/run_guarded.py --limit-gb 8 -- \
      .venv/bin/python scripts/tecd_receipts_brands_probe.py <cmd>
Anonymous Hugging Face access only (no token), pinned revision.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO, REV = "t-tech/T-ECD", "79bcf78cd4699267f561ad3fd51fe7b52af53083"
ROOT = Path("data/raw/tecd_full")
FULL = ROOT / "dataset/full"
SMALL = Path("data/raw/tecd/dataset/small")
PAY = Path("data/interim/payments_small")
OUT = Path("docs/dataset_cards/tecd_receipts_brands_probe.json")
LISTING = Path(os.environ.get("PROBE_LISTING", "/tmp/tecd_listing.json"))
DAYS = (1150, 1185, 1220)


def cmd_list() -> None:
    from huggingface_hub import HfApi
    out = [(e.path, e.size) for e in HfApi().list_repo_tree(REPO, path_in_repo="dataset/full", recursive=True, revision=REV, repo_type="dataset", token=False) if hasattr(e, "size")]
    LISTING.write_text(json.dumps(out))
    print(len(out), "files ->", LISTING)


def cmd_download() -> None:
    from huggingface_hub import hf_hub_download
    res = {}
    for rel in ["dataset/full/brands.pq"] + [f"dataset/full/payments/receipts/{d:05d}.pq" for d in DAYS]:
        t = time.time()
        p = hf_hub_download(REPO, rel, repo_type="dataset", revision=REV, local_dir=str(ROOT), token=False)
        dt = time.time() - t
        sz = Path(p).stat().st_size
        res[rel] = {"bytes": sz, "seconds": round(dt, 1), "MB_per_s": round(sz / dt / 1e6, 1)}
        print(rel, res[rel], flush=True)
    Path(os.environ.get("PROBE_DL", "/tmp/tecd_dl.json")).write_text(json.dumps(res))


def history_sizes() -> dict:
    lst = json.loads(LISTING.read_text())
    GB = 1e9
    agg = defaultdict(lambda: defaultdict(float))
    for p, s in lst:
        m = re.match(r"dataset/full/(\w+)(?:/(events|receipts))?/(\d{5})\.pq$", p)
        if not m:
            continue
        dom = m.group(1) + (f"/{m.group(2)}" if m.group(2) else "")
        d = int(m.group(3))
        a = agg[dom]
        a["files_total"] += 1
        a["gb_total"] += s / GB
        if d < 1082:
            a["gb_lt1082"] += s / GB
            a["files_lt1082"] += 1
        if 1022 <= d <= 1081:
            a["gb_1022_1081"] += s / GB
            a["files_1022_1081"] += 1
        if d >= 1082:
            a["gb_ge1082"] += s / GB
            a["files_ge1082"] += 1
    share = 3_500_000 / 43_997_878
    out = {}
    for dom, a in sorted(agg.items()):
        out[dom] = {k: round(v, 3) if "gb" in k else int(v) for k, v in a.items()}
        out[dom]["est_filtered_gb_lt1082"] = round(a["gb_lt1082"] * share, 3)
        out[dom]["est_filtered_gb_1022_1081"] = round(a["gb_1022_1081"] * share, 3)
        out[dom]["est_filtered_gb_ge1082"] = round(a["gb_ge1082"] * share, 3)
    out["_small_user_share"] = round(share, 5)
    return out


def brands_facts() -> dict:
    import polars as pl
    b = pl.read_parquet(FULL / "brands.pq")
    sm = pl.read_parquet(SMALL / "brands.pq")
    nn_ids = b.filter(pl.col("embedding").is_not_null())["brand_id"]
    dup = b.group_by("brand_id").len().filter(pl.col("len") > 1)
    emb = b.filter(pl.col("embedding").is_not_null())["embedding"].head(20000).to_numpy()
    norms = (emb ** 2).sum(1) ** 0.5
    out = {"rows": b.height, "schema": {k: str(v) for k, v in b.schema.items()}, "distinct_brand_id": b["brand_id"].n_unique(),
           "brand_id_min_max": [int(b["brand_id"].min()), int(b["brand_id"].max())], "duplicate_brand_ids": dup.height,
           "null_share": {"brand_id": 0.0, "embedding": round(b["embedding"].null_count() / b.height, 4)},
           "embedding_dim": 300, "rows_with_embedding": nn_ids.len(), "embedding_norm_first20000_quantiles": [round(float(x), 3) for x in __import__("numpy").quantile(norms, [0, .25, .5, .75, 1])],
           "small_brands_rows": sm.height, "small_brands_with_embedding": sm.height - sm["embedding"].null_count(),
           "small_brand_ids_subset_of_full": bool(sm["brand_id"].is_in(b["brand_id"].implode()).all()),
           "categorical_columns": [], "category_like_field": False}
    # payments_small spending vs brand embedding coverage on local days
    pay = {}
    for d in DAYS:
        p = pl.read_parquet(PAY / f"{d:05d}.parquet", columns=["user_id", "brand_id", "price"])
        has = p["brand_id"].is_in(nn_ids.implode())
        inb = p["brand_id"].is_in(b["brand_id"].implode())
        pay[d] = {"rows": p.height, "users": p["user_id"].n_unique(), "distinct_brands": p["brand_id"].n_unique(),
                  "rows_brand_in_full_brands": round(float(inb.mean()), 4), "rows_brand_with_embedding": round(float(has.mean()), 4),
                  "users_with_>=1_embedded_brand_row": round(p.filter(has)["user_id"].n_unique() / p["user_id"].n_unique(), 4),
                  "abs_price_share_embedded": round(float(p.filter(has)["price"].abs().sum() / p["price"].abs().sum()), 4)}
    out["payments_small_by_day"] = pay
    return out


def receipts_facts() -> dict:
    import polars as pl
    import pyarrow.parquet as pq
    su = pl.read_parquet(SMALL / "users.pq", columns=["user_id"]).with_columns(pl.col("user_id").cast(pl.UInt64)).lazy()
    cats = {}
    for dom in ("retail", "marketplace"):
        c = pl.read_parquet(SMALL / dom / "items.pq", columns=["item_id", "brand_id", "category", "subcategory"])
        cats[dom] = c
    cat_info = {dom: {"items": c.height, "distinct_item_id": c["item_id"].n_unique(), "category_null_share": round(c["category"].null_count() / c.height, 4),
                      "category_levels": c["category"].n_unique() - int(c["category"].null_count() > 0),
                      "subcategory_levels": c["subcategory"].n_unique() - int(c["subcategory"].null_count() > 0)} for dom, c in cats.items()}
    allc = pl.concat([c.with_columns(pl.lit(d).alias("cat_domain")) for d, c in cats.items()])
    out = {"catalogues": cat_info, "days": {}}
    for d in DAYS:
        f = FULL / "payments/receipts" / f"{d:05d}.pq"
        meta = pq.ParquetFile(f)
        full_rows = meta.metadata.num_rows
        sch = {x.name: str(x.type) for x in meta.schema_arrow}
        lf = pl.scan_parquet(f).with_columns(pl.col("timestamp").dt.total_microseconds().alias("ts"))
        fp = lf.select(pl.col("approximate_item_id").str.extract(r"^(.*?)_\d+$").alias("prefix")).group_by("prefix").len().collect(engine="streaming")
        full_users = lf.select(pl.col("user_id").n_unique()).collect(engine="streaming").item()
        r = lf.join(su, on="user_id", how="semi").drop("timestamp").collect(engine="streaming")
        n = r.height
        pay = pl.read_parquet(PAY / f"{d:05d}.parquet").with_columns(pl.col("user_id").cast(pl.UInt64))
        pay_users = set(pay["user_id"].unique().to_list())
        rec_users = r["user_id"].unique()
        # row-level join keys
        m_ts = pay.join(r.select("user_id", "ts").unique(), on=["user_id", "ts"], how="semi").height
        rh = r.select("user_id", "ts", "transaction_hash")
        per_hash = r.group_by("transaction_hash").agg(pl.len().alias("n"), pl.col("user_id").n_unique().alias("u"))
        top_h = per_hash.sort("n", descending=True).row(0, named=True)
        sent = r.filter(pl.col("transaction_hash") == top_h["transaction_hash"])
        ns = r.filter(pl.col("transaction_hash") != top_h["transaction_hash"])
        ns_users = ns["user_id"].unique()
        sentinel = {"hash": top_h["transaction_hash"], "rows": sent.height, "row_share": round(sent.height / n, 4), "users": sent["user_id"].n_unique(),
                    "second_largest_hash_rows": int(per_hash.sort("n", descending=True)["n"][1]),
                    "non_sentinel_rows": ns.height, "non_sentinel_hashes": ns["transaction_hash"].n_unique(), "non_sentinel_users": ns_users.len(),
                    "share_pay_users_with_non_sentinel_receipt": round(ns_users.is_in(pl.Series(list(pay_users), dtype=pl.UInt64).implode()).sum() / len(pay_users), 4),
                    "non_sentinel_rows_per_hash_mean": round(ns.height / ns["transaction_hash"].n_unique(), 3),
                    "non_sentinel_hashes_per_pay_row_upper_bound": round(ns["transaction_hash"].n_unique() / pay.height, 4)}
        matched = r.join(allc.rename({"item_id": "approximate_item_id", "brand_id": "cat_brand_id"}), on="approximate_item_id", how="left")
        mi = matched.group_by("approximate_item_id").agg(pl.col("cat_domain").first(), pl.col("category").first(), pl.col("subcategory").first())
        pref = r.select(pl.col("approximate_item_id").str.extract(r"^(.*?)_\d+$").alias("prefix"))["prefix"].value_counts().sort("count", descending=True)
        # match by prefix
        mm = matched.with_columns(pl.col("approximate_item_id").str.extract(r"^(.*?)_\d+$").alias("prefix")).group_by("prefix").agg(
            pl.len().alias("rows"), pl.col("cat_domain").is_not_null().sum().alias("rows_matched"),
            pl.col("category").is_not_null().sum().alias("rows_with_category"))
        mdom = matched.group_by("cat_domain").agg(pl.len().alias("rows"), pl.col("category").is_not_null().sum().alias("rows_with_category"))
        top = matched.filter(pl.col("category").is_not_null()).group_by("category").agg(pl.len().alias("rows"), pl.col("approximate_item_id").n_unique().alias("items")).sort("rows", descending=True)
        topdom = matched.filter(pl.col("category").is_not_null()).group_by("cat_domain", "category").len().sort("len", descending=True)
        rb = r["brand_id"]
        brands = pl.read_parquet(FULL / "brands.pq", columns=["brand_id"])
        qs = [0.01, 0.25, 0.5, 0.75, 0.99]
        out["days"][d] = {
            "schema": sch, "full_rows": full_rows, "full_users": full_users, "small_rows": n, "small_users": rec_users.len(),
            "small_row_share_of_full": round(n / full_rows, 4),
            "payments_small_rows": pay.height, "payments_small_users": len(pay_users),
            "share_pay_users_with_receipt": round(rec_users.is_in(pl.Series(list(pay_users), dtype=pl.UInt64).implode()).sum() / len(pay_users), 4),
            "share_receipt_users_with_payment": round(rec_users.is_in(pl.Series(list(pay_users), dtype=pl.UInt64).implode()).sum() / rec_users.len(), 4),
            "share_pay_rows_with_receipt_same_user_ts": round(m_ts / pay.height, 4),
            "receipt_rows_per_transaction_hash": {"hashes": per_hash.height, "mean": round(n / per_hash.height, 3), "max": int(per_hash["n"].max()), "hashes_multi_user": int((per_hash["u"] > 1).sum())},
            "sentinel_hash": sentinel,
            "receipt_rows_per_user_quantiles": {str(q): float(r.group_by("user_id").len()["len"].quantile(q)) for q in qs},
            "null_share_small": {c: round(r[c].null_count() / n, 4) for c in r.columns},
            "brand_id_non_null_in_brands_pq": round(float(rb.drop_nulls().is_in(brands["brand_id"].implode()).mean()), 4) if rb.drop_nulls().len() else None,
            "price": {"neg_share": round(float((r["price"] < 0).mean()), 4), "quantiles": {str(q): round(float(r["price"].quantile(q)), 4) for q in qs}},
            "count": {"quantiles": {str(q): round(float(r["count"].quantile(q)), 4) for q in qs}, "non_integer_share": round(float((r["count"] % 1 != 0).mean()), 4)},
            "full_item_prefix_rows": {str(k): int(v) for k, v in fp.iter_rows()},
            "small_item_prefix_rows": {str(k): int(v) for k, v in pref.iter_rows()},
            "item_match_by_prefix": mm.to_dicts(),
            "item_match_by_catalogue": mdom.to_dicts(),
            "distinct_items": r["approximate_item_id"].n_unique(), "distinct_items_matched": int(mi.filter(pl.col("cat_domain").is_not_null()).height),
            "row_match_rate_any_catalogue": round(float(matched["cat_domain"].is_not_null().mean()), 4),
            "row_with_category_rate": round(float(matched["category"].is_not_null().mean()), 4),
            "categories_in_receipts": top.height, "category_distribution": top.head(40).to_dicts(),
            "category_by_catalogue_top": topdom.head(15).to_dicts(),
        }
        print("day", d, "done", flush=True)
    return out


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "list":
        cmd_list()
    elif cmd == "download":
        cmd_download()
    elif cmd == "analyze":
        res = {"revision": REV, "history_sizes_gb": history_sizes(), "brands": brands_facts(), "receipts": receipts_facts()}
        dl = Path(os.environ.get("PROBE_DL", "/tmp/tecd_dl.json"))
        if dl.exists():
            res["download_throughput"] = json.loads(dl.read_text())
        OUT.write_text(json.dumps(res, indent=1, default=str))
        print("written", OUT)


if __name__ == "__main__":
    main()
