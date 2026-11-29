"""T-ECD raw parquet -> canonical events (csr.core.schema).

Facts established by profiling P1 on the real files (docs/dataset_cards/tecd_profile.md):

* ``timestamp`` is ``Duration[us]`` since an undisclosed origin; its whole-day part equals the
  day number in the file name (``events/01082.pq`` -> 1082d ...). There is no wall-clock date, so
  we map it to ``EPOCH + duration`` (a fixed, arbitrary origin). Only relative time is meaningful.
  Resolution is microseconds, so a 12h embargo is representable (Q1).
* ``item_id`` is a prefixed string (``fmcg_292242``, ``nfmcg_14777696``, ``offer_83661``); the
  canonical Int64 id is the numeric suffix (unique inside a domain).
* events carry no ``brand_id``; it comes from ``<domain>/items.pq`` (retail, marketplace, offers).
* retail/marketplace events have ``subdomain``; offers has none; reviews has no ``action_type``.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import polars as pl

from csr.core.hashing import uhash_v1
from csr.core.schema import EVENT_SCHEMA

DOMAINS = ("marketplace", "retail", "offers")  # payments only exists in Full
TS_COL = "timestamp"
TS_UNIT = "us"
EPOCH = datetime(2000, 1, 1)  # arbitrary anchor for the anonymised Duration timestamps


def day_files(root: Path, domain: str, days: range | None = None) -> list[Path]:
    """Daily event files of a domain; reviews has no ``events/`` sub-folder."""
    ev_dir = root / domain if domain == "reviews" else root / domain / "events"
    if days is None:
        return sorted(ev_dir.glob("*.pq"))
    return [f for f in (ev_dir / f"{d:05d}.pq" for d in days) if f.exists()]


def scan_domain(
    root: Path, domain: str, days: range | None = None, with_brand: bool = False
) -> pl.LazyFrame:
    """Lazy scan of one domain mapped to the canonical schema.

    ``root`` is ``data/raw/tecd/dataset/small``. With ``with_brand`` the brand of each item is
    joined from ``<domain>/items.pq`` (only ``item_id`` and ``brand_id`` columns are read).
    """
    files = day_files(root, domain, days)
    if not files:
        raise FileNotFoundError(f"no event files for {domain} under {root}")
    lf = pl.scan_parquet([str(f) for f in files])
    names = lf.collect_schema().names()
    if with_brand and "item_id" in names:
        items = pl.scan_parquet(root / domain / "items.pq").select("item_id", "brand_id")
        lf = lf.join(items, on="item_id", how="left")
        names = lf.collect_schema().names()
    item = (
        pl.col("item_id").str.extract(r"(\d+)$").cast(pl.Int64)
        if "item_id" in names
        else pl.lit(None, dtype=pl.Int64)
    )
    brand = pl.col("brand_id") if "brand_id" in names else pl.lit(None, dtype=pl.Int64)
    action = pl.col("action_type") if "action_type" in names else pl.lit("review")
    return lf.select(
        pl.col("user_id").cast(EVENT_SCHEMA["user_id"]),
        (pl.lit(EPOCH) + pl.col(TS_COL)).dt.replace_time_zone("UTC").cast(EVENT_SCHEMA["ts"]).alias("ts"),
        pl.lit(domain).alias("domain"),
        action.cast(pl.Utf8).alias("action"),
        item.alias("item_id"),
        brand.cast(pl.Int64).alias("brand_id"),
        pl.lit(None, dtype=pl.Float32).alias("value"),
    )


def dev_subset(lf: pl.LazyFrame, keep_lt: int = 5) -> pl.LazyFrame:
    """Same users in every domain and stage: keep users whose ``uhash_v1`` bucket is < keep_lt."""
    return lf.filter(uhash_v1(pl.col("user_id")) < keep_lt)


# ---------------------------------------------------------------------------------------------
# Interim store (M1c): canonical events as Parquet, one file per (domain, day), all users.
# ---------------------------------------------------------------------------------------------
INTERIM_DOMAINS = ("retail", "marketplace", "offers")  # reviews are dropped from every block (M1b)
_DAY_US = 86_400_000_000
ROW_GROUP = 100_000  # small row groups so that `uhash < k` prunes by statistics


def _raw_event_file(root: Path, domain: str, day: int) -> Path:
    return root / domain / "events" / f"{day:05d}.pq"


def write_interim(root: Path, out: Path, vocab, days: range, domains=INTERIM_DOMAINS) -> list[dict]:
    """Raw daily file -> ``events/domain=<d>/day=<D>/part.pq`` (resumable; one day at a time).

    Columns: user_id i64, ts i64 (us since the undisclosed origin), action, subdomain ('-' if none),
    item_id i64 (numeric suffix, unique inside a domain), uhash u8. Sorted by
    ``(uhash, user_id, ts, action, subdomain, item_id)``: a total order, so rewrites are
    byte-identical. Hard failures: ts outside its own day, a (subdomain, action) cell outside the
    vocabulary, or null user/ts.
    """
    from csr.modules.adoption.store import part_path

    stats = []
    for dom in domains:
        known = {(s, a) for s, a in vocab.cells_of(dom)}
        for d in days:
            dst = part_path(out / "events", dom, d)
            if dst.exists():
                continue
            src = _raw_event_file(root, dom, d)
            lf = pl.scan_parquet(src)
            names = lf.collect_schema().names()
            sub = pl.col("subdomain").fill_null("-") if "subdomain" in names else pl.lit("-")
            df = (
                lf.select(
                    pl.col("user_id").cast(pl.Int64),
                    pl.col(TS_COL).dt.total_microseconds().alias("ts"),
                    pl.col("action_type").cast(pl.Utf8).alias("action"),
                    sub.cast(pl.Utf8).alias("subdomain"),
                    pl.col("item_id").str.extract(r"(\d+)$").cast(pl.Int64).alias("item_id"),
                )
                .with_columns(uhash_v1(pl.col("user_id")).alias("uhash"))
                .sort(["uhash", "user_id", "ts", "action", "subdomain", "item_id"])
                .collect(engine="streaming")
            )
            if df["user_id"].null_count() or df["ts"].null_count() or df["item_id"].null_count():
                raise ValueError(f"{dom} day {d}: null user_id, ts or item_id")
            if int((df["ts"] // _DAY_US).min()) != d or int((df["ts"] // _DAY_US).max()) != d:
                raise ValueError(f"{dom} day {d}: timestamps outside their own day")
            seen = {tuple(r) for r in df.select("subdomain", "action").unique().iter_rows()}
            if not seen <= known:
                raise ValueError(f"{dom} day {d}: cells outside the vocabulary: {sorted(seen - known)}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".tmp")
            df.write_parquet(tmp, compression="zstd", row_group_size=ROW_GROUP)
            tmp.rename(dst)
            stats.append({"domain": dom, "day": d, "rows": df.height, "users": df["user_id"].n_unique()})
    return stats


def write_catalog(root: Path, out: Path, events_dir: Path, unmatched_limit: float = 1e-3) -> dict:
    """``catalog/<domain>.pq``: item_id (numeric), brand_id, category, subcategory, price. No embeddings.

    Checks (all hard failures): numeric ``item_id`` unique inside a domain, joining events to the
    catalog never duplicates event rows, unmatched event-row share <= ``unmatched_limit``.
    """
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {}
    for dom in INTERIM_DOMAINS:
        path = root / dom / "items.pq"
        cols = pl.scan_parquet(path).collect_schema().names()
        keep = [c for c in ("brand_id", "category", "subcategory", "price") if c in cols]
        cat = (
            pl.scan_parquet(path)
            .select(pl.col("item_id").str.extract(r"(\d+)$").cast(pl.Int64).alias("item_id"),
                    pl.col("item_id").alias("item_id_raw"), *keep)
            .collect()
        )
        dup = cat.height - cat["item_id"].n_unique()
        ev = (
            pl.scan_parquet(str(events_dir / f"domain={dom}" / "day=*" / "part.pq"))
            .group_by("item_id").agg(pl.len().alias("rows")).collect(engine="streaming")
        )
        joined = ev.join(cat.select("item_id"), on="item_id", how="left", maintain_order="left")
        matched = ev.join(cat.select("item_id"), on="item_id", how="semi")
        unmatched_rows = int(ev["rows"].sum() - matched["rows"].sum())
        share = unmatched_rows / int(ev["rows"].sum())
        if dup or joined.height != ev.height:
            raise ValueError(f"{dom}: catalog item_id not unique ({dup} duplicates)")
        if share > unmatched_limit:
            raise ValueError(f"{dom}: unmatched event-row share {share:.2e} > {unmatched_limit:.0e}")
        cat.drop("item_id_raw").write_parquet(out / f"{dom}.pq", compression="zstd")
        report[dom] = {"items": cat.height, "duplicate_numeric_ids": dup, "event_items": ev.height,
                       "unmatched_rows": unmatched_rows, "unmatched_share": share,
                       **{f"null_{c}": int(cat[c].null_count()) for c in keep}}
    return report
