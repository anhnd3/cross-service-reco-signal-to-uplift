"""X5 (docs/prereg/a1_x5_payments.md): payments of T-ECD Full as a source domain for Small users.

Two parts, both outside the registry of the core (the storage hash of the core features is unchanged, a test asserts it):

* **Ingestion** (``ingest_day``): one day file of ``payments/events`` is fetched from Hugging Face, filtered to the Small user ids, reduced to the needed columns,
  written to ``data/interim/payments_small/<day>.parquet`` and the raw file is deleted. Resumable and idempotent; a manifest line per day (row counts, sha256).
* **Feature block P** (``pay_block`` / ``run_pay_features``): per origin and user, strictly from payments with ``ts`` in ``[c - W, c)``, ``c = origin - g``
  (the same guard as every other block: ``csr.core.features.base.window_events``).

Raw schema (docs/dataset_cards/tecd_payments_schema.md): ``timestamp`` Duration[us], ``user_id`` u64, ``brand_id`` u64 nullable (48% null), ``price`` f64
(anonymised, clipped to [-10, 10], 85% negative), ``transaction_hash`` str (dropped: 0.986 rows per hash, no information beyond the row).
"""
from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path

import polars as pl

from csr.core.features.base import Ctx, window_events
from csr.core.hashing import uhash_v1
from csr.core.runs import file_sha256
from csr.core.time.windows import DAY_US, HOUR_US

REPO = "t-tech/T-ECD"
REVISION = "79bcf78cd4699267f561ad3fd51fe7b52af53083"  # configs/datasets/manifests/tecd_downloader.json
RAW_NAME = "dataset/full/payments/events/{day:05d}.pq"
PAY_DAY_LO, PAY_DAY_HI = 1089, 1291  # first day of the window of origin 1150 (c - W = 1089.5) .. last day of the window of origin 1292 (c = 1291.5)
PAY_WINDOWS = (7, 30, 60)
TOPK = 20
TOPK_BEFORE_DAY = 1150  # the top brands are counted on payments with ts < c of the first train origin (1150 - 12 h)
VERSION = "pay_v1"
VARIANT_VERSION = {"P": VERSION, "P_noretail": "pay_v1_noretail"}  # amendment 1: P_noretail = block P on the payments without retail-catalogue brands
MIN_FREE_GB = 100.0


# ------------------------------------------------------------------------------------------------ ingestion
def days(lo: int = PAY_DAY_LO, hi: int = PAY_DAY_HI) -> range:
    return range(lo, hi + 1)


def small_user_ids(users_pq: Path) -> pl.DataFrame:
    return pl.read_parquet(users_pq, columns=["user_id"]).with_columns(pl.col("user_id").cast(pl.UInt64)).unique()


def filter_day(raw: Path, users: pl.DataFrame, day: int) -> pl.DataFrame:
    """Small users' payment rows of one day: user_id i64, ts i64 (us), brand_id u32 (null kept), price f32, uhash u8; sorted by a total order."""
    df = (
        pl.scan_parquet(raw)
        .join(users.lazy(), on="user_id", how="semi")
        .select(
            pl.col("user_id").cast(pl.Int64),
            pl.col("timestamp").dt.total_microseconds().alias("ts"),
            pl.col("brand_id").cast(pl.UInt32),
            pl.col("price").cast(pl.Float32),
        )
        .with_columns(uhash_v1(pl.col("user_id")).alias("uhash"))
        .sort(["uhash", "user_id", "ts", "brand_id", "price"])
        .collect(engine="streaming")
    )
    if df["user_id"].null_count() or df["ts"].null_count():
        raise ValueError(f"payments day {day}: null user_id or ts")
    if df.height and (int((df["ts"] // DAY_US).min()) != day or int((df["ts"] // DAY_US).max()) != day):
        raise ValueError(f"payments day {day}: timestamps outside their own day")
    return df


def manifest_path(out_dir: Path) -> Path:
    return out_dir / "manifest.jsonl"


def load_manifest(out_dir: Path) -> dict[int, dict]:
    p = manifest_path(out_dir)
    if not p.exists():
        return {}
    return {int(e["day"]): e for e in (json.loads(ln) for ln in p.read_text().splitlines() if ln.strip())}


def day_file(out_dir: Path, day: int) -> Path:
    return out_dir / f"{day:05d}.parquet"


def day_done(out_dir: Path, day: int, man: dict[int, dict], verify: bool = False) -> bool:
    f, e = day_file(out_dir, day), man.get(day)
    if e is None or not f.exists() or f.stat().st_size != e["bytes"]:
        return False
    return (file_sha256(f) == e["sha256"]) if verify else True


def ingest_day(day: int, users: pl.DataFrame, out_dir: Path, fetch: Callable[[int], Path], keep_raw: bool = False, verify: bool = False) -> dict:
    """Idempotent: a day with a manifest entry and an intact output file is skipped. ``fetch(day)`` returns the local path of the raw day file."""
    out_dir.mkdir(parents=True, exist_ok=True)
    man = load_manifest(out_dir)
    if day_done(out_dir, day, man, verify):
        return {**man[day], "skipped": True}
    dst = day_file(out_dir, day)
    dst.unlink(missing_ok=True)  # an output without a manifest line is a crash between rename and append: redo the day
    t0 = time.perf_counter()
    raw = fetch(day)
    raw_bytes = raw.stat().st_size
    import pyarrow.parquet as pq

    raw_rows = pq.ParquetFile(raw).metadata.num_rows
    raw_sha = file_sha256(raw)
    df = filter_day(raw, users, day)
    tmp = dst.with_suffix(".tmp")
    df.write_parquet(tmp, compression="zstd", row_group_size=100_000)
    tmp.rename(dst)
    e = {"day": day, "raw_bytes": raw_bytes, "raw_sha256": raw_sha, "raw_rows": raw_rows, "rows": df.height, "users": int(df["user_id"].n_unique()), "null_price": int(df["price"].null_count()),
         "null_brand": int(df["brand_id"].null_count()), "bytes": dst.stat().st_size, "sha256": file_sha256(dst), "hf_revision": REVISION, "wall_s": round(time.perf_counter() - t0, 1),
         "time": time.strftime("%F %T")}
    with manifest_path(out_dir).open("a") as f:
        f.write(json.dumps(e) + "\n")
    if not keep_raw:
        raw.unlink(missing_ok=True)
    return e


def hf_fetch(tmp_root: Path, retries: int = 8) -> Callable[[int], Path]:
    """Download of one day file with ``huggingface_hub`` (anonymous unless HF_TOKEN is set in the environment), exponential back-off, ``Retry-After`` honoured on 429."""

    def fetch(day: int) -> Path:
        from huggingface_hub import hf_hub_download

        last: Exception | None = None
        for a in range(retries):
            try:
                return Path(hf_hub_download(REPO, RAW_NAME.format(day=day), repo_type="dataset", revision=REVISION, local_dir=tmp_root))
            except Exception as ex:  # network errors, 429, 5xx
                last = ex
                wait = 30 * 2**a
                try:
                    wait = max(wait, int(getattr(getattr(ex, "response", None), "headers", {}).get("Retry-After", 0)))
                except Exception:
                    pass
                time.sleep(min(wait, 900))
        raise RuntimeError(f"payments day {day}: download failed after {retries} attempts: {last}")

    return fetch


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


def ingest_range(users_pq: Path, out_dir: Path, tmp_root: Path, lo: int = PAY_DAY_LO, hi: int = PAY_DAY_HI, fetch: Callable[[int], Path] | None = None, min_free_gb: float = MIN_FREE_GB,
                 pause_s: float = 2.0, log: Callable[[str], None] = print) -> dict:
    """Day by day (serial). Before each download that is needed: free disk >= ``min_free_gb`` (otherwise stop with an error; a restart resumes)."""
    users = small_user_ids(users_pq)
    fetch = fetch or hf_fetch(tmp_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root.mkdir(parents=True, exist_ok=True)
    done = skipped = 0
    t0 = time.perf_counter()
    for d in days(lo, hi):
        if day_done(out_dir, d, load_manifest(out_dir)):
            skipped += 1
            continue
        fr = free_gb(out_dir)
        if fr < min_free_gb:
            raise RuntimeError(f"free disk {fr:.0f} GB < {min_free_gb:.0f} GB before day {d}: stopped (restart resumes)")
        e = ingest_day(d, users, out_dir, fetch)
        done += 1
        log(f"payments day {d}: raw {e['raw_bytes'] / 1e9:.2f} GB, {e['raw_rows']:,} rows -> {e['rows']:,} Small rows, {e['users']:,} users, {e['wall_s']} s ({done} done, {hi - d} days to go)")
        shutil.rmtree(tmp_root / ".cache", ignore_errors=True)
        time.sleep(pause_s)
    return {"done": done, "skipped": skipped, "wall_s": round(time.perf_counter() - t0, 1)}


def check_coverage(out_dir: Path, lo: int = PAY_DAY_LO, hi: int = PAY_DAY_HI) -> dict:
    """Every day of the range has an intact output file and a manifest line (cheap check: size, not sha)."""
    man = load_manifest(out_dir)
    missing = [d for d in days(lo, hi) if not day_done(out_dir, d, man)]
    if missing:
        raise FileNotFoundError(f"payments_small is incomplete: {len(missing)} days missing, first {missing[:5]}")
    return {"days": len(man), "rows": sum(e["rows"] for e in man.values()), "bytes": sum(e["bytes"] for e in man.values())}


# ------------------------------------------------------------------------------------------------ top brands (point in time)
def not_in(exclude) -> pl.Expr:
    """True for rows whose brand is NOT in ``exclude`` (a null brand is kept)."""
    return pl.lit(True) if not len(exclude) else ~pl.col("brand_id").is_in(list(exclude)).fill_null(False)


def select_topk(out_dir: Path, win, k: int = TOPK, before_day: int = TOPK_BEFORE_DAY, lo: int = PAY_DAY_LO, exclude=()) -> list[int]:
    """The ``k`` most frequent non-null ``brand_id`` among Small-user payments with ts < c of the first train origin (``before_day`` - g); ties by the smaller id.
    ``exclude``: brands removed first (P_noretail: the retail-catalogue brands)."""
    c = win.cutoff_us(before_day)
    files = [str(day_file(out_dir, d)) for d in range(lo, before_day)]
    top = (pl.scan_parquet(files).filter((pl.col("ts") < c) & pl.col("brand_id").is_not_null() & not_in(exclude)).group_by("brand_id").agg(pl.len().alias("n"))
           .sort(["n", "brand_id"], descending=[True, False]).head(k).collect(engine="streaming"))
    return [int(b) for b in top["brand_id"].to_list()]


# ------------------------------------------------------------------------------------------------ feature block P
def windows_for(ctx: Ctx) -> tuple[int, ...]:
    return tuple(k for k in PAY_WINDOWS if k <= ctx.win.W_days)


def columns(windows: tuple[int, ...], topk: list[int]) -> list[str]:
    cols = []
    for k in windows:
        cols += [f"pay__{n}_{k}d" for n in ("n", "n_neg", "n_pos", "sum_neg", "sum_pos", "net", "mean", "std", "neg_share", "active_days", "n_brands", "brand_share")]
    return cols + ["pay__recency_h", "pay__has_pay", "pay__top_share_30d"] + [f"pay__top{j:02d}_30d" for j in range(len(topk))]


ZERO_FILLED = ("n", "n_neg", "n_pos", "sum_neg", "sum_pos", "net", "active_days", "n_brands")  # true zeros when there is no payment; the other columns are NaN then


def pay_block(ev: pl.DataFrame, users: pl.DataFrame, ctx: Ctx, topk: list[int]) -> pl.DataFrame:
    """One row per user of ``users``. ``ev`` = payment rows with ts in [c - W, c) (the guard ``window_events``); a user without a row gets zeros for the count and sum columns
    and NaN for ratios, mean, std, recency and brand shares, and ``pay__has_pay`` = 0 (has_pay = at least one payment in the 60-day window)."""
    c, W = ctx.c, ctx.win.W_days
    ws = windows_for(ctx)
    price = pl.col("price").cast(pl.Float64)
    neg, pos = price < 0, price > 0
    ex: list[pl.Expr] = []
    for k in ws:
        w = pl.col("ts") >= c - k * DAY_US
        n = pl.col("ts").filter(w).len()
        n_neg, n_pos = price.filter(w & neg).len(), price.filter(w & pos).len()
        s_neg, s_pos = (-price).filter(w & neg).sum(), price.filter(w & pos).sum()
        tot, sq = price.filter(w).sum(), (price * price).filter(w).sum()
        n_brand_rows = pl.col("brand_id").filter(w & pl.col("brand_id").is_not_null()).len()
        mean = pl.when(n > 0).then(tot / n).otherwise(None)
        var = pl.when(n > 1).then(((sq / n) - (tot / n) ** 2).clip(lower_bound=0.0)).otherwise(None)
        ex += [n.alias(f"pay__n_{k}d"), n_neg.alias(f"pay__n_neg_{k}d"), n_pos.alias(f"pay__n_pos_{k}d"), s_neg.alias(f"pay__sum_neg_{k}d"), s_pos.alias(f"pay__sum_pos_{k}d"),
               (s_pos - s_neg).alias(f"pay__net_{k}d"), mean.alias(f"pay__mean_{k}d"), var.sqrt().alias(f"pay__std_{k}d"),
               pl.when(n > 0).then(n_neg / n).otherwise(None).alias(f"pay__neg_share_{k}d"), (pl.col("ts") // DAY_US).filter(w).n_unique().alias(f"pay__active_days_{k}d"),
               pl.col("brand_id").filter(w & pl.col("brand_id").is_not_null()).n_unique().alias(f"pay__n_brands_{k}d"),
               pl.when(n > 0).then(n_brand_rows / n).otherwise(None).alias(f"pay__brand_share_{k}d")]
    ex.append(((c - pl.col("ts").max()) / HOUR_US).cast(pl.Float64).alias("pay__recency_h"))
    ex.append((pl.col("ts").len() > 0).cast(pl.Float64).alias("pay__has_pay"))
    w30 = pl.col("ts") >= c - 30 * DAY_US
    ex.append(pl.when(pl.col("ts").filter(w30).len() > 0).then(pl.col("brand_id").filter(w30 & pl.col("brand_id").is_in(topk)).len() / pl.col("ts").filter(w30).len()).otherwise(None).alias("pay__top_share_30d"))
    ex += [pl.col("brand_id").filter(w30 & (pl.col("brand_id") == b)).len().alias(f"pay__top{j:02d}_30d") for j, b in enumerate(topk)]
    agg = ev.lazy().join(users.select("user_id").lazy(), on="user_id", how="semi").group_by("user_id").agg(ex).collect(engine="streaming")
    cols = columns(ws, topk)
    out = users.select("user_id").join(agg, on="user_id", how="left")
    zero = [f"pay__{n}_{k}d" for k in ws for n in ZERO_FILLED] + [f"pay__top{j:02d}_30d" for j in range(len(topk))] + ["pay__has_pay"]
    out = out.with_columns(pl.col(zero).fill_null(0))
    return out.select("user_id", *[pl.col(x).cast(pl.Float32) for x in cols])


def spec(win, topk: list[int], variant: str = "P", exclude_sha: str | None = None) -> dict:
    extra = {} if variant == "P" else {"variant": variant, "exclude_brands": "retail", "exclude_sha256": exclude_sha}
    return {**extra, "version": VARIANT_VERSION[variant], "windows": [k for k in PAY_WINDOWS if k <= win.W_days], "W": win.W_days, "g_hours": win.embargo_hours, "topk": topk, "columns": columns(tuple(k for k in PAY_WINDOWS if k <= win.W_days), topk),
            "zero_filled": list(ZERO_FILLED)}


def pay_dir(store, tier: str, reg: str, variant: str = "P") -> Path:
    return store.tier_dir(tier) / "features" / reg / "shared" / VARIANT_VERSION[variant]


def pay_feature_path(store, tier: str, reg: str, day: int, variant: str = "P") -> Path:
    return pay_dir(store, tier, reg, variant) / f"origin={day}"


def read_window_rows(pay_root: Path, ctx: Ctx, lo_b: int, hi_b: int, exclude=()) -> pl.DataFrame:
    """Payment rows of the users with uhash in [lo_b, hi_b) and ts in [c - W, c), without the rows whose brand is in ``exclude``. Missing day files are a hard error."""
    lo, hi = ctx.bounds()
    d_lo, d_hi = lo // DAY_US, (hi - 1) // DAY_US
    files = [day_file(pay_root, d) for d in range(d_lo, d_hi + 1)]
    miss = [f.name for f in files if not f.exists()]
    if miss:
        raise FileNotFoundError(f"origin {ctx.day}: payment day files missing: {miss[:3]}")
    lf = pl.scan_parquet([str(f) for f in files]).filter((pl.col("uhash") >= lo_b) & (pl.col("uhash") < hi_b))
    ev = window_events(lf, ctx).filter(not_in(exclude))
    return ev.collect(engine="streaming")


def run_pay_features(store, cfg, tier: str, origins: list[int], pay_root: Path, topk: list[int], chunk: int = 5, log: Callable[[str], None] = lambda s: None, variant: str = "P",
                     exclude=(), exclude_sha: str | None = None) -> list[dict]:
    """Per origin and slice of ``chunk`` uhash buckets (as ``pipeline.run_features``): block P for the union of the users of the samples of all outcomes. Resumable per (origin, slice)."""
    from csr.modules.adoption.features import registry as R
    from csr.modules.adoption.pipeline import sample_path
    from csr.modules.adoption.store import TIERS

    reg = R.storage_hash(cfg.vocab, cfg.win)
    lt = TIERS[tier]
    assert (variant == "P") == (not len(exclude)), "P takes no excluded brands, P_noretail needs the retail list"
    sp = spec(cfg.win, topk, variant, exclude_sha)
    base = pay_dir(store, tier, reg, variant)
    base.mkdir(parents=True, exist_ok=True)
    meta = base / "spec.json"
    if meta.exists():
        assert json.loads(meta.read_text()) == sp, "the registered payments block differs from the one on disk"
    else:
        meta.write_text(json.dumps(sp, indent=1))
    stats = []
    for d in origins:
        ctx = Ctx(d, cfg.win)
        us = pl.concat([pl.read_parquet(sample_path(store, tier, cfg, oid, d), columns=["user_id"]) for oid in cfg.outcomes]).unique("user_id").with_columns(uhash_v1(pl.col("user_id")).alias("_h"))
        rows = 0
        for lo in range(0, lt, chunk):
            dst = pay_feature_path(store, tier, reg, d, variant) / f"part-{lo:03d}.pq"
            if dst.exists():
                continue
            hi = min(lo + chunk, lt)
            u = us.filter((pl.col("_h") >= lo) & (pl.col("_h") < hi)).select("user_id").sort("user_id")
            ev = read_window_rows(pay_root, ctx, lo, hi, exclude)
            df = pay_block(ev, u, ctx, topk)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".tmp")
            df.write_parquet(tmp, compression="zstd")
            tmp.rename(dst)
            rows += df.height
        stats.append({"origin": d, "tier": tier, "rows_written": rows})
        log(f"pay features {variant} {tier} origin {d}: {rows} rows written")
    return stats


def load_pay(store, cfg, tier: str, origins: list[int], variant: str = "P", columns: list[str] | None = None) -> pl.DataFrame:
    """Block P (or P_noretail) of the given origins: ``user_id``, ``origin`` and the P columns (``columns``: a subset, ``user_id`` included)."""
    from csr.modules.adoption.features import registry as R

    reg = R.storage_hash(cfg.vocab, cfg.win)
    parts = []
    for d in origins:
        p = pay_feature_path(store, tier, reg, d, variant)
        parts.append(pl.read_parquet(p / "*.pq", columns=columns).with_columns(pl.lit(d, dtype=pl.Int64).alias("origin")))
    return pl.concat(parts)
