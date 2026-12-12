"""Download -> filter -> delete queue for two extra T-ECD Full sources, restricted to the 3.5 M T-ECD Small users.

Sources (pinned revision, anonymous access, nothing personal is sent):
* ``history``: pre-window days of retail/events (730..1081), marketplace/events (516..1081), reviews (0..1081), offers/events (1022..1081 only);
  output ``data/interim/history_small/<domain>/<day>.parquet`` with exactly the columns and dtypes of the Small daily files.
* ``receipts``: ``payments/receipts`` days 1082..1308; output ``data/interim/receipts_small/<day>.parquet``, all raw columns (``transaction_hash`` included) plus ``uhash`` (u8,
  uhash_v1 of user_id, the convention of payments_small).

One raw file on disk at a time: download (Range resume, stall abort after 60 s without bytes) -> size check against the hub listing -> filter -> write -> manifest line -> delete raw.
Idempotent: a day with an ``ok`` manifest line and an output file of the recorded size is skipped; the last manifest line of a day wins (a failed day is retried by the next run).
No labels, outcomes, cohorts or models. Run:  python -m csr.modules.adoption.tecd_extra run --source history|receipts  (see scripts/queue_tecd_extra.sh).
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import typer

from csr.core.hashing import uhash_v1
from csr.core.runs import file_sha256

REPO = "t-tech/T-ECD"
REVISION = "79bcf78cd4699267f561ad3fd51fe7b52af53083"
MIN_FREE_GB = 100.0
STALL_S = 60.0
ROOT = Path(__file__).resolve().parents[4]
USERS = ROOT / "data/raw/tecd/dataset/small/users.pq"
TMP = ROOT / "data/raw/tecd_extra_tmp"
REUSE_DIR = ROOT / "data/raw/tecd_full"  # raw files of the receipts probe (days 1150, 1185, 1220) are reused when their size matches the listing
STATE = Path.home() / ".cache/csr/tecd_extra"


@dataclass(frozen=True)
class Source:
    name: str
    remote: str  # directory below dataset/full/
    out: str  # directory below data/interim/
    lo: int
    hi: int
    uhash: bool = False


HISTORY = [
    Source("retail", "retail/events", "history_small/retail", 730, 1081),
    Source("marketplace", "marketplace/events", "history_small/marketplace", 516, 1081),
    Source("reviews", "reviews", "history_small/reviews", 0, 1081),
    Source("offers", "offers/events", "history_small/offers", 1022, 1081),
]
RECEIPTS = [Source("receipts", "payments/receipts", "receipts_small", 1082, 1308, uhash=True)]
SOURCES = {"history": HISTORY, "receipts": RECEIPTS}


class DiskLow(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ manifest / filter (pure, unit-tested)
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
    e, f = man.get(day), day_file(out_dir, day)
    if e is None or e.get("status") != "ok" or not f.exists() or f.stat().st_size != e["bytes"]:
        return False
    return (file_sha256(f) == e["sha256"]) if verify else True


def append_manifest(out_dir: Path, e: dict) -> None:
    with manifest_path(out_dir).open("a") as f:
        f.write(json.dumps(e) + "\n")


def small_user_ids(users_pq: Path) -> pl.DataFrame:
    return pl.read_parquet(users_pq, columns=["user_id"]).with_columns(pl.col("user_id").cast(pl.UInt64)).unique()


def filter_raw(raw: Path, users: pl.DataFrame, add_uhash: bool) -> pl.DataFrame:
    """Rows of Small users, columns and dtypes of the raw file unchanged (order kept); ``uhash`` u8 appended for receipts."""
    lf = pl.scan_parquet(raw).join(users.lazy(), on="user_id", how="semi")
    if add_uhash:
        lf = lf.with_columns(uhash_v1(pl.col("user_id")).alias("uhash"))
    return lf.collect(engine="streaming")


def process_file(raw: Path, dst: Path, users: pl.DataFrame, day: int, add_uhash: bool, meta: dict) -> dict:
    """Filter one raw file, write ``dst`` atomically, return the manifest entry (the caller appends it, then deletes the raw file)."""
    import pyarrow.parquet as pq

    t0 = time.perf_counter()
    raw_rows = pq.ParquetFile(raw).metadata.num_rows
    raw_sha = file_sha256(raw)
    df = filter_raw(raw, users, add_uhash)
    tmp = dst.with_suffix(".tmp")
    df.write_parquet(tmp, compression="zstd", row_group_size=100_000)
    tmp.rename(dst)
    return {"day": day, "status": "ok", "raw_bytes": raw.stat().st_size, "raw_sha256": raw_sha, "raw_rows": raw_rows, "rows": df.height,
            "users": int(df["user_id"].n_unique()), "nulls": {c: int(df[c].null_count()) for c in df.columns}, "bytes": dst.stat().st_size, "sha256": file_sha256(dst),
            "hf_revision": REVISION, "filter_s": round(time.perf_counter() - t0, 1), "time": time.strftime("%F %T"), **meta}


# ------------------------------------------------------------------------------------------------ hub access
def listing(path: Path) -> dict[str, int]:
    """{path_in_repo: size} of dataset/full at the pinned revision (cached in ``path``)."""
    if path.exists():
        return json.loads(path.read_text())
    from huggingface_hub import HfApi

    last = None
    for a in range(6):
        try:
            out = {e.path: e.size for e in HfApi().list_repo_tree(REPO, path_in_repo="dataset/full", recursive=True, revision=REVISION, repo_type="dataset", token=False) if hasattr(e, "size")}
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(out))
            return out
        except Exception as ex:
            last = ex
            time.sleep(min(30 * 2**a, 600))
    raise RuntimeError(f"listing failed: {last}")


def download(rel: str, dst: Path, size: int, stall_s: float = STALL_S, attempts: int = 6, log: Callable[[str], None] = print) -> None:
    """Anonymous GET with Range resume into ``dst.part``; no bytes for ``stall_s`` seconds -> abort the attempt and resume. Backoff 30 s * 2**k. Raises after ``attempts`` failures."""
    import httpx
    from huggingface_hub import hf_hub_url

    url = hf_hub_url(REPO, rel, repo_type="dataset", revision=REVISION)
    part = dst.with_suffix(dst.suffix + ".part")
    dst.parent.mkdir(parents=True, exist_ok=True)
    last: Exception | None = None
    for a in range(attempts):
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            part.unlink()
            have = 0
        try:
            if have < size:
                hdr = {"Range": f"bytes={have}-"} if have else {}
                with httpx.stream("GET", url, headers=hdr, follow_redirects=True, timeout=httpx.Timeout(30.0, read=stall_s)) as r:
                    if r.status_code == 429:
                        raise RuntimeError(f"429 retry-after {r.headers.get('Retry-After')}")
                    if have and r.status_code == 200:  # server ignored Range
                        have = 0
                    elif r.status_code not in (200, 206):
                        raise RuntimeError(f"HTTP {r.status_code}")
                    with part.open("ab" if have else "wb") as f:
                        for chunk in r.iter_bytes(1 << 20):
                            f.write(chunk)
            if part.stat().st_size == size:
                part.rename(dst)
                return
            raise RuntimeError(f"size {part.stat().st_size} != listing {size}")
        except Exception as ex:
            last = ex
            wait = min(30 * 2**a, 600)
            log(f"  download {rel}: attempt {a + 1}/{attempts} failed ({type(ex).__name__}: {ex}); retry in {wait}s, {part.stat().st_size if part.exists() else 0}/{size} bytes kept")
            time.sleep(wait)
    raise RuntimeError(f"download of {rel} failed after {attempts} attempts: {last}")


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


# ------------------------------------------------------------------------------------------------ driver
def run_source(src: Source, lst: dict[str, int], users: pl.DataFrame, days: set[int] | None = None, limit: int | None = None, min_free_gb: float = MIN_FREE_GB,
               fetch: Callable[[str, Path, int], None] | None = None, out_root: Path | None = None, tmp: Path = TMP, reuse: Path | None = REUSE_DIR, pause_s: float = 1.0,
               log: Callable[[str], None] = print) -> dict:
    out_dir = (out_root or ROOT / "data/interim") / src.out
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    pat = re.compile(rf"dataset/full/{re.escape(src.remote)}/(\d{{5}})\.pq$")
    avail = {int(m.group(1)): p for p in lst if (m := pat.match(p))}
    want = sorted(d for d in avail if src.lo <= d <= src.hi and (days is None or d in days))
    absent = [d for d in range(src.lo, src.hi + 1) if d not in avail and (days is None or d in days)]
    fetch = fetch or (lambda rel, dst, size: download(rel, dst, size, log=log))
    done = skipped = n_failed = 0
    failed: list[int] = []
    t0 = time.perf_counter()
    for d in want:
        if limit is not None and done >= limit:
            break
        if day_done(out_dir, d, load_manifest(out_dir)):
            skipped += 1
            continue
        rel, size = avail[d], lst[avail[d]]
        fr = free_gb(out_dir)
        if fr < min_free_gb:
            raise DiskLow(f"free disk {fr:.0f} GB < {min_free_gb:.0f} GB before {src.name} day {d}: stopped cleanly (a re-run resumes)")
        dst = day_file(out_dir, d)
        dst.unlink(missing_ok=True)  # an output without an ok manifest line is a crash between rename and append: redo
        raw = tmp / rel
        reused = False
        t1 = time.perf_counter()
        try:
            cand = reuse / rel if reuse else None
            if cand is not None and cand.exists() and cand.stat().st_size == size:
                raw, reused = cand, True
            else:
                fetch(rel, raw, size)
            dl_s = time.perf_counter() - t1
            if raw.stat().st_size != size:
                raise RuntimeError(f"raw size {raw.stat().st_size} != listing {size}")
            e = process_file(raw, dst, users, d, src.uhash, {"source": src.name, "remote": rel, "dl_s": round(dl_s, 1), "mb_s": None if reused else round(size / max(dl_s, 1e-6) / 1e6, 1), "reused_raw": reused})
            append_manifest(out_dir, e)
            raw.unlink(missing_ok=True)
            done += 1
            log(f"{src.name} day {d}: raw {size / 1e9:.3f} GB, {e['raw_rows']:,} rows -> {e['rows']:,} Small rows, {e['users']:,} users, out {e['bytes'] / 1e6:.1f} MB, dl {dl_s:.0f} s"
                f"{'' if reused else f' ({e['mb_s']} MB/s)'}, filter {e['filter_s']} s ({done} done, {len(want) - done - skipped} to go)")
        except Exception as ex:
            n_failed += 1
            failed.append(d)
            dst.unlink(missing_ok=True)
            Path(raw).with_suffix(raw.suffix + ".part").unlink(missing_ok=True)
            if not reused:
                raw.unlink(missing_ok=True)
            append_manifest(out_dir, {"day": d, "status": "failed", "source": src.name, "remote": rel, "error": f"{type(ex).__name__}: {ex}"[:500], "time": time.strftime("%F %T")})
            log(f"{src.name} day {d}: FAILED ({type(ex).__name__}: {ex})")
        shutil.rmtree(tmp / ".cache", ignore_errors=True)
        time.sleep(pause_s)
    return {"source": src.name, "done": done, "skipped": skipped, "failed_days": failed, "absent_in_listing": absent, "wall_s": round(time.perf_counter() - t0, 1)}


app = typer.Typer(add_completion=False)


@app.command("run")
def run(source: str = typer.Option(..., help="history | receipts"), only: str = typer.Option("", help="history: comma list of domains"), days: str = typer.Option("", help="comma list of days (smoke test)"),
        limit: int = typer.Option(0, help="max new files per source (smoke test)"), min_free_gb: float = MIN_FREE_GB) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    users = small_user_ids(USERS)
    lst = listing(STATE / "listing.json")
    only_s = {x for x in only.split(",") if x}
    day_s = {int(x) for x in days.split(",") if x} or None
    results = []
    try:
        for s in SOURCES[source]:
            if only_s and s.name not in only_s:
                continue
            results.append(run_source(s, lst, users, day_s, limit or None, min_free_gb, log=lambda m: print(m, flush=True)))
    except DiskLow as ex:
        print(f"STOP: {ex}", flush=True)
        raise typer.Exit(3)
    bad = {r["source"]: r["failed_days"] for r in results if r["failed_days"]}
    print("SUMMARY " + json.dumps({"results": results}), flush=True)
    if bad:
        print(f"FAILED DAYS: {bad}", flush=True)
        raise typer.Exit(1)


if __name__ == "__main__":
    sys.exit(app())
