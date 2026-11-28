"""Profiling of T-ECD Small (checks P1-P2): day listing, schemas, action table, per-day volume.

`list_days` only talks to the Hugging Face API (no download). `profile` and `probe_manifest`
read the local files under ``data/raw/tecd/dataset/small``.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import polars as pl

from csr.modules.adoption.sources.tecd import day_files

REPO_ID = "t-tech/T-ECD"
SMALL = "dataset/small"
EVENT_DOMAINS = ("retail", "marketplace", "offers", "reviews")


def list_days() -> dict:
    """Days and sizes of Small per domain, straight from the Hub (answers Q2, no download)."""
    from huggingface_hub import HfApi

    api = HfApi()
    sha = api.dataset_info(REPO_ID).sha
    days: dict[str, dict[int, int]] = defaultdict(dict)
    static: dict[str, int] = {}
    for e in api.list_repo_tree(REPO_ID, path_in_repo=SMALL, repo_type="dataset", recursive=True):
        size = getattr(e, "size", None)
        if size is None:
            continue
        parts = e.path.split("/")
        m = re.fullmatch(r"(\d{5})\.pq", parts[-1])
        if m:
            days[parts[2]][int(m.group(1))] = size
        else:
            static[e.path] = size
    return {"sha": sha, "days": dict(days), "static": static}


def format_days(info: dict) -> str:
    lines = [f"dataset sha: {info['sha']}", ""]
    ref = None
    for dom, d in sorted(info["days"].items()):
        ks = sorted(d)
        contig = ks[-1] - ks[0] + 1 == len(ks)
        ref = ref or set(ks)
        lines.append(
            f"{dom:12s} days {ks[0]}..{ks[-1]} n={len(ks)} contiguous={contig} "
            f"total={sum(d.values()) / 1e9:.2f} GB mean={sum(d.values()) / len(d) / 1e6:.1f} MB/day "
            f"same_as_first={set(ks) == ref}"
        )
    lines.append("")
    for path, size in sorted(info["static"].items()):
        lines.append(f"{path}  {size / 1e6:.1f} MB")
    return "\n".join(lines)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_manifest(root: Path, dataset_sha: str, out: Path) -> dict:
    """sha256 of every downloaded parquet, plus the dataset commit sha."""
    files = {str(p.relative_to(root)): {"bytes": p.stat().st_size, "sha256": _sha256(p)}
             for p in sorted(root.rglob("*.pq"))}
    manifest = {"repo": REPO_ID, "dataset_sha": dataset_sha, "path": SMALL, "files": files}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=1))
    return manifest


def _md(df: pl.DataFrame) -> str:
    cols = df.columns
    rows = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.iter_rows()]
    return "\n".join(rows)


def _day_of(f: Path) -> int:
    return int(f.stem)


def profile(root: Path, out: Path) -> str:
    """Write the dataset profile (markdown) for whatever days are present locally."""
    sec: list[str] = ["# T-ECD Small: profile of the local probe", ""]

    # P1: schemas, timestamp type and day consistency
    sec += ["## P1. Schemas and timestamp", ""]
    for name in ("users.pq", "brands.pq"):
        sec += [f"`{name}`: `{dict(pl.scan_parquet(root / name).collect_schema())}`", ""]
    for dom in ("retail", "marketplace", "offers"):
        sec += [f"`{dom}/items.pq`: `{dict(pl.scan_parquet(root / dom / 'items.pq').collect_schema())}`", ""]
    ts_rows = []
    for dom in EVENT_DOMAINS:
        fs = day_files(root, dom)
        if not fs:
            continue
        lf = pl.scan_parquet(fs[0])
        schema = lf.collect_schema()
        first = lf.select(pl.col("timestamp").min().alias("mn"), pl.col("timestamp").max().alias("mx")).collect()
        mn, mx = first["mn"][0], first["mx"][0]
        ts_rows.append({
            "domain": dom,
            "columns": ", ".join(f"{k}:{v}" for k, v in schema.items() if k != "embedding"),
            "first_file": fs[0].name,
            "ts_min": str(mn),
            "ts_max": str(mx),
            "day_matches_file": mn.days == _day_of(fs[0]) and mx.days == _day_of(fs[0]),
        })
    sec += [_md(pl.DataFrame(ts_rows)), ""]
    note = (
        "Timestamp: column `timestamp`, dtype `Duration[us]` (days since an undisclosed origin). "
        "Whole days equal the file-name day, resolution is microseconds, so intra-day order and a "
        "12h embargo are well defined (Q1). No wall-clock date exists: only relative time is used."
    )
    sec += [note, ""]

    # P2: action_type x domain x subdomain
    sec += ["## P2. action_type x domain x subdomain (rows, users)", ""]
    parts = []
    for dom in ("retail", "marketplace", "offers"):
        lf = pl.scan_parquet(day_files(root, dom))
        has_sub = "subdomain" in lf.collect_schema().names()
        sub = pl.col("subdomain") if has_sub else pl.lit("-")
        parts.append(
            lf.group_by(pl.lit(dom).alias("domain"), sub.alias("subdomain"), "action_type")
            .agg(pl.len().alias("rows"), pl.col("user_id").n_unique().alias("users"))
            .collect()
        )
    acts = pl.concat(parts).sort("domain", "rows", descending=[False, True])
    sec += [_md(acts), ""]
    rv = pl.scan_parquet(day_files(root, "reviews")).select(
        pl.len().alias("rows"), pl.col("user_id").n_unique().alias("users"),
        pl.col("brand_id").n_unique().alias("brands"),
    ).collect()
    sec += [f"reviews (no action_type): {rv.rows(named=True)[0]}", ""]

    # per-day volume
    sec += ["## Per-day volume (probe days)", ""]
    vol = []
    for dom in EVENT_DOMAINS:
        for f in day_files(root, dom):
            n, u = pl.scan_parquet(f).select(pl.len(), pl.col("user_id").n_unique()).collect().row(0)
            vol.append({"domain": dom, "day": _day_of(f), "rows": n, "users": u,
                        "MB": round(f.stat().st_size / 1e6, 1)})
    v = pl.DataFrame(vol)
    summary = v.group_by("domain").agg(
        pl.len().alias("days"), pl.col("rows").mean().round(0).alias("rows/day"),
        pl.col("users").mean().round(0).alias("users/day"), pl.col("MB").mean().round(1).alias("MB/day"),
    ).sort("domain")
    sec += [_md(summary), ""]
    sec += ["<details><summary>per day</summary>", "", _md(v.sort("domain", "day")), "", "</details>", ""]

    # preliminary user overlap across domains (probe window, any action)
    sec += ["## Preliminary user overlap (probe window, any action)", ""]
    sets = {
        dom: set(pl.scan_parquet(day_files(root, dom)).select("user_id").unique().collect()["user_id"].to_list())
        for dom in EVENT_DOMAINS
    }
    users = pl.scan_parquet(root / "users.pq").select(pl.len()).collect().item()
    ov = []
    for a in EVENT_DOMAINS:
        row = {"domain": a, "users": len(sets[a])}
        for b in EVENT_DOMAINS:
            row[f"in_{b}"] = len(sets[a] & sets[b])
        ov.append(row)
    sec += [f"users.pq rows: {users}", "", _md(pl.DataFrame(ov)), ""]

    text = "\n".join(sec)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    return text
