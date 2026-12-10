"""X6 data access (docs/prereg/a1_x6_signal_ext.md): the long history before day 1082, the Small interim events from day 1082, the reviews and the receipts, plus the user-level history
indexes of the E0 audit. Nothing here touches the core registry or the core indexes.

Layout (real data):

* ``data/interim/history_small/<domain>/<day:05d>.parquet`` days (retail 730, marketplace 516, offers 1022, reviews 0) to 1081: raw Small columns (``timestamp`` Duration, ``user_id`` u64,
  ``action_type``; reviews: ``brand_id``, ``rating``, ``text``, ``embedding``);
* ``data/interim/tecd/events/domain=<d>/day=<D>/part.pq`` (the core interim store, days 1082 to 1308) for retail, marketplace and offers;
* ``data/raw/tecd/dataset/small/reviews/<day:05d>.pq`` (reviews days 1082 to 1308);
* ``data/interim/receipts_small/<day:05d>.parquet`` (receipts days 1082 to 1308).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

from csr.core.hashing import uhash_v1
from csr.core.time.windows import DAY_US
from csr.modules.adoption.store import Store

ROOT = Path(__file__).resolve().parents[4]
SMALL_LO = 1082
INTERACTION = ("retail", "marketplace", "offers")
HIST_FIRST = {"retail": 730, "marketplace": 516, "offers": 1022, "reviews": 0}
OUTCOME_ACTIONS = {"A1": ("retail", "order"), "B1": ("marketplace", "clickout"), "B2": ("offers", "clickout")}


class CoverageError(ValueError):
    """A window or a day range is not covered by the local files: no feature is built on partial data."""


@dataclass(frozen=True)
class Layout:
    store: Store
    hist: Path = ROOT / "data" / "interim" / "history_small"
    reviews_raw: Path = ROOT / "data" / "raw" / "tecd" / "dataset" / "small" / "reviews"
    rcpt: Path = ROOT / "data" / "interim" / "receipts_small"
    small: Path = ROOT / "data" / "raw" / "tecd" / "dataset" / "small"
    small_lo: int = SMALL_LO
    hist_first: dict = field(default_factory=lambda: dict(HIST_FIRST))


def real_layout() -> Layout:
    return Layout(Store(ROOT / "data" / "interim" / "tecd", ROOT / "data" / "processed" / "a1"))


# ------------------------------------------------------------------------------------------------ day files
def hist_file(lay: Layout, domain: str, day: int) -> Path:
    return lay.hist / domain / f"{day:05d}.parquet"


def small_file(lay: Layout, domain: str, day: int) -> Path:
    """The Small file of a day >= small_lo: the interim partition (retail, marketplace, offers) or the raw reviews file."""
    from csr.modules.adoption.store import part_path

    return lay.reviews_raw / f"{day:05d}.pq" if domain == "reviews" else part_path(lay.store.events_dir, domain, day)


def day_file_of(lay: Layout, domain: str, day: int) -> Path:
    return hist_file(lay, domain, day) if day < lay.small_lo else small_file(lay, domain, day)


def check_days(lay: Layout, domain: str, lo_day: int, hi_day: int) -> int:
    """Every day file of ``domain`` in ``[lo_day, hi_day]`` exists; also a day before the first history day of the domain is an error. Returns the number of days."""
    if lo_day < lay.hist_first[domain]:
        raise CoverageError(f"{domain}: day {lo_day} is before the first history day {lay.hist_first[domain]}")
    missing = [d for d in range(lo_day, hi_day + 1) if not day_file_of(lay, domain, d).exists()]
    if missing:
        raise CoverageError(f"{domain}: {len(missing)} day files missing in {lo_day}..{hi_day}, first {missing[:5]}")
    return hi_day - lo_day + 1


def _scan_hist(lay: Layout, domain: str, lo_day: int, hi_day: int) -> pl.LazyFrame | None:
    files = [str(hist_file(lay, domain, d)) for d in range(lo_day, min(hi_day, lay.small_lo - 1) + 1)]
    if lo_day > min(hi_day, lay.small_lo - 1):
        return None
    miss = [f for f in files if not Path(f).exists()]
    if miss:
        raise CoverageError(f"{domain}: history day files missing, first {miss[:3]}")
    return _normalise(pl.scan_parquet(files), domain, "timestamp")


def _scan_small(lay: Layout, domain: str, lo_day: int, hi_day: int) -> pl.LazyFrame | None:
    lo = max(lo_day, lay.small_lo)
    if lo > hi_day:
        return None
    files = [small_file(lay, domain, d) for d in range(lo, hi_day + 1)]
    miss = [str(f) for f in files if not f.exists()]
    if miss:
        raise CoverageError(f"{domain}: day files missing, first {miss[:3]}")
    if domain == "reviews":
        return _normalise(pl.scan_parquet([str(f) for f in files]), domain, "timestamp")
    return pl.scan_parquet([str(f) for f in files]).select(pl.col("user_id").cast(pl.Int64), pl.col("ts").cast(pl.Int64), pl.col("action").cast(pl.Utf8))


def _normalise(lf: pl.LazyFrame, domain: str, ts_col: str) -> pl.LazyFrame:
    if domain == "reviews":
        return lf.select(pl.col("user_id").cast(pl.Int64), pl.col(ts_col).dt.total_microseconds().alias("ts"), pl.col("rating").cast(pl.Int64), pl.col("brand_id").cast(pl.Int64),
                         pl.col("text").is_not_null().alias("has_text"))
    return lf.select(pl.col("user_id").cast(pl.Int64), pl.col(ts_col).dt.total_microseconds().alias("ts"), pl.col("action_type").cast(pl.Utf8).alias("action"))


def scan_events(lay: Layout, domain: str, lo_us: int, hi_us: int, users: pl.DataFrame | None = None) -> pl.LazyFrame:
    """Events of ``domain`` with ts in ``[lo_us, hi_us)`` (history files before ``small_lo``, Small files from it), columns ``user_id, ts, action`` (reviews: ``user_id, ts, rating, brand_id,
    has_text``); with ``users`` (column ``user_id``) a semi join. A missing day file is a hard error. The range guards of the blocks decide ``lo_us`` and ``hi_us``."""
    d_lo, d_hi = lo_us // DAY_US, (hi_us - 1) // DAY_US
    parts = [p for p in (_scan_hist(lay, domain, d_lo, d_hi), _scan_small(lay, domain, d_lo, d_hi)) if p is not None]
    if not parts:
        raise CoverageError(f"{domain}: no day in [{d_lo}, {d_hi}]")
    lf = pl.concat(parts).filter((pl.col("ts") >= lo_us) & (pl.col("ts") < hi_us))
    return lf if users is None else lf.join(users.select(pl.col("user_id").cast(pl.Int64)).lazy(), on="user_id", how="semi")


# ------------------------------------------------------------------------------------------------ history indexes (E0)
def index_path(store: Store, name: str, scope: str | None = None) -> Path:
    return store.index_dir / (f"{name}_{scope}.parquet" if scope else f"{name}.parquet")


def scope_end(scope: str, dev_end: int, t_end: int) -> int:
    if scope not in ("dev", "full"):
        raise ValueError(scope)
    return dev_end if scope == "dev" else t_end


def build_first_event_domain(lay: Layout, domain: str, end_day: int, scope: str) -> pl.DataFrame:
    """``first_event_<domain>_<scope>.parquet``: user_id, uhash, first_ts_hist (min ts of the history files, null if none), first_ts_small (min ts of the Small files of days
    ``small_lo`` .. ``end_day - 1``), first_ts = the smaller of the two. CPU only, no model; the core ``first_event`` index is not touched."""
    assert domain in INTERACTION, domain
    hist = _scan_hist(lay, domain, lay.hist_first[domain], lay.small_lo - 1)
    small = _scan_small(lay, domain, lay.small_lo, end_day - 1)
    h = hist.group_by("user_id").agg(pl.col("ts").min().alias("first_ts_hist")) if hist is not None else pl.LazyFrame(schema={"user_id": pl.Int64, "first_ts_hist": pl.Int64})
    s = small.group_by("user_id").agg(pl.col("ts").min().alias("first_ts_small")) if small is not None else pl.LazyFrame(schema={"user_id": pl.Int64, "first_ts_small": pl.Int64})
    df = (h.join(s, on="user_id", how="full", coalesce=True)
          .with_columns(uhash_v1(pl.col("user_id")).alias("uhash"), pl.min_horizontal("first_ts_hist", "first_ts_small").alias("first_ts"))
          .select("user_id", "uhash", "first_ts_hist", "first_ts_small", "first_ts").sort("uhash", "user_id").collect(engine="streaming"))
    if df.height and int(df["first_ts"].max()) >= end_day * DAY_US:
        raise AssertionError(f"first_event_{domain}: a first event at or after day {end_day}")
    lay.store.index_dir.mkdir(parents=True, exist_ok=True)
    df.write_parquet(index_path(lay.store, f"first_event_{domain}", scope), compression="zstd")
    return df


def build_first_outcome_hist(lay: Layout) -> pl.DataFrame:
    """``first_outcome_hist.parquet``: outcome_id, uhash, user_id, first_ts, n of the qualifying target outcome (A1 retail order, B1 marketplace clickout, B2 offers clickout) in the **history
    files only** (days before ``small_lo``): the ``returning`` flag of E0. No Small day is read."""
    parts = []
    for oid, (dom, action) in OUTCOME_ACTIONS.items():
        lf = _scan_hist(lay, dom, lay.hist_first[dom], lay.small_lo - 1)
        parts.append(lf.filter(pl.col("action") == action).group_by("user_id").agg(pl.col("ts").min().alias("first_ts"), pl.len().alias("n")).with_columns(pl.lit(oid).alias("outcome_id")).collect(engine="streaming"))
    df = (pl.concat(parts).with_columns(uhash_v1(pl.col("user_id")).alias("uhash")).select("outcome_id", "uhash", "user_id", "first_ts", "n").sort("outcome_id", "uhash", "user_id"))
    assert df.height == 0 or int(df["first_ts"].max()) < lay.small_lo * DAY_US
    lay.store.index_dir.mkdir(parents=True, exist_ok=True)
    df.write_parquet(index_path(lay.store, "first_outcome_hist"), compression="zstd")
    return df


def burn_in_note(lay: Layout) -> dict:
    """Facts for the report: which event files the core ``first_event`` index sees."""
    return {"core_first_event_source": "store.events() (interim events of retail, marketplace, offers, days >= small_lo)", "small_lo": lay.small_lo,
            "history_first_days": dict(lay.hist_first), "reviews_in_core_first_event": False}


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.rename(path)
