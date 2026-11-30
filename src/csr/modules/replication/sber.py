"""E1.8 replication on the Sber trio: Zvuk (source, music listening) -> MegaMarket (target, e-commerce), plan sections 21-22.

Hard rule (plan 22.2). MegaMarket contains (almost) only users who order, so *being present* in it reveals the outcome. Therefore:
population(origin) = Zvuk users active in [c - W, c), first seen in Zvuk before c - B, with **no MegaMarket event of any type before c**.
Outcome = first MegaMarket order (event code 0) in [t, t + H). No information about membership in MegaMarket is used anywhere, and with an empty
F_tgt the ladder is Q1 (volume / recency / frequency of Zvuk) against Q5 (Q1 + Zvuk semantics).

Time is integer microseconds since 2023-01-15 00:00 (day 0, `T_end` = 120). The locked-test guard of article 1 applies: the dev index reads MegaMarket
events of days < 96 only, and test origins (96, 103) are refused until git tag `a1-prereg` exists.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from csr.core.time.split import DayCalendar, assert_valid

EPOCH = datetime(2023, 1, 15)
DAY_US = 86_400_000_000
HOUR_US = 3_600_000_000
T_END = 120
DEV_END = 96  # first day of the locked-test label window
W_DAYS, B_DAYS, H_DAYS, G_DAYS = 30, 30, 14, 0.5

CAL = DayCalendar(
    name="sber_v1",
    train=(31, 38, 45, 52, 59),
    val=(74, 81),
    test=(96, 103),
    inner_train=(31, 38),
    inner_val=(59,),
    W=W_DAYS,
    B=B_DAYS,
    H=H_DAYS,
    g=G_DAYS,
    conf_extra=0,
    val_confirmed=False,
    t_start=0,
    t_end=T_END,
)

MM_EVENTS = {0: "order", 1: "favorite", 2: "view", 3: "cart"}


def calendar() -> DayCalendar:
    return assert_valid(CAL)


def split_of(day: int, cal: DayCalendar = CAL) -> str:
    for name in ("train", "val", "gap", "test"):
        if day in getattr(cal, name):
            return name
    raise KeyError(day)


def cutoff_us(day: int) -> int:
    return int(day * DAY_US - G_DAYS * DAY_US)


@dataclass(frozen=True)
class Paths:
    raw: Path
    interim: Path
    processed: Path

    @property
    def zvuk(self) -> Path:
        return self.interim / "zvuk"

    @property
    def mm(self) -> Path:
        return self.interim / "megamarket"

    @property
    def index(self) -> Path:
        return self.processed / "index"


# ---------------------------------------------------------------------------------------- interim
def _ts_expr() -> pl.Expr:
    return (pl.col("datetime") - pl.lit(EPOCH)).dt.total_microseconds().alias("ts")


def _write_days(df: pl.DataFrame, out: Path, chunk: int) -> None:
    for (day,), part in df.partition_by("day", as_dict=True, include_key=False).items():
        d = out / f"day={day:03d}"
        d.mkdir(parents=True, exist_ok=True)
        part.write_parquet(d / f"part-{chunk:04d}.pq", compression="zstd")


def build_interim(paths: Path | Paths, batch_rows: int = 6_000_000, uhash_lt: int = 100) -> dict:
    """Raw parquet -> hive day partitions with integer microsecond timestamps. Hard failures: ts outside [0, T_END) days.
    ``uhash_lt`` < 100 keeps users with uhash_v1 < N in both services (preflight only; the real queue uses 100)."""
    from csr.core.hashing import uhash_v1

    p = paths
    keep = (lambda df: df.filter(uhash_v1(pl.col("user_id")) < uhash_lt)) if uhash_lt < 100 else (lambda df: df)
    raw_z, raw_m = p.raw / "zvuk", p.raw / "megamarket"
    tracks = pl.read_parquet(
        raw_z / "zvuk-track_artist_embedding.parquet",
        columns=["track_id", "artist_id", "cluster_id"],
    ).unique("track_id", keep="first", maintain_order=True)
    info = {"zvuk_rows": 0, "mm_rows": 0, "zvuk_unmatched_track": 0}
    for i, b in enumerate(
        pq.ParquetFile(raw_z / "zvuk-interactions.parquet").iter_batches(batch_size=batch_rows)
    ):
        df = (
            pl.from_arrow(b)
            .with_columns(_ts_expr())
            .with_columns((pl.col("ts") // DAY_US).alias("day"))
        )
        assert df["day"].min() >= 0 and df["day"].max() < T_END, (
            "zvuk timestamp outside the 120 days"
        )
        df = keep(df)
        df = df.join(tracks, on="track_id", how="left").select(
            pl.col("user_id").cast(pl.Int64),
            "ts",
            pl.col("day").cast(pl.Int32),
            "session_id",
            "track_id",
            "artist_id",
            "cluster_id",
            "play_duration",
        )
        info["zvuk_rows"] += df.height
        info["zvuk_unmatched_track"] += int(df["artist_id"].null_count())
        _write_days(df, p.zvuk, i)
    for i, b in enumerate(
        pq.ParquetFile(raw_m / "megamarket.parquet").iter_batches(batch_size=batch_rows)
    ):
        df = (
            pl.from_arrow(b)
            .with_columns(_ts_expr())
            .with_columns((pl.col("ts") // DAY_US).alias("day"))
        )
        assert df["day"].min() >= 0 and df["day"].max() < T_END, (
            "megamarket timestamp outside the 120 days"
        )
        assert set(df["event"].unique().to_list()) <= set(MM_EVENTS), (
            "unknown megamarket event code"
        )
        df = keep(df)
        df = df.select(
            pl.col("user_id").cast(pl.Int64),
            "ts",
            pl.col("day").cast(pl.Int32),
            pl.col("event").cast(pl.Int8),
            "item_id",
            "category_id",
        )
        info["mm_rows"] += df.height
        _write_days(df, p.mm, i)
    info["zvuk_unmatched_share"] = info["zvuk_unmatched_track"] / max(info["zvuk_rows"], 1)
    (p.interim / "interim_info.json").write_text(json.dumps(info, indent=1))
    return info


def scan(dir_: Path, day_lo: int = 0, day_hi: int = T_END - 1) -> pl.LazyFrame:
    """Lazy scan of day partitions in [day_lo, day_hi] (inclusive); the day column comes from the file content."""
    files = [
        str(f)
        for d in range(max(day_lo, 0), min(day_hi, T_END - 1) + 1)
        for f in sorted((dir_ / f"day={d:03d}").glob("*.pq"))
    ]
    return pl.scan_parquet(files) if files else pl.DataFrame().lazy()


# ---------------------------------------------------------------------------------------- index
def build_index(paths: Paths, scope: str = "dev", repo: Path | None = None) -> dict:
    """first Zvuk event per user (all days; only ``< c - B`` is ever used) and first MegaMarket event / first order (scope days only)."""
    if scope not in ("dev", "full"):
        raise ValueError(scope)
    if scope == "full":
        from csr.modules.adoption.index import prereg_frozen

        if not (repo and prereg_frozen(repo)):
            raise PermissionError(
                "full MegaMarket index reads the locked-test label window; tag `a1-prereg` is missing"
            )
    end = DEV_END if scope == "dev" else T_END
    paths.index.mkdir(parents=True, exist_ok=True)
    if scope == "dev":
        fz = (
            scan(paths.zvuk)
            .group_by("user_id")
            .agg(pl.col("ts").min().alias("first_ts"))
            .sort("user_id")
            .collect(engine="streaming")
        )
        fz.write_parquet(paths.index / "first_zvuk.parquet", compression="zstd")
    mm = (
        scan(paths.mm, 0, end - 1)
        .group_by("user_id")
        .agg(
            pl.col("ts").min().alias("first_mm_ts"),
            pl.col("ts").filter(pl.col("event") == 0).min().alias("first_order_ts"),
        )
        .sort("user_id")
        .collect(engine="streaming")
    )
    assert mm.height == 0 or int(mm["first_mm_ts"].max()) < end * DAY_US
    mm.write_parquet(paths.index / f"first_mm_{scope}.parquet", compression="zstd")
    return {
        "scope": scope,
        "mm_users": mm.height,
        "mm_users_with_order": int(mm["first_order_ts"].is_not_null().sum()),
    }


# ---------------------------------------------------------------------------------------- samples
def window_events(paths: Paths, day: int, w_days: int = W_DAYS) -> pl.LazyFrame:
    """Zvuk events in [c - W, c) (half-open, exact microsecond cut)."""
    c = cutoff_us(day)
    lo = c - w_days * DAY_US
    return scan(paths.zvuk, lo // DAY_US, (c - 1) // DAY_US).filter(
        (pl.col("ts") >= lo) & (pl.col("ts") < c)
    )


def build_samples(
    paths: Paths, day: int, scope: str = "dev", cal: DayCalendar = CAL
) -> pl.DataFrame:
    """Eligible users of one origin with labels. Eligible: active in [c - W, c), first Zvuk event < c - B, no MegaMarket event < c."""
    c, t = cutoff_us(day), day * DAY_US
    end = DEV_END if scope == "dev" else T_END
    if t + H_DAYS * DAY_US > end * DAY_US:  # the label window [t, t + H) would read the locked-test days
        raise PermissionError(
            f"origin {day}: label window [t, t + H) reaches day {end}; needs the frozen pre-registration (tag a1-prereg)"
        )
    active = window_events(paths, day).select("user_id").unique().collect(engine="streaming")
    fz = pl.read_parquet(paths.index / "first_zvuk.parquet")
    mm = pl.read_parquet(paths.index / f"first_mm_{scope}.parquet")
    x = (
        active.join(fz, on="user_id", how="inner")
        .filter(pl.col("first_ts") < c - B_DAYS * DAY_US)
        .join(mm, on="user_id", how="left")
        .filter(
            pl.col("first_mm_ts").is_null() | (pl.col("first_mm_ts") >= c)
        )  # hard rule: no MegaMarket event before c
    )
    h = H_DAYS * DAY_US
    fo = pl.col("first_order_ts")
    strict_ok = t + h <= end * DAY_US
    y = (
        ((fo >= t) & (fo < t + h)).fill_null(False).cast(pl.Int8)
        if strict_ok
        else pl.lit(None, dtype=pl.Int8)
    )
    return x.select(
        "user_id",
        pl.lit("R1").alias("outcome_id"),
        pl.lit(day, dtype=pl.Int32).alias("origin"),
        y.alias("y_strict"),
        ((fo >= c) & (fo < t)).fill_null(False).cast(pl.Int8).alias("embargo_outcome"),
        pl.lit(split_of(day, cal)).alias("split"),
    ).sort("user_id")


def config_hash() -> str:
    spec = {
        "W": W_DAYS,
        "B": B_DAYS,
        "H": H_DAYS,
        "g": G_DAYS,
        "cal": [CAL.train, CAL.val, CAL.test, CAL.inner_train, CAL.inner_val],
        "version": "sber_v1",
    }
    return hashlib.sha256(json.dumps(spec, sort_keys=True, default=list).encode()).hexdigest()[:12]
