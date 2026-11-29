"""Zvuk features over [c - W, c): F_act-like volume features (arm R1) and listening semantics (arm R5 = R1 + semantics).

The window cut is made by ``sber.window_events`` (exact microsecond half-open cut) before any feature runs, so a feature never sees ts >= c.
Columns are fixed by ``act_columns()`` / ``sem_columns()`` (not by the data) and every value is Float32.
"""

from __future__ import annotations

import polars as pl

from csr.modules.replication.sber import DAY_US, HOUR_US

WINDOWS = (1, 7, 30)
SEM_WINDOWS = (7, 30)
SHORT_PLAY_S = 5.0  # a play shorter than this is a skip


def act_columns() -> list[str]:
    cols = (
        [f"act__n_{k}d" for k in WINDOWS]
        + [f"act__sessions_{k}d" for k in WINDOWS]
        + [f"act__play_s_{k}d" for k in WINDOWS]
    )
    return cols + [
        "act__active_days_30d",
        "act__recency_h",
        "act__span_h",
        "act__events_per_active_day",
    ]


def sem_columns() -> list[str]:
    cols = []
    for k in SEM_WINDOWS:
        cols += [
            f"sem__tracks_{k}d",
            f"sem__artists_{k}d",
            f"sem__clusters_{k}d",
            f"sem__repeat_ratio_{k}d",
        ]
    cols += [
        "sem__skip_share_30d",
        "sem__play_mean_s_30d",
        "sem__play_p50_s_30d",
        "sem__events_per_session_30d",
        "sem__session_len_mean_h_30d",
        "sem__artist_entropy_30d",
        "sem__night_share_30d",
        *[f"sem__hour_{h:02d}_share_30d" for h in range(24)],
    ]
    return cols


def _w(c: int, k: int) -> pl.Expr:
    return pl.col("ts") >= c - k * DAY_US


def act(ev: pl.LazyFrame | pl.DataFrame, c: int, users: pl.DataFrame) -> pl.DataFrame:
    lf = ev.lazy() if isinstance(ev, pl.DataFrame) else ev
    ex: list[pl.Expr] = []
    for k in WINDOWS:
        ex += [
            pl.len().filter(_w(c, k)).alias(f"act__n_{k}d"),
            pl.col("session_id").filter(_w(c, k)).n_unique().alias(f"act__sessions_{k}d"),
            pl.col("play_duration").filter(_w(c, k)).sum().alias(f"act__play_s_{k}d"),
        ]
    ex += [
        pl.col("day").filter(_w(c, 30)).n_unique().alias("act__active_days_30d"),
        ((c - pl.col("ts").max()) / HOUR_US).alias("act__recency_h"),
        ((c - pl.col("ts").min()) / HOUR_US).alias("act__span_h"),
    ]
    agg = (
        lf.join(users.lazy().select("user_id"), on="user_id", how="semi")
        .with_columns((pl.col("ts") // DAY_US).alias("day"))
        .group_by("user_id")
        .agg(ex)
    )
    agg = agg.with_columns(
        (pl.col("act__n_30d") / pl.col("act__active_days_30d").clip(1)).alias(
            "act__events_per_active_day"
        )
    ).collect(engine="streaming")
    cols = act_columns()
    zero = [c_ for c_ in cols if c_ not in ("act__recency_h", "act__span_h")]
    return (
        users.select("user_id")
        .join(agg, on="user_id", how="left")
        .with_columns(pl.col(zero).fill_null(0))
        .select("user_id", *[pl.col(x).cast(pl.Float32) for x in cols])
    )


def sem(ev: pl.LazyFrame | pl.DataFrame, c: int, users: pl.DataFrame) -> pl.DataFrame:
    lf = (ev.lazy() if isinstance(ev, pl.DataFrame) else ev).join(
        users.lazy().select("user_id"), on="user_id", how="semi"
    )
    lf = lf.with_columns(((pl.col("ts") % DAY_US) // HOUR_US).cast(pl.Int32).alias("hour"))
    ex: list[pl.Expr] = []
    for k in SEM_WINDOWS:
        n = pl.len().filter(_w(c, k))
        nt = pl.col("track_id").filter(_w(c, k)).n_unique()
        ex += [
            nt.alias(f"sem__tracks_{k}d"),
            pl.col("artist_id").filter(_w(c, k)).n_unique().alias(f"sem__artists_{k}d"),
            pl.col("cluster_id").filter(_w(c, k)).n_unique().alias(f"sem__clusters_{k}d"),
            pl.when(n > 0).then(1 - nt / n).otherwise(None).alias(f"sem__repeat_ratio_{k}d"),
        ]
    w30 = _w(c, 30)
    pl.len().filter(w30)
    ex += [
        (pl.col("play_duration") < SHORT_PLAY_S).filter(w30).mean().alias("sem__skip_share_30d"),
        pl.col("play_duration").filter(w30).mean().alias("sem__play_mean_s_30d"),
        pl.col("play_duration").filter(w30).quantile(0.5, "lower").alias("sem__play_p50_s_30d"),
        (pl.col("hour").is_between(0, 5)).filter(w30).mean().alias("sem__night_share_30d"),
    ]
    ex += [(pl.col("hour") == h).filter(w30).sum().alias(f"_h{h:02d}") for h in range(24)]
    base = lf.group_by("user_id").agg(ex).collect(engine="streaming")
    n30_u = (
        lf.filter(w30)
        .group_by("user_id")
        .agg(pl.len().alias("_n30"), pl.col("session_id").n_unique().alias("_s30"))
        .collect(engine="streaming")
    )
    sess = (
        lf.filter(w30)
        .group_by("user_id", "session_id")
        .agg(((pl.col("ts").max() - pl.col("ts").min()) / HOUR_US).alias("_len"))
        .group_by("user_id")
        .agg(pl.col("_len").mean().alias("sem__session_len_mean_h_30d"))
        .collect(engine="streaming")
    )
    ua = (
        lf.filter(w30)
        .group_by("user_id", "artist_id")
        .agg(pl.len().alias("_c"))
        .with_columns((pl.col("_c") / pl.col("_c").sum().over("user_id")).alias("_p"))
    )
    ent = (
        ua.group_by("user_id")
        .agg((-(pl.col("_p") * pl.col("_p").log()).sum()).alias("sem__artist_entropy_30d"))
        .collect(engine="streaming")
    )
    out = (
        base.join(n30_u, on="user_id", how="left")
        .join(sess, on="user_id", how="left")
        .join(ent, on="user_id", how="left")
        .with_columns(
            (pl.col("_n30") / pl.col("_s30")).alias("sem__events_per_session_30d"),
            *[
                (pl.col(f"_h{h:02d}") / pl.col("_n30")).alias(f"sem__hour_{h:02d}_share_30d")
                for h in range(24)
            ],
        )
    )
    return (
        users.select("user_id")
        .join(out, on="user_id", how="left")
        .select("user_id", *[pl.col(x).cast(pl.Float32) for x in sem_columns()])
    )


ARMS = {"r1_act": ("act",), "r5_act_sem": ("act", "sem")}
