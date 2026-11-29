"""Replication (Zvuk -> MegaMarket): hard rule of plan 22.2, window half-openness and the poison-event canary."""

from pathlib import Path

import polars as pl
import pytest

from csr.modules.replication import features as F
from csr.modules.replication import sber as S

D = 74  # a val origin: c = 73.5 d, t = 74 d, window [43.5 d, 73.5 d), burn-in: first Zvuk event < 43.5 d, labels [74, 88)
C, T = S.cutoff_us(D), D * S.DAY_US


def _zvuk(rows):
    return pl.DataFrame(
        rows,
        schema={
            "user_id": pl.Int64,
            "ts": pl.Int64,
            "session_id": pl.Int32,
            "track_id": pl.Int32,
            "artist_id": pl.Int32,
            "cluster_id": pl.Int32,
            "play_duration": pl.Float32,
        },
        orient="row",
    ).with_columns((pl.col("ts") // S.DAY_US).cast(pl.Int32).alias("day"))


def _mm(rows):
    return pl.DataFrame(
        rows,
        schema={
            "user_id": pl.Int64,
            "ts": pl.Int64,
            "event": pl.Int8,
            "item_id": pl.Int32,
            "category_id": pl.Int32,
        },
        orient="row",
    ).with_columns((pl.col("ts") // S.DAY_US).cast(pl.Int32).alias("day"))


def _write(df: pl.DataFrame, out: Path):
    for (day,), part in df.partition_by("day", as_dict=True, include_key=False).items():
        (out / f"day={day:03d}").mkdir(parents=True, exist_ok=True)
        part.write_parquet(out / f"day={day:03d}" / "part-0000.pq")


def _world(tmp_path, poison=False):
    p = S.Paths(tmp_path / "raw", tmp_path / "interim", tmp_path / "processed")
    h = S.HOUR_US
    z, m = [], []
    for u in (1, 2, 3, 4, 5, 6):  # every user listens early (burn-in) and inside the window
        z += [
            (u, 10 * S.DAY_US, 1, 100 + u, 7, 3, 30.0),
            (u, C - 5 * h, 1, 100 + u, 7, 3, 40.0),
            (u, C - 2 * h, 2, 200 + u, 8, 4, 2.0),
        ]
    z += [(7, C - 2 * h, 9, 1, 1, 1, 10.0)]  # user 7: no event before c - B -> burn-in excludes
    m += [
        (2, C - 3 * h, 2, 5, 5)
    ]  # user 2: a MegaMarket VIEW before c -> excluded by the hard rule
    m += [
        (3, C + h, 0, 5, 5)
    ]  # user 3: first order in the embargo [c, t) -> eligible, embargo_outcome = 1, y = 0
    m += [(4, T + 2 * S.DAY_US, 0, 5, 5)]  # user 4: order inside the label window -> y = 1
    m += [
        (5, C + 2 * h, 2, 5, 5),
        (5, T + 20 * S.DAY_US, 0, 5, 5),
    ]  # user 5: a view in the embargo, order after t + H -> y = 0
    if poison:
        for u in (1, 4):
            z += [
                (u, C, 3, 999, 9, 9, 99.0),
                (u, C + 1, 3, 998, 9, 9, 99.0),
                (u, T - 1, 3, 997, 9, 9, 99.0),
                (u, T, 3, 996, 9, 9, 99.0),
                (u, T + 7 * S.DAY_US, 3, 995, 9, 9, 99.0),
            ]
    _write(_zvuk(z), p.zvuk)
    _write(_mm(m), p.mm)
    S.build_index(p, "dev")
    return p


def test_calendar_is_valid_and_matches_plan_22():
    c = S.calendar()
    assert (
        c.train == (31, 38, 45, 52, 59)
        and c.val == (74, 81)
        and c.test == (96, 103)
        and c.inner_val == (59,)
    )


def test_population_rule_and_labels(tmp_path):
    s = S.build_samples(_world(tmp_path), D).sort("user_id")
    assert s["user_id"].to_list() == [1, 3, 4, 5, 6]  # 2: MegaMarket event before c; 7: burn-in
    got = {r["user_id"]: (r["y_strict"], r["embargo_outcome"]) for r in s.iter_rows(named=True)}
    assert got == {1: (0, 0), 3: (0, 1), 4: (1, 0), 5: (0, 0), 6: (0, 0)}


def test_poison_events_at_and_after_the_cutoff_change_nothing(tmp_path):
    clean, dirty = _world(tmp_path / "a"), _world(tmp_path / "b", poison=True)
    sc, sd = S.build_samples(clean, D), S.build_samples(dirty, D)
    assert sc.equals(sd)
    users = sc.select("user_id")
    for fn in (F.act, F.sem):
        a = fn(S.window_events(clean, D), S.cutoff_us(D), users)
        b = fn(S.window_events(dirty, D), S.cutoff_us(D), users)
        assert a.equals(b), fn.__name__


def test_window_is_half_open_and_features_have_hand_counts(tmp_path):
    p = _world(tmp_path)
    ev = S.window_events(p, D).collect()
    assert ev["ts"].max() < C and ev["ts"].min() >= C - 30 * S.DAY_US
    a = F.act(ev, C, pl.DataFrame({"user_id": [1]}))
    r = a.row(0, named=True)
    assert (
        r["act__n_1d"] == 2
        and r["act__n_30d"] == 2
        and r["act__sessions_30d"] == 2
        and r["act__play_s_30d"] == pytest.approx(42.0)
    )
    assert r["act__recency_h"] == pytest.approx(2.0)


def test_test_origins_are_refused_before_prereg(tmp_path):
    p = _world(tmp_path)
    with pytest.raises(PermissionError):
        S.build_samples(p, 96)
    with pytest.raises(PermissionError):
        S.build_index(p, "full", tmp_path)


def test_build_interim_maps_datetime_to_microseconds_and_partitions_by_day(tmp_path):
    from datetime import datetime

    raw = tmp_path / "raw"
    (raw / "zvuk").mkdir(parents=True)
    (raw / "megamarket").mkdir(parents=True)
    d1, d2 = datetime(2023, 1, 15, 0, 0, 1), datetime(2023, 3, 1, 12, 0, 0)  # day 0 and day 45
    pl.DataFrame(
        {
            "user_id": [1, 1, 2],
            "session_id": [1, 1, 2],
            "datetime": [d1, d2, d2],
            "track_id": [10, 10, 99],
            "play_duration": [1.0, 2.0, 3.0],
        },
        schema_overrides={
            "user_id": pl.Int32,
            "session_id": pl.Int32,
            "track_id": pl.Int32,
            "play_duration": pl.Float32,
            "datetime": pl.Datetime("ms"),
        },
    ).write_parquet(raw / "zvuk" / "zvuk-interactions.parquet")
    pl.DataFrame(
        {"track_id": [10], "artist_id": [5], "cluster_id": [2], "vector": [[0.1]]},
        schema_overrides={"track_id": pl.Int32, "artist_id": pl.Int32, "cluster_id": pl.Int32},
    ).write_parquet(raw / "zvuk" / "zvuk-track_artist_embedding.parquet")
    pl.DataFrame(
        {
            "user_id": [1],
            "datetime": [d2],
            "event": [0],
            "item_id": [7],
            "category_id": [3],
            "price": [0.5],
        },
        schema_overrides={
            "user_id": pl.Int32,
            "datetime": pl.Datetime("ms"),
            "event": pl.Int32,
            "item_id": pl.Int32,
            "category_id": pl.Int32,
            "price": pl.Float32,
        },
    ).write_parquet(raw / "megamarket" / "megamarket.parquet")
    p = S.Paths(raw, tmp_path / "interim", tmp_path / "processed")
    info = S.build_interim(p, batch_rows=2)
    assert info["zvuk_rows"] == 3 and info["mm_rows"] == 1 and info["zvuk_unmatched_track"] == 1
    z = pl.concat([pl.read_parquet(f) for f in sorted(p.zvuk.glob("day=*/*.pq"))]).sort(
        "user_id", "ts"
    )
    assert z["ts"].to_list()[:2] == [1_000_000, 45 * S.DAY_US + 12 * S.HOUR_US] and sorted(
        d.name for d in p.zvuk.glob("day=*")
    ) == ["day=000", "day=045"]
    assert z["artist_id"].to_list()[:2] == [5, 5] and z["artist_id"].null_count() == 1
