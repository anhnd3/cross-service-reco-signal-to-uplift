"""PG1: the sequence builder must pass the same canary as tabular features."""
from datetime import timedelta

import polars as pl
from polars.testing import assert_frame_equal

from csr.core.features.sequence import build_sequences, to_token_ids
from csr.core.time.windows import Windows
from csr.modules.adoption.synthetic import day

WIN = Windows()
ORIGINS = [day(120), day(150)]


def _canary(users, ts):
    n = len(users)
    return pl.DataFrame({
        "user_id": users, "ts": pl.Series([ts] * n).cast(pl.Datetime("ms", "UTC")),
        "domain": ["marketplace"] * n, "action": ["order"] * n,
        "value": pl.Series([1.0] * n, dtype=pl.Float32),
    })


def test_sequence_canary(events):
    users = events["user_id"].unique().head(50)
    for t in ORIGINS:
        base = build_sequences(events, [t], WIN)
        extra = [_canary(users, t - WIN.g + off)
                 for off in (timedelta(minutes=1), timedelta(hours=11), WIN.H)]
        after = build_sequences(pl.concat([events, *extra]), [t], WIN)
        key = ["user_id", "origin"]
        assert_frame_equal(base.sort(key), after.select(base.columns).sort(key))
        assert base["last_ts"].max() <= t - WIN.g


def test_sequence_domain_filter_and_max_len(events):
    s = build_sequences(events, ORIGINS[:1], WIN, max_len=20, domains=("marketplace",))
    assert s["seq_len"].max() <= 20
    assert set(s["domain"].explode().unique().to_list()) <= {"marketplace"}


def test_token_ids_left_padded_and_unknown(events):
    s = build_sequences(events, ORIGINS[:1], WIN, max_len=30)
    ids, vocab = to_token_ids(s, max_len=30)
    assert ids.shape == (s.height, 30)
    short = int(s["seq_len"].arg_min())
    assert (ids[short, : 30 - s["seq_len"][short]] == 0).all()
    ids2, _ = to_token_ids(s.with_columns(pl.col("action").list.eval(pl.lit("never_seen"))),
                           vocab, 30)
    assert set(ids2[ids2 > 0].tolist()) == {1}
