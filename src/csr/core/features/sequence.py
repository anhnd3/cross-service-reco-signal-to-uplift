"""Point-in-time event sequences for sequence models (GRU, SASRec, hybrid).

Goes through the SAME history slice as tabular features (events in
[origin - W, origin - g]), so the canary leakage test covers it too (gate PG1).
Optionally restricted to a set of domains, for E1.11 (target-only vs all domains).
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import polars as pl

from csr.core.features.base import history_slice
from csr.core.time.windows import Windows

# Δt buckets in hours before the origin: <1d, <3d, <7d, <14d, <30d, <60d, >=60d
DT_EDGES_H = [24, 72, 168, 336, 720, 1440]


def build_sequences(
    events: pl.DataFrame,
    origins: list[datetime],
    win: Windows,
    max_len: int = 200,
    domains: tuple[str, ...] | None = None,
) -> pl.DataFrame:
    """One row per (user_id, origin): token lists, oldest -> newest, last max_len events.

    Columns: domain, action, dt_bucket (lists), seq_len. Vocabularies are built by
    the model from these strings, so new domains or actions need no change here.
    """
    out = []
    for t in origins:
        h = history_slice(events, t, win)
        if domains is not None:
            h = h.filter(pl.col("domain").is_in(list(domains)))
        age_h = (pl.lit(t) - pl.col("ts")).dt.total_hours()
        h = h.with_columns(
            pl.sum_horizontal([(age_h >= e).cast(pl.Int8) for e in DT_EDGES_H])
            .cast(pl.Utf8)
            .alias("dt_bucket")
        )
        seq = (
            h.sort(["user_id", "ts"])
            .group_by("user_id", maintain_order=True)
            .agg(
                pl.col("domain").tail(max_len),
                pl.col("action").tail(max_len),
                pl.col("dt_bucket").tail(max_len),
                pl.col("ts").max().alias("last_ts"),
            )
            .with_columns(
                pl.col("domain").list.len().alias("seq_len"),
                pl.lit(t).cast(pl.Datetime("ms", "UTC")).alias("origin"),
            )
        )
        out.append(seq)
    return pl.concat(out)


def to_token_ids(seqs: pl.DataFrame, vocab: dict[str, int] | None = None, max_len: int = 200):
    """Left-padded int matrix of combined tokens 'domain|action|dt'. Returns (ids, vocab)."""
    toks = [
        [f"{d}|{a}|{b}" for d, a, b in zip(ds, acts, bs)]
        for ds, acts, bs in zip(seqs["domain"].to_list(), seqs["action"].to_list(),
                                 seqs["dt_bucket"].to_list())
    ]
    if vocab is None:  # build on TRAIN only; 0 = pad, 1 = unknown
        vocab = {"<pad>": 0, "<unk>": 1}
        for row in toks:
            for tok in row:
                vocab.setdefault(tok, len(vocab))
    ids = np.zeros((len(toks), max_len), dtype=np.int64)
    for i, row in enumerate(toks):
        row = row[-max_len:]
        if row:
            ids[i, -len(row):] = [vocab.get(tok, 1) for tok in row]
    return ids, vocab
