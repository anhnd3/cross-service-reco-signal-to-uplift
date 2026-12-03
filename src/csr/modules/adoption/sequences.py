"""Point-in-time event sequences for Track M on the real store (plan 5.3 F_seq, 26.2).

Goes through the same history slice as every tabular block: ``window_events`` keeps ts in ``[c - W, c)`` and the cutoff guard is asserted again on
the result, so the leakage canary of the tabular path covers the sequences too (tests/leakage/test_sequences.py).

One token is a cell of the vocabulary (domain | subdomain | action, 1..K, 0 = pad) and a bucket of the age of the event before the cutoff
(<1 d, <3 d, <7 d, <14 d, <30 d, <60 d, >= 60 d). The newest ``max_len`` events of a user are kept, oldest first, **left-padded**.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from csr.core.features.base import Ctx, window_events
from csr.core.time.windows import DAY_US, HOUR_US
from csr.modules.adoption.config_a1 import A1Config
from csr.modules.adoption.pipeline import CHUNK_BUCKETS
from csr.modules.adoption.store import TIERS, Store

DT_EDGES_H = (24, 72, 168, 336, 720, 1440)
N_DT = len(DT_EDGES_H) + 1
MAX_LEN = 500


@dataclass
class SeqBatch:
    user_id: np.ndarray  # int64 [n], sorted
    tok: np.ndarray  # int16 [n, L] cell id, 0 = pad (left)
    dt: np.ndarray  # int8 [n, L] age bucket
    length: np.ndarray  # int16 [n]


def cell_ids(cfg: A1Config) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "domain": [c[0] for c in cfg.vocab.cells],
            "subdomain": [c[1] for c in cfg.vocab.cells],
            "action": [c[2] for c in cfg.vocab.cells],
            "cid": np.arange(1, len(cfg.vocab.cells) + 1, dtype=np.int16),
        }
    )


def tokenize(ev: pl.DataFrame, c: int, cells: pl.DataFrame) -> pl.DataFrame:
    """Events -> (user_id, ts, item_id, cid, dt). Unknown vocabulary cells are a hard failure."""
    assert ev.height == 0 or int(ev["ts"].max()) < c, "event at or after the information cutoff"
    x = ev.join(cells, on=["domain", "subdomain", "action"], how="left")
    assert x["cid"].null_count() == 0, "event outside the fixed vocabulary"
    age_h = (c - pl.col("ts")) / HOUR_US
    dt = pl.sum_horizontal([(age_h >= e).cast(pl.Int8) for e in DT_EDGES_H]).cast(pl.Int8)
    return x.select("user_id", "ts", "item_id", "cid", dt.alias("dt"))


def pack(tok: pl.DataFrame, max_len: int) -> SeqBatch:
    """Newest ``max_len`` events per user, chronological, left-padded."""
    s = (
        tok.sort(["user_id", "ts", "item_id"])
        .group_by("user_id", maintain_order=True)
        .agg(pl.col("cid").tail(max_len), pl.col("dt").tail(max_len))
    )
    n = s.height
    lens = s["cid"].list.len().to_numpy().astype(np.int64)
    flat_c = s["cid"].explode().to_numpy().astype(np.int16)
    flat_d = s["dt"].explode().to_numpy().astype(np.int8)
    rows = np.repeat(np.arange(n), lens)
    pos = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens) + np.repeat(max_len - lens, lens)
    t = np.zeros((n, max_len), np.int16)
    d = np.zeros((n, max_len), np.int8)
    t[rows, pos], d[rows, pos] = flat_c, flat_d
    return SeqBatch(s["user_id"].to_numpy().astype(np.int64), t, d, lens.astype(np.int16))


def build_origin(store: Store, cfg: A1Config, tier: str, day: int, users: pl.DataFrame, max_len: int = MAX_LEN) -> SeqBatch:
    """Sequences of ``users`` (a ``user_id`` column) at origin ``day``; users without events in the window are absent."""
    ctx = Ctx(day, cfg.win)
    lo_us, hi_us = ctx.bounds()
    cells = cell_ids(cfg)
    top = TIERS[tier]
    parts: list[SeqBatch] = []
    for lo in range(0, top, CHUNK_BUCKETS):
        hi = min(lo + CHUNK_BUCKETS, top)
        ev = (
            window_events(store.events(hi, lo_us // DAY_US, (hi_us - 1) // DAY_US, uhash_lo=lo), ctx)
            .join(users.lazy().select("user_id"), on="user_id", how="semi")
            .select("user_id", "ts", "domain", "subdomain", "action", "item_id")
            .collect(engine="streaming")
        )
        if ev.height:
            parts.append(pack(tokenize(ev, ctx.c, cells), max_len))
    if not parts:
        return SeqBatch(np.empty(0, np.int64), np.empty((0, max_len), np.int16), np.empty((0, max_len), np.int8), np.empty(0, np.int16))
    return merge_sorted(parts, max_len)


def merge_sorted(parts: list[SeqBatch], max_len: int) -> SeqBatch:
    """Concatenate batches and order the rows by user_id (stable), identical to ``np.concatenate`` + ``argsort`` of the rows but with a bounded peak: the output is
    allocated once and every part is released as soon as it is copied (the concatenate-then-reorder version holds three copies of an S3 origin, ~8 GB)."""
    uid = np.concatenate([p.user_id for p in parts])
    order = np.argsort(uid, kind="stable")
    rank = np.empty(len(order), np.int64)
    rank[order] = np.arange(len(order))
    tok = np.empty((len(uid), max_len), np.int16)
    dt = np.empty((len(uid), max_len), np.int8)
    ln = np.empty(len(uid), np.int16)
    off = 0
    while parts:
        q = parts.pop(0)
        r = rank[off : off + len(q.user_id)]
        tok[r], dt[r], ln[r] = q.tok, q.dt, q.length
        off += len(q.user_id)
        del q
    return SeqBatch(uid[order], tok, dt, ln)


def cached_origin(store: Store, cfg: A1Config, tier: str, day: int, users: pl.DataFrame, max_len: int = MAX_LEN) -> SeqBatch:
    """``build_origin`` with an on-disk cache keyed by tier, origin, vocabulary, window and length (the user set is a function of the tier and the origin)."""
    key = f"{cfg.vocab.hash()}_w{cfg.win.W_days}_g{cfg.win.embargo_hours}_L{max_len}"
    path = store.tier_dir(tier) / "seq" / key / f"origin={day}.npz"
    if path.exists():
        z = np.load(path)
        return SeqBatch(z["user_id"], z["tok"], z["dt"], z["length"])
    b = build_origin(store, cfg, tier, day, users, max_len)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, user_id=b.user_id, tok=b.tok, dt=b.dt, length=b.length)
    return b


def gather(b: SeqBatch, user_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows of ``b`` for ``user_ids`` (users absent from the batch get an all-pad sequence)."""
    i = np.searchsorted(b.user_id, user_ids)
    i = np.clip(i, 0, max(len(b.user_id) - 1, 0))
    ok = (len(b.user_id) > 0) & (b.user_id[i] == user_ids) if len(b.user_id) else np.zeros(len(user_ids), bool)
    L = b.tok.shape[1]
    tok = np.zeros((len(user_ids), L), np.int16)
    dt = np.zeros((len(user_ids), L), np.int8)
    ln = np.zeros(len(user_ids), np.int16)
    if ok.any():
        tok[ok], dt[ok], ln[ok] = b.tok[i[ok]], b.dt[i[ok]], b.length[i[ok]]
    return tok, dt, ln


def restrict_to_domains(tok: np.ndarray, dt: np.ndarray, keep_cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """E1.11: keep only tokens whose cell id is in ``keep_cells``; the remaining tokens are compacted to the right end (newest last)."""
    keep = np.isin(tok, keep_cells) & (tok > 0)
    fl_t, fl_d, fl_k = tok[:, ::-1], dt[:, ::-1], keep[:, ::-1]  # newest first
    order = np.argsort(~fl_k, axis=1, kind="stable")  # kept tokens first, order preserved
    t2 = np.take_along_axis(fl_t, order, 1) * np.take_along_axis(fl_k, order, 1)
    d2 = np.take_along_axis(fl_d, order, 1) * np.take_along_axis(fl_k, order, 1)
    return np.ascontiguousarray(t2[:, ::-1]), np.ascontiguousarray(d2[:, ::-1])


def shuffle_order(tok: np.ndarray, dt: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """E1.6b: permute the cell tokens inside each sequence (multiset kept); the age buckets stay where they are, so the age profile is preserved
    and only the order of the events inside it is destroyed. Padding stays on the left."""
    rng = np.random.default_rng(seed)
    r = rng.random(tok.shape)
    r = np.where(tok > 0, r, -1.0)  # pads sort first -> stay left
    order = np.argsort(r, axis=1, kind="stable")
    out = np.take_along_axis(tok, order, 1)
    return out, dt


def tgt_cells(cfg: A1Config, domain: str) -> np.ndarray:
    return np.array([i + 1 for i, c in enumerate(cfg.vocab.cells) if c[0] == domain], dtype=np.int16)


def cache_dir(store: Store, tier: str) -> Path:
    return store.tier_dir(tier) / "seq"
