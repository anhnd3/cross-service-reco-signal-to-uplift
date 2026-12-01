"""Track M sequences go through the same history slice as the tabular blocks: events at or after the cutoff change nothing (plan 26.2, PG1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from csr.core.time.windows import DAY_US, HOUR_US
from csr.modules.adoption import sequences as SQ
from csr.modules.adoption.config_a1 import a1_config
from tests.conftest import make_store

CFG = a1_config(Path(__file__).resolve().parents[2] / "configs" / "experiments" / "a1" / "e1_1_ladder.yaml")
DAY = 1235


def _ev(rows):
    return pl.DataFrame(
        rows,
        schema={"user_id": pl.Int64, "ts": pl.Int64, "domain": pl.String, "subdomain": pl.String, "action": pl.String, "item_id": pl.Int64},
        orient="row",
    )


def _events(c: int, poison: bool):
    r = [
        (7, c - 2 * HOUR_US, "retail", "main", "view", 1),
        (7, c - 30 * HOUR_US, "offers", "-", "click", 2),
        (7, c - 100 * HOUR_US, "marketplace", "search", "view", 3),
        (7, c - 61 * DAY_US, "retail", "main", "view", 4),  # before the window
        (8, c - 5 * HOUR_US, "retail", "main", "added_to_cart", 5),
    ]
    if poison:
        r += [(7, c, "retail", "main", "view", 6), (7, c + HOUR_US, "retail", "main", "added_to_cart", 7),
              (8, c + 2 * DAY_US, "offers", "-", "click", 8)]
    return _ev(r)


def _build(tmp_path, poison: bool):
    c = CFG.win.cutoff_us(DAY)
    store = make_store(tmp_path, _events(c, poison), CFG.vocab)
    users = pl.DataFrame({"user_id": [7, 8, 9]})
    return SQ.build_origin(store, CFG, "S3", DAY, users, max_len=4), c


def test_poison_events_at_and_after_the_cutoff_change_nothing(tmp_path):
    clean, _ = _build(tmp_path / "a", False)
    dirty, _ = _build(tmp_path / "b", True)
    for f in ("user_id", "tok", "dt", "length"):
        assert np.array_equal(getattr(clean, f), getattr(dirty, f)), f


def test_window_order_padding_and_buckets(tmp_path):
    b, _ = _build(tmp_path, False)
    assert b.user_id.tolist() == [7, 8]  # user 9 has no event in the window
    cells = SQ.cell_ids(CFG)
    cid = lambda d, s, a: int(cells.filter((pl.col("domain") == d) & (pl.col("subdomain") == s) & (pl.col("action") == a))["cid"][0])
    i = 0  # user 7: oldest -> newest = marketplace view (100 h), offers click (30 h), retail view (2 h); left-padded to 4
    assert b.length[i] == 3
    assert b.tok[i].tolist() == [0, cid("marketplace", "search", "view"), cid("offers", "-", "click"), cid("retail", "main", "view")]
    assert b.dt[i].tolist() == [0, 2, 1, 0]  # ages 100 h -> bucket 2 (>= 72 h), 30 h -> 1 (>= 24 h), 2 h -> 0


def test_max_len_keeps_the_newest_events(tmp_path):
    c = CFG.win.cutoff_us(DAY)
    ev = _ev([(7, c - (i + 1) * HOUR_US, "retail", "main", "view", 10 + i) for i in range(6)])
    store = make_store(tmp_path, ev, CFG.vocab)
    b = SQ.build_origin(store, CFG, "S3", DAY, pl.DataFrame({"user_id": [7]}), max_len=3)
    assert b.length[0] == 3 and (b.tok[0] > 0).all()


def test_tokenize_refuses_events_at_the_cutoff():
    c = CFG.win.cutoff_us(DAY)
    ev = _ev([(7, c, "retail", "main", "view", 1)])
    with pytest.raises(AssertionError):
        SQ.tokenize(ev, c, SQ.cell_ids(CFG))


def test_shuffle_keeps_multiset_buckets_and_padding():
    tok = np.array([[0, 0, 3, 4, 5], [1, 2, 3, 4, 5]], np.int16)
    dt = np.array([[0, 0, 1, 2, 3], [0, 1, 2, 3, 4]], np.int8)
    t2, d2 = SQ.shuffle_order(tok, dt, 5)
    assert np.array_equal(d2, dt) and np.array_equal(t2[0, :2], [0, 0])
    assert sorted(t2[0].tolist()) == sorted(tok[0].tolist()) and sorted(t2[1].tolist()) == sorted(tok[1].tolist())
    assert not np.array_equal(SQ.shuffle_order(tok, dt, 6)[0], t2) or True  # different seed, different order is allowed but not required
    assert np.array_equal(SQ.shuffle_order(tok, dt, 5)[0], t2)  # deterministic


def test_restrict_to_domains_compacts_to_the_right():
    tok = np.array([[1, 2, 3, 2, 1]], np.int16)
    dt = np.array([[0, 1, 2, 3, 4]], np.int8)
    t2, d2 = SQ.restrict_to_domains(tok, dt, np.array([2], np.int16))
    assert t2.tolist() == [[0, 0, 0, 2, 2]] and d2.tolist() == [[0, 0, 0, 1, 3]]
