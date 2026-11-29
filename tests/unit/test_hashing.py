"""uhash_v1 is pinned: golden values, and the Polars path equals the pure-Python reference."""
import random

import polars as pl

from csr.core.hashing import uhash_v1, uhash_v1_py

GOLDEN = {0: 35, 1: 65, 2: 10, 17: 79, 42: 13, 1_000_003: 4, 2**32: 56, 2**63 - 1: 39, 2**64 - 1: 36}


def test_golden_values():
    for uid, bucket in GOLDEN.items():
        assert uhash_v1_py(uid) == bucket


def test_polars_matches_reference():
    ids = list(GOLDEN) + [random.Random(7).randrange(2**63) for _ in range(2000)]
    got = pl.DataFrame({"u": pl.Series(ids, dtype=pl.UInt64)}).select(uhash_v1(pl.col("u")))["uhash_v1"].to_list()
    assert got == [uhash_v1_py(i) for i in ids]
    assert min(got) >= 0 and max(got) <= 99
