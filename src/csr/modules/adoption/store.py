"""Paths and lazy scans of the pipeline data store (plan section 9.1).

    data/interim/tecd/events/domain=*/day=*/part.pq          canonical events, all users
    data/interim/tecd/catalog/<domain>.pq
    data/processed/a1/index/{first_event,first_outcome_<scope>}.parquet
    data/processed/a1/halfday/domain=*/day=*/part.pq          (user_id, hd, subdomain, action): n, min_ts, max_ts
    data/processed/a1/halfday_entity/domain=*/day=*/part.pq   (user_id, hd, item_id) distinct
    data/processed/a1/<tier>/samples/<cfg>/outcome=*/origin=*/part.pq
    data/processed/a1/<tier>/features/<cfg>/{shared|outcome=*}/<block>/origin=*/part.pq

Events, half-day tables and indexes hold **all** users, sorted by ``(uhash, user_id, ts)``, so a
tier is a ``uhash < k`` filter that Parquet row-group statistics prune (S1 = 5, S2 = 20, S3 = 100).
Hive columns ``domain`` and ``day`` come from the directory names.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from csr.core.features.base import Source

TIERS = {"S1": 5, "S2": 20, "S3": 100}


def part_path(root: Path, domain: str, day: int) -> Path:
    return root / f"domain={domain}" / f"day={day}" / "part.pq"


@dataclass(frozen=True)
class Store:
    interim: Path  # .../interim/tecd
    processed: Path  # .../processed/a1

    @property
    def events_dir(self) -> Path:
        return self.interim / "events"

    @property
    def catalog_dir(self) -> Path:
        return self.interim / "catalog"

    @property
    def index_dir(self) -> Path:
        return self.processed / "index"

    @property
    def hd_dir(self) -> Path:
        return self.processed / "halfday"

    @property
    def ent_dir(self) -> Path:
        return self.processed / "halfday_entity"

    def tier_dir(self, tier: str) -> Path:
        return self.processed / tier

    @staticmethod
    def _scan(root: Path, uhash_lt: int, day_lo: int | None, day_hi: int | None, uhash_lo: int = 0) -> pl.LazyFrame:
        lf = pl.scan_parquet(str(root / "domain=*" / "day=*" / "part.pq"), hive_partitioning=True)
        if day_lo is not None:
            lf = lf.filter(pl.col("day") >= day_lo)
        if day_hi is not None:
            lf = lf.filter(pl.col("day") <= day_hi)  # inclusive
        if uhash_lo > 0:
            lf = lf.filter(pl.col("uhash") >= uhash_lo)
        return lf.filter(pl.col("uhash") < uhash_lt) if uhash_lt < 100 else lf

    def events(self, uhash_lt: int = 100, day_lo: int | None = None, day_hi: int | None = None, uhash_lo: int = 0) -> pl.LazyFrame:
        return self._scan(self.events_dir, uhash_lt, day_lo, day_hi, uhash_lo)

    def halfday(self, uhash_lt: int = 100, day_lo: int | None = None, day_hi: int | None = None, uhash_lo: int = 0) -> pl.LazyFrame:
        return self._scan(self.hd_dir, uhash_lt, day_lo, day_hi, uhash_lo)

    def entity(self, uhash_lt: int = 100, day_lo: int | None = None, day_hi: int | None = None, uhash_lo: int = 0) -> pl.LazyFrame:
        return self._scan(self.ent_dir, uhash_lt, day_lo, day_hi, uhash_lo)

    def source(self, uhash_lt: int = 100, uhash_lo: int = 0) -> Source:
        """Tables of the users with ``uhash_lo <= uhash < uhash_lt`` (a tier, or one slice of it)."""
        return Source(self.events(uhash_lt, uhash_lo=uhash_lo), self.halfday(uhash_lt, uhash_lo=uhash_lo),
                      self.entity(uhash_lt, uhash_lo=uhash_lo))
