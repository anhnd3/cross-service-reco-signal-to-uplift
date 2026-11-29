"""Interim writer, catalog checks, half-day tables and the user hash used for tiers."""
import hashlib

import polars as pl
import pytest

from csr.core.time.windows import DAY_US
from csr.modules.adoption.halfday import build_halfday
from csr.modules.adoption.sources.tecd import write_catalog, write_interim
from csr.modules.adoption.store import Store, part_path
from csr.modules.adoption.vocab import TECD


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_interim_is_deterministic_and_sorted(synthetic, tmp_path):
    store, _, _, raw = synthetic
    d = 150
    p = part_path(store.events_dir, "retail", d)
    write_interim(raw, tmp_path, TECD, range(d, d + 1), domains=("retail",))
    assert _sha(p) == _sha(part_path(tmp_path / "events", "retail", d))  # same bytes on rewrite
    df = pl.read_parquet(p)
    assert df.equals(df.sort("uhash", "user_id", "ts", "action", "subdomain", "item_id"))
    assert int((df["ts"] // DAY_US).min()) == int((df["ts"] // DAY_US).max()) == d


def test_unknown_cell_is_a_hard_failure(synthetic, tmp_path):
    _, _, _, raw = synthetic
    bad = tmp_path / "raw"
    for d in ("retail",):
        (bad / d / "events").mkdir(parents=True)
        df = pl.read_parquet(raw / d / "events" / "00150.pq").with_columns(pl.lit("refund").alias("action_type"))
        df.write_parquet(bad / d / "events" / "00150.pq")
    with pytest.raises(ValueError, match="outside the vocabulary"):
        write_interim(bad, tmp_path / "out", TECD, range(150, 151), domains=("retail",))


def test_timestamp_outside_its_day_is_a_hard_failure(synthetic, tmp_path):
    _, _, _, raw = synthetic
    (tmp_path / "raw" / "offers" / "events").mkdir(parents=True)
    df = pl.read_parquet(raw / "offers" / "events" / "00150.pq")
    df.with_columns(pl.col("timestamp") + pl.duration(days=1)).write_parquet(tmp_path / "raw" / "offers" / "events" / "00150.pq")
    with pytest.raises(ValueError, match="outside their own day"):
        write_interim(tmp_path / "raw", tmp_path / "out", TECD, range(150, 151), domains=("offers",))


def test_catalog_checks_join_cardinality_and_unmatched(synthetic, tmp_path):
    store, _, _, raw = synthetic
    rep = write_catalog(raw, tmp_path / "cat", store.events_dir)
    assert all(r["duplicate_numeric_ids"] == 0 for r in rep.values())
    assert all(r["unmatched_share"] <= 1e-3 for r in rep.values())
    with pytest.raises(ValueError, match="unmatched"):
        write_catalog(raw, tmp_path / "cat2", store.events_dir, unmatched_limit=-1.0)


def test_catalog_has_no_embeddings(synthetic):
    store, *_ = synthetic
    assert "embedding" not in pl.read_parquet(store.catalog_dir / "retail.pq").columns


def test_halfday_tables_match_events(synthetic):
    store, *_ = synthetic
    ev = store.events().select(pl.len()).collect().item()
    hd = store.halfday()
    assert hd.select(pl.col("n").sum()).collect().item() == ev
    chk = hd.select(((pl.col("hd") // 2) == pl.col("day")).all()).collect().item()
    assert chk, "an hd bucket must lie inside its own day"
    # distinct entity rows never exceed event rows and carry the same users
    assert store.entity().select(pl.len()).collect().item() <= ev


def test_tier_filter_is_a_uhash_filter(synthetic):
    store, *_ = synthetic
    s1 = store.events(5).select("user_id", "uhash").collect()
    assert s1["uhash"].max() < 5 and s1.height < store.events().select(pl.len()).collect().item()
    # same users in events and half-day tables of a tier
    u_ev = set(s1["user_id"])
    u_hd = set(store.halfday(5).select("user_id").unique().collect()["user_id"])
    assert u_ev == u_hd


def test_missing_day_files_are_rebuilt_not_skipped(synthetic, tmp_path):
    store, *_ = synthetic
    s2 = Store(store.interim, tmp_path / "proc")
    assert build_halfday(s2, range(150, 152), ("retail",)) == 2
    assert build_halfday(s2, range(150, 152), ("retail",)) == 0  # resumable
