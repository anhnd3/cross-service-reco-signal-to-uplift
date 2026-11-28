"""Reads one real T-ECD day through scan_domain + validate (skipped when data is absent)."""
from pathlib import Path

import polars as pl
import pytest

from csr.core.schema import validate
from csr.modules.adoption.sources.tecd import scan_domain

ROOT = Path(__file__).resolve().parents[2] / "data/raw/tecd/dataset/small"
DAY = 1082


@pytest.mark.skipif(not (ROOT / "retail/events/01082.pq").exists(), reason="T-ECD probe not downloaded")
@pytest.mark.parametrize("domain", ["retail", "marketplace", "offers", "reviews"])
def test_scan_domain_one_real_day(domain):
    ev = validate(scan_domain(ROOT, domain, range(DAY, DAY + 1)).collect())
    assert ev.height > 0
    assert ev["domain"].unique().to_list() == [domain]
    # whole-day part of the Duration timestamp equals the file-name day
    days = ev["ts"].dt.replace_time_zone(None).dt.date().n_unique()
    assert days == 1
    assert ev["ts"].dt.hour().max() > 12  # events spread over the day, ms resolution kept
    if domain != "reviews":
        assert ev["item_id"].null_count() == 0
        assert ev["action"].dtype == pl.Utf8
