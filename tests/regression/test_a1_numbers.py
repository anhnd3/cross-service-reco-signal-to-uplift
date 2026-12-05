"""Light regression check: the headline numbers of Article 1 core v1.0 match the text of the committed reports."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOC = json.loads((Path(__file__).with_name("a1.json")).read_text())
ENTRIES = DOC["entries"]


def _fmt(e: dict) -> str:
    return f"{e['r_pct']:+.1f}% [{e['lo_pct']:+.1f}%, {e['hi_pct']:+.1f}%]"


def test_json_is_well_formed():
    assert DOC["entries"], "no entries"
    ids = [e["id"] for e in ENTRIES]
    assert len(ids) == len(set(ids))
    for e in ENTRIES:
        assert {"id", "source", "row_key", "r_pct", "lo_pct", "hi_pct"} <= e.keys()
        assert e["lo_pct"] <= e["r_pct"] <= e["hi_pct"], e["id"]
        assert (ROOT / e["source"]).is_file(), e["source"]
    assert {"primary_A1", "primary_B1", "primary_B2", "k1_naive_A1", "replication_R1_R5", "x4_rL_A1_tabm", "x4_cL_A1_tabm"} <= set(ids)


@pytest.mark.parametrize("e", ENTRIES, ids=[e["id"] for e in ENTRIES])
def test_value_matches_report_row(e):
    lines = (ROOT / e["source"]).read_text().splitlines()
    rows = [ln for ln in lines if e["row_key"] in ln]
    assert rows, f"row not found in {e['source']}: {e['row_key']}"
    needle = e.get("source_text", _fmt(e))  # how the report writes the value, when it is not "r [lo, hi]"
    assert any(needle in ln for ln in rows), f"{needle} not in the row of {e['source']}"


@pytest.mark.parametrize("e", ENTRIES, ids=[e["id"] for e in ENTRIES])
def test_value_appears_in_synthesis(e):
    assert _fmt(e) in (ROOT / DOC["synthesis"]).read_text(), e["id"]
