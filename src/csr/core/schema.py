"""Canonical event schema shared by every dataset adapter (T-ECD, Zvuk/MegaMarket, ...).

``subdomain`` is optional (null where a dataset has none). The real pipeline stores time as integer
microseconds (``ts`` Int64, see ``core.time.windows``); the Datetime ``ts`` below is the legacy
frame format used by the sequence builder.
"""
from __future__ import annotations

import polars as pl

EVENT_SCHEMA: dict[str, pl.DataType] = {
    "user_id": pl.Int64(),
    "ts": pl.Datetime("ms", "UTC"),
    "domain": pl.Utf8(),
    "action": pl.Utf8(),
    "subdomain": pl.Utf8(),
    "item_id": pl.Int64(),
    "brand_id": pl.Int64(),
    "value": pl.Float32(),
}
REQUIRED = ("user_id", "ts", "domain", "action")


def validate(events: pl.DataFrame) -> pl.DataFrame:
    """Check required columns, cast to canonical dtypes, add missing optional columns as nulls."""
    missing = [c for c in REQUIRED if c not in events.columns]
    if missing:
        raise ValueError(f"events missing required columns: {missing}")
    exprs = []
    for name, dtype in EVENT_SCHEMA.items():
        if name in events.columns:
            exprs.append(pl.col(name).cast(dtype))
        else:
            exprs.append(pl.lit(None, dtype=dtype).alias(name))
    out = events.select(exprs)
    if out["user_id"].null_count() or out["ts"].null_count():
        raise ValueError("user_id and ts must not be null")
    return out.sort(["user_id", "ts"])
