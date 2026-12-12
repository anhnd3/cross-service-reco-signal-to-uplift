import json
from pathlib import Path

import polars as pl

from csr.modules.adoption import tecd_extra as T


def _raw(path: Path, day: int) -> int:
    df = pl.DataFrame({"timestamp": [day * 86_400_000_000 + i for i in range(6)], "user_id": [1, 2, 3, 4, 5, 2], "brand_id": [7, None, 9, 1, 2, 3],
                       "price": [1.0, -2.0, None, 3.0, 4.0, 5.0], "transaction_hash": list("abcdef")},
                      schema={"timestamp": pl.Duration("us"), "user_id": pl.UInt64, "brand_id": pl.UInt64, "price": pl.Float64, "transaction_hash": pl.String})
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)
    return path.stat().st_size


def test_filter_manifest_resume(tmp_path):
    users = pl.DataFrame({"user_id": [2, 4]}, schema={"user_id": pl.UInt64})
    rel = "dataset/full/payments/receipts/01100.pq"
    size = _raw(tmp_path / "remote" / rel, 1100)
    lst = {rel: size}
    calls = []

    def fetch(r, dst, sz):
        calls.append(r)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((tmp_path / "remote" / r).read_bytes())

    src = T.Source("receipts", "payments/receipts", "receipts_small", 1099, 1101, uhash=True)
    kw = dict(fetch=fetch, out_root=tmp_path / "out", tmp=tmp_path / "tmp", reuse=None, pause_s=0, min_free_gb=0, log=lambda m: None)
    r = T.run_source(src, lst, users, **kw)
    assert r["done"] == 1 and r["failed_days"] == [] and r["absent_in_listing"] == [1099, 1101]
    out = tmp_path / "out/receipts_small"
    df = pl.read_parquet(out / "01100.parquet")
    assert set(df["user_id"].to_list()) == {2, 4} and df.height == 3
    assert df.schema["uhash"] == pl.UInt8 and df.schema["transaction_hash"] == pl.String and df.schema["timestamp"] == pl.Duration("us")
    e = json.loads((out / "manifest.jsonl").read_text().splitlines()[0])
    assert e["status"] == "ok" and e["raw_rows"] == 6 and e["rows"] == 3 and e["users"] == 2 and e["raw_bytes"] == size and e["nulls"]["brand_id"] == 1
    assert e["sha256"] == T.file_sha256(out / "01100.parquet")
    assert not (tmp_path / "tmp" / rel).exists()  # raw deleted
    r2 = T.run_source(src, lst, users, **kw)  # idempotent
    assert r2["skipped"] == 1 and r2["done"] == 0 and len(calls) == 1
    assert (out / "manifest.jsonl").read_text().count("\n") == 1


def test_failed_day_retried_and_history_schema_unchanged(tmp_path):
    users = pl.DataFrame({"user_id": [2]}, schema={"user_id": pl.UInt64})
    rel = "dataset/full/retail/events/00800.pq"
    size = _raw(tmp_path / "remote" / rel, 800)
    src = T.Source("retail", "retail/events", "history_small/retail", 800, 800)
    state = {"fail": True}

    def fetch(r, dst, sz):
        if state["fail"]:
            raise RuntimeError("boom")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((tmp_path / "remote" / r).read_bytes())

    kw = dict(out_root=tmp_path / "out", tmp=tmp_path / "tmp", reuse=None, pause_s=0, min_free_gb=0, log=lambda m: None)
    assert T.run_source(src, {rel: size}, users, fetch=fetch, **kw)["failed_days"] == [800]
    out = tmp_path / "out/history_small/retail"
    assert T.load_manifest(out)[800]["status"] == "failed" and not T.day_done(out, 800, T.load_manifest(out))
    state["fail"] = False
    assert T.run_source(src, {rel: size}, users, fetch=fetch, **kw)["done"] == 1
    df = pl.read_parquet(out / "00800.parquet")
    assert "uhash" not in df.columns and df.height == 2 and T.day_done(out, 800, T.load_manifest(out), verify=True)
