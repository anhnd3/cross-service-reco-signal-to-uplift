"""X5 amendment 1 (docs/prereg/a1_x5_amendment_1.md): brand -> catalogue-domain mapping from the Small item catalogues.

Rule (fixed before any X5 result): a brand_id belongs to the **retail / marketplace / offers set** iff at least one item of
``data/raw/tecd/dataset/small/<domain>/items.pq`` carries it as ``brand_id`` (null brand ids of items are ignored). The sets are **not exclusive**: a brand that is in several
catalogues is a member of each of them (so a brand in the retail catalogue is "retail" even if it also appears in offers). Payments with a null ``brand_id`` belong to no set.
The mapping is stored in ``configs/x5/brand_domains.json`` with one sha256 per list (sha256 of ``json.dumps(sorted ids)``) and the sha256 of the three source files; loading re-checks it.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import polars as pl

DOMAINS = ("retail", "marketplace", "offers")
ROOT = Path(__file__).resolve().parents[4]
BRAND_JSON = ROOT / "configs" / "x5" / "brand_domains.json"
SMALL = ROOT / "data" / "raw" / "tecd" / "dataset" / "small"
RULE = ("brand_id present on at least one item of the Small items.pq of the domain (null ignored); sets are not exclusive; payments with a null brand_id belong to no set; "
        "P_noretail removes the payments whose brand is in the retail set")


REGISTERED_SHA = {  # fixed in docs/prereg/a1_x5_amendment_1.md (sizes 8 / 231 / 5683)
    "retail": "b1f71b1ceb9792b042664bb4b1d98f36da1eaec17d9f6f575341a75a8950202b",
    "marketplace": "1c2d2e55fba29a4f27b71da7aa0e815a32c2fde5b0fc4a8261f006558a28a270",
    "offers": "c47e5bbce5544f5672c3f4b65e02caef310b3590131ae9aa4e1dff1f134a3a25",
}


def list_sha(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(sorted(int(i) for i in ids)).encode()).hexdigest()


def file_sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def build(small: Path = SMALL) -> dict:
    sets, src = {}, {}
    for d in DOMAINS:
        p = small / d / "items.pq"
        sets[d] = sorted(int(b) for b in pl.read_parquet(p, columns=["brand_id"])["brand_id"].drop_nulls().unique().to_list())
        src[d] = {"file": f"data/raw/tecd/dataset/small/{d}/items.pq", "sha256": file_sha(p)}
    over = {f"{a}&{b}": len(set(sets[a]) & set(sets[b])) for i, a in enumerate(DOMAINS) for b in DOMAINS[i + 1 :]}
    return {"rule": RULE, "source": src, "sizes": {d: len(sets[d]) for d in DOMAINS}, "overlap": over, "sha256": {d: list_sha(sets[d]) for d in DOMAINS}, **sets}


def load(path: Path = BRAND_JSON, registered: bool = True) -> dict:
    """The stored mapping; the sha256 of every list is re-checked against the file and (``registered=True``) against the registered values (a modified list is a hard error)."""
    d = json.loads(path.read_text())
    for dom in DOMAINS:
        assert list_sha(d[dom]) == d["sha256"][dom], f"{path}: the {dom} brand list was modified"
        assert not registered or d["sha256"][dom] == REGISTERED_SHA[dom], f"{path}: the {dom} brand list differs from the registered one"
    return d


def brand_set(dom: str, path: Path = BRAND_JSON) -> list[int]:
    return load(path)[dom]


if __name__ == "__main__":
    m = build()
    BRAND_JSON.parent.mkdir(parents=True, exist_ok=True)
    BRAND_JSON.write_text(json.dumps(m, indent=1))
    print(json.dumps({k: m[k] for k in ("sizes", "overlap", "sha256")}, indent=1))
