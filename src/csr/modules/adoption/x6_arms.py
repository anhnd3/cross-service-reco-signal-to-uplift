"""X6 feature sets, units and row loading (no torch): docs/prereg/a1_x6_signal_ext.md sections 6, 7, 8, 9 and 10.

Feature sets (``FSETS``): ``q2``, ``q2l`` = Q2 + L_tgt, ``q5`` (reused from X5 or re-tuned), ``q5l`` = Q5 + V + L_tgt + L_src, ``q5p`` (Q5 + P, reused or re-tuned), ``q5pr`` = Q5 + P + R\\*,
``q5prs`` = Q5 + P + the sensitivity receipts block, ``q5ps`` = Q5 + P + S, ``top`` = all five units, and the 32 lattice nodes ``lat00 .. lat31``.
Units per target: U1, U2 = the two other interaction domains (core source columns + their L part), U3 = reviews (V + its L part), U4 = payments P, U5 = receipts R\\*. Base = Q2L.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import polars as pl

from csr.modules.adoption import x6_blocks as B
from csr.modules.adoption.pipeline import load_arm

DOMAINS = ("retail", "marketplace", "offers")
OUTCOMES = ("A1", "B1", "B2")
SEEDS = (17, 23, 42)
REGISTERED_STORAGE_HASH = "649ba0f353a1"
REGISTERED_LABEL_HASHES = {"A1": "1fd898bce1fe", "B1": "19b56612f05d", "B2": "48c971a25030"}
IND = {"V": "rev__has_rev", "P": "pay__has_pay", "R": "rcpt__has_rcpt"}  # a zero-filled column per block: null after the join = the user has no row in the block


@dataclass(frozen=True)
class FSpec:
    core_src: tuple[bool, bool] = (False, False)  # the core source columns (srcvol / src) of U1, U2
    l_tgt: bool = False
    l_src: tuple[bool, bool, bool] = (False, False, False)  # L columns of U1, U2 and reviews
    v: bool = False
    p: bool = False
    r: str | None = None  # None, "prim" (primary receipts block) or "sens"
    s: bool = False

    @property
    def has_source_core(self) -> bool:
        return any(self.core_src)


Q5 = dict(core_src=(True, True))
FSETS: dict[str, FSpec] = {
    "q2": FSpec(), "q2l": FSpec(l_tgt=True), "q5": FSpec(**Q5), "q5l": FSpec(**Q5, l_tgt=True, l_src=(True, True, True), v=True), "q5p": FSpec(**Q5, p=True),
    "q5pr": FSpec(**Q5, p=True, r="prim"), "q5prs": FSpec(**Q5, p=True, r="sens"), "q5ps": FSpec(**Q5, p=True, s=True),
    "top": FSpec(**Q5, l_tgt=True, l_src=(True, True, True), v=True, p=True, r="prim"),
}
TUNED = ("q2", "q2l", "q5l", "q5pr", "q5prs", "q5ps", "top")  # the 7 studies per outcome; q5 and q5p are reused when the identity checks pass
REUSED = ("q5", "q5p")


def lattice_name(mask: int) -> str:
    return f"lat{mask:02d}"


def lattice_spec(mask: int) -> FSpec:
    b = [bool(mask >> i & 1) for i in range(5)]
    return FSpec(core_src=(b[0], b[1]), l_tgt=True, l_src=(b[0], b[1], b[2]), v=b[2], p=b[3], r="prim" if b[4] else None)


def fspec(name: str) -> FSpec:
    return lattice_spec(int(name[3:])) if name.startswith("lat") else FSETS[name]


@dataclass
class Env:
    store: object
    cfg: object
    lspec: B.LSpec = B.LSPEC
    p_variant: str = "P"  # the X5 primary block
    r_primary: str = "R"  # the primary receipts block (decision of the diagnostic)
    cat_json: dict | None = None
    sets_json: dict | None = None
    cluster_meta: dict | None = None

    def r_variant(self, which: str) -> str:
        return self.r_primary if which == "prim" else ("R_nocat" if self.r_primary == "R" else "R")


def others_of(tdom: str) -> list[str]:
    return [d for d in DOMAINS if d != tdom]


def unit_of(col: str, tdom: str) -> str:
    """Unit of a column of the top arm: ``base`` (act, tgt, L_tgt), ``U1`` / ``U2`` (core source columns and L of the other domains), ``U3`` (V and reviews L), ``U4`` (P), ``U5`` (R)."""
    o = others_of(tdom)
    p = col.split("__")
    if p[0] in ("act", "tgt"):
        return "base"
    if p[0] in ("srcvol", "src"):
        return {o[0]: "U1", o[1]: "U2"}[p[1]]
    if p[0] == "lng":
        return "base" if p[1] == tdom else "U3" if p[1] == "reviews" else {o[0]: "U1", o[1]: "U2"}[p[1]]
    if p[0] == "rev":
        return "U3"
    if p[0] == "pay":
        return "U4"
    if p[0] == "rcpt":
        return "U5"
    raise KeyError(f"column {col!r} cannot be assigned to a unit")


def registry_check(cfg, expected_hash: str | None = REGISTERED_STORAGE_HASH) -> dict:
    """Stage ``x6_s0_registry_check``: for each target the Q5 columns partition exactly into {act, tgt} and ``srcvol__d__*`` / ``src__d__*`` per domain d != target. Any unassignable column stops
    the stage. Also checks the storage hash and the label hashes of the registered config."""
    from csr.modules.adoption.features import registry as R

    blocks = R.build_blocks(cfg.vocab, cfg.win)
    out: dict = {"storage_hash": R.storage_hash(cfg.vocab, cfg.win), "targets": {}}
    if expected_hash is not None:
        assert out["storage_hash"] == expected_hash, f"storage hash {out['storage_hash']} != registered {expected_hash}"
    for oid, od in cfg.outcomes.items():
        t = od.domain
        cols = [*blocks["act"].columns(None), *blocks["tgt"].columns(t), *blocks["srcvol"].columns(t), *blocks["srcsem"].columns(t)]
        assert len(cols) == len(set(cols)), f"{oid}: duplicated Q5 columns"
        o = others_of(t)
        part: dict[str, list[str]] = {"base": [], "U1": [], "U2": []}
        for c in cols:
            u = unit_of(c, t)
            assert u in part, f"{oid}: column {c} fell into {u}"
            if u != "base":
                assert c.split("__")[1] != t, f"{oid}: source column {c} of the target domain"
            part[u].append(c)
        assert sum(len(v) for v in part.values()) == len(cols) and part["U1"] and part["U2"]
        out["targets"][oid] = {"target_domain": t, "U1": o[0], "U2": o[1], "n_q5": len(cols), **{k: len(v) for k, v in part.items()}, "act_in_base": len(blocks["act"].columns(None))}
    for oid, h in REGISTERED_LABEL_HASHES.items():
        if expected_hash is not None and oid in cfg.outcomes:
            assert cfg.label_hash(oid) == h, f"{oid}: label hash {cfg.label_hash(oid)} != registered {h}"
    return out


def sha_cols(cols: list[str]) -> str:
    return hashlib.sha256(json.dumps(list(cols)).encode()).hexdigest()


def sha_keys(meta: pl.DataFrame) -> str:
    """sha256 of the sorted (user, origin, outcome) keys of a sample table."""
    k = meta.select("user_id", pl.col("origin").cast(pl.Int64), "outcome_id").sort("user_id", "origin", "outcome_id")
    return hashlib.sha256(k.write_csv().encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ row loading
def _join_block(meta: pl.DataFrame, blk: pl.DataFrame, cols: list[str], ind: str, what: str) -> pl.DataFrame:
    key = meta.select("user_id", pl.col("origin").cast(pl.Int64))
    j = key.join(blk.select("user_id", "origin", *cols), on=["user_id", "origin"], how="left", maintain_order="left")
    assert j.height == meta.height and j[ind].null_count() == 0, f"a sample user has no row in block {what}: it is incomplete for this tier and origin set"
    return j


def load_rows(env: Env, tier: str, oid: str, fs: str, origins: list[int], neg_w: float = 1.0, seed: int = 17, full_origins: tuple[int, ...] = ()):
    """(meta, X float32, columns, flags) of a feature set: the core arm (Q2 or Q5, source columns filtered by unit), then L_tgt, L_src, V, P, R, S joined on (user_id, origin); every sample
    user must have a row in every block used (asserted). ``flags``: ``has_rev``, ``has_pay``, ``has_rcpt`` int8 for the blocks the arm contains."""
    from csr.modules.adoption.payments import load_pay

    st, cfg, sp = env.store, env.cfg, fspec(fs)
    tdom = cfg.outcomes[oid].domain
    oth = others_of(tdom)
    arm = "q5_all_tab" if sp.has_source_core else "q2_act_tgt"
    meta, x, cols = load_arm(st, cfg, tier, oid, origins, arm, neg_w, seed, full_origins)
    if sp.has_source_core and not all(sp.core_src):
        keep = [i for i, c in enumerate(cols) if unit_of(c, tdom) == "base" or sp.core_src[oth.index(c.split("__")[1])]]
        x, cols = x[:, keep], [cols[i] for i in keep]
    mats, names, flags = [x], list(cols), {}
    lsel: list[str] = []
    if sp.l_tgt:
        lsel += B.l_columns_domain(env.lspec, tdom)
    for d, on in zip((*oth, "reviews"), sp.l_src, strict=True):
        if on:
            lsel += B.l_columns_domain(env.lspec, d)
    if lsel:
        blk = B.load_block(st, cfg, tier, origins, B.VERSIONS["L"], B.l_spec(cfg.win, env.lspec), lsel)
        j = _join_block(meta, blk, lsel, next(c for c in lsel if c.endswith("__any")), "long_v1")
        mats.append(j.select(lsel).to_numpy(order="c").astype(np.float32))
        names += lsel
    if sp.v:
        vcols = B.v_columns(B.v_windows(cfg.win))
        j = _join_block(meta, B.load_block(st, cfg, tier, origins, B.VERSIONS["V"], B.v_spec(cfg.win), vcols), vcols, IND["V"], "rev_v1")
        mats.append(j.select(vcols).to_numpy(order="c").astype(np.float32))
        names += vcols
        flags["has_rev"] = j["rev__has_rev"].to_numpy().astype(np.int8)
    if sp.p:
        pay = load_pay(st, cfg, tier, origins, env.p_variant)
        pcols = [c for c in pay.columns if c not in ("user_id", "origin")]
        j = _join_block(meta, pay, pcols, IND["P"], "payments P")
        mats.append(j.select(pcols).to_numpy(order="c").astype(np.float32))
        names += pcols
        flags["has_pay"] = j["pay__has_pay"].to_numpy().astype(np.int8)
    if sp.r:
        var = env.r_variant(sp.r)
        nocat = var == "R_nocat"
        rcols = B.r_columns(B.r_windows(cfg.win), env.cat_json["n"], nocat)
        spec = B.r_spec(cfg.win, nocat, env.cat_json, env.sets_json)
        j = _join_block(meta, B.load_block(st, cfg, tier, origins, spec["version"], spec, rcols), rcols, IND["R"], spec["version"])
        mats.append(j.select(rcols).to_numpy(order="c").astype(np.float32))
        names += rcols
        flags["has_rcpt"] = j["rcpt__has_rcpt"].to_numpy().astype(np.int8)
    if sp.s:
        scols = B.sec_columns(k=int(env.cluster_meta["k"]))
        j = _join_block(meta, B.load_block(st, cfg, tier, origins, B.VERSIONS["S"], B.s_spec(cfg.win, env.cluster_meta, int(env.cluster_meta["k"])), scols), scols, "sec__n_0_30d", "sec_v1")
        mats.append(j.select(scols).to_numpy(order="c").astype(np.float32))
        names += scols
    return meta, (np.concatenate(mats, axis=1) if len(mats) > 1 else x), names, flags


def lattice_columns(cols: list[str], tdom: str, mask: int) -> list[int]:
    """Indices (into the column list of the ``top`` arm) of the columns of the lattice node ``mask``: the base and the units whose bit is set."""
    on = {"base"} | {f"U{i + 1}" for i in range(5) if mask >> i & 1}
    return [i for i, c in enumerate(cols) if unit_of(c, tdom) in on]


def column_groups(cols: list[str], tdom: str) -> dict[str, list[int]]:
    """Column indices by unit for the grouped-gain report: base, U1..U5."""
    g: dict[str, list[int]] = {}
    for i, c in enumerate(cols):
        g.setdefault(unit_of(c, tdom) if c.split("__")[0] in ("act", "tgt", "srcvol", "src", "lng", "rev", "pay", "rcpt") else "other", []).append(i)
    return g
