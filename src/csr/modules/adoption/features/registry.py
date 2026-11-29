"""Feature registry: block instances, ladder arms and the registry hash (plan sections 5.3, 9.2, 11).

The hash covers block names and versions, every output column per target domain, the windows and the
vocabulary; it is stored in each run manifest and in the feature path, so a changed feature set can
never be read back as an old one.
"""
from __future__ import annotations

import hashlib
import json

from csr.core.time.windows import Windows
from csr.modules.adoption.features import blocks as B
from csr.modules.adoption.features.dedup import load_drop
from csr.modules.adoption.vocab import Vocab

SHARED = ("act", "trans")
PER_OUTCOME = ("tgt", "srcvol", "srcsem")

# Ladder arms of Track Q (plan 5.3): nested; every arm is a list of blocks. "ntv" is derived.
ARMS: dict[str, tuple[str, ...]] = {
    "q1_act": ("act",),
    "q2_act_tgt": ("act", "tgt"),
    "q3_act_tgt_ntv": ("act", "tgt", "ntv"),
    "q4_act_tgt_srcvol": ("act", "tgt", "srcvol"),
    "q5_all_tab": ("act", "tgt", "srcvol", "srcsem"),
    "q6_all_tab_trans": ("act", "tgt", "srcvol", "srcsem", "trans"),
    "q7_all_tab_emb": ("act", "tgt", "srcvol", "srcsem", "emb"),  # F_emb: sensitivity, not built in M1c
}
# E1.2 transfer arms (plan 20.3 stage 8): Q2 + the source features of ONE source domain (add-one), or Q5 without them (leave-one-out).
# They reuse the materialised blocks, so they are not part of the storage hash; they are part of the registry hash.
TRANSFER_BLOCKS = ("act", "tgt", "srcvol", "srcsem")
TRANSFER: dict[str, tuple[str, str]] = {f"t_{k}_{d}": (k, d) for k in ("add", "loo") for d in ("retail", "marketplace", "offers")}


def arm_blocks(arm: str) -> tuple[str, ...]:
    return TRANSFER_BLOCKS if arm in TRANSFER else ARMS[arm]


def applicable(arm: str, target_domain: str) -> bool:
    """A transfer arm about the target's own domain does not exist (there is no source block for it)."""
    return arm not in TRANSFER or TRANSFER[arm][1] != target_domain


def column_keep(arm: str, col: str) -> bool:
    """Column filter of a transfer arm: ``srcvol__<d>__*`` and ``src__<d>__*`` columns of the other domains are removed (add) or of ``d`` (leave out)."""
    if arm not in TRANSFER or not col.startswith(("srcvol__", "src__")):
        return True
    kind, d = TRANSFER[arm]
    dom = col.split("__")[1]
    return dom == d if kind == "add" else dom != d


NOT_BUILT = {"emb": "F_emb (item/brand embeddings) is a sensitivity block deferred to E1.7"}


def build_blocks(vocab: Vocab, win: Windows) -> dict[str, B.Block]:
    ks = win.feature_days
    return {
        "elig": B.Elig(vocab), "act": B.Act(vocab, ks), "tgt": B.Tgt(vocab, ks),
        "srcvol": B.SrcVol(vocab, ks), "srcsem": B.SrcSem(vocab, ks), "trans": B.Trans(vocab),
    }


def drop_columns(oid: str) -> list[str]:
    """Transition columns removed for ``oid`` (they repeat volume features, see ``features.dedup``)."""
    return load_drop().get(oid, [])


def storage_hash(vocab: Vocab, win: Windows) -> str:
    """Hash of the materialised columns: names the feature directory on disk (independent of column drops)."""
    blocks = build_blocks(vocab, win)
    spec = {
        "vocab": vocab.hash(), "windows": list(win.feature_days), "W": win.W_days,
        "g_hours": win.embargo_hours, "item_windows": list(B.ITEM_WINDOWS),
        "session_gap_us": B.SESSION_GAP_US, "trans_days": B.TRANS_DAYS,
        "blocks": {n: {"version": b.version, "shared": b.shared,
                       "columns": {d: b.columns(d) for d in (vocab.domains if not b.shared else (None,))}}
                   for n, b in blocks.items()},
        "arms": {k: list(v) for k, v in ARMS.items()},
        "layout": "chunked_v2",  # origin=<d>/part-<first uhash bucket>.pq
    }
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]


def registry_hash(vocab: Vocab, win: Windows) -> str:
    """Storage hash plus the column drops: stored in every run manifest."""
    spec = {"storage": storage_hash(vocab, win), "drop": load_drop(), "transfer": {k: list(v) for k, v in TRANSFER.items()}}
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]
