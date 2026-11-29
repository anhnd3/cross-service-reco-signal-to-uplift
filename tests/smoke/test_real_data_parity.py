"""Raw vs optimized parity of every block on the real interim store (S1 subset: uhash < 1, 3 origins).

Skipped when the interim/half-day tables are not on disk (`csr adoption interim` + `halfday`).
"""
from pathlib import Path

import pytest
from polars.testing import assert_frame_equal

from csr.core.features.base import Ctx, compute_optimized, compute_raw
from csr.modules.adoption.config_a1 import a1_config
from csr.modules.adoption.features import registry as R
from csr.modules.adoption.store import Store

ROOT = Path(__file__).resolve().parents[2]
STORE = Store(ROOT / "data" / "interim" / "tecd", ROOT / "data" / "processed" / "a1")
pytestmark = pytest.mark.skipif(not (STORE.hd_dir / "domain=offers" / "day=1308").exists(), reason="real store not built")


@pytest.mark.parametrize("day", [1150, 1220, 1249])
def test_real_parity(day):
    cfg = a1_config(ROOT / "configs/experiments/a1/e1_1_ladder.yaml")
    blocks = R.build_blocks(cfg.vocab, cfg.win)
    src = STORE.source(1)
    ctx = Ctx(day, cfg.win)
    elig_opt = compute_optimized(blocks["elig"], src, None, ctx).sort("user_id")
    elig_raw = compute_raw(blocks["elig"], src.events, None, ctx).sort("user_id")
    assert_frame_equal(elig_raw, elig_opt, check_exact=False, rel_tol=1e-6)
    users = elig_opt.select("user_id").head(3000)
    for name, b in blocks.items():
        if name == "elig":
            continue
        for tdom in ([None] if b.shared else ["retail", "marketplace", "offers"]):
            a = compute_raw(b, src.events, users, ctx, tdom).sort("user_id")
            o = compute_optimized(b, src, users, ctx, tdom).sort("user_id")
            assert a.columns == o.columns
            assert_frame_equal(a, o, check_exact=False, rel_tol=1e-6, abs_tol=1e-9)
