import numpy as np
import polars as pl

from csr.core.features.base import Ctx, compute_optimized
from csr.modules.adoption.audit import redundancy_audit, volume_identity
from csr.modules.adoption.features import registry as R
from csr.modules.adoption.vocab import TECD


def test_audit_finds_constant_duplicate_and_linear_columns():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, 500))
    x = np.column_stack([a, b, a + b, 2 * a, np.zeros(500), rng.normal(size=500)])
    r = redundancy_audit(x, ["a", "b", "a_plus_b", "a2", "const", "noise"])
    assert r["const"] == ["const"] and r["non_const"] == 5
    assert r["rank_deficiency"] == 2  # a + b and 2a are linear in a, b
    assert r["n_pairs_abs_rho_gt_0.99"] >= 1


def test_volume_identity_is_exact_on_synthetic(synthetic):
    store, cfg, *_ = synthetic
    ctx, src = Ctx(159, cfg.win), store.source()
    blocks = R.build_blocks(TECD, cfg.win)
    users = pl.DataFrame(compute_optimized(blocks["elig"], src, None, ctx).select("user_id"))
    frames = {n: compute_optimized(blocks[n], src, users, ctx, "retail") for n in ("act", "tgt", "srcvol")}
    assert all(v == 0.0 for v in volume_identity(frames, cfg.win.feature_days, TECD.domains, "retail").values())
