from pathlib import Path

import numpy as np

from csr.modules.adoption.config_a1 import a1_config
from csr.modules.adoption.features import registry as R
from csr.modules.adoption.features.dedup import derive_drop, load_drop


def test_derive_drop_flags_near_duplicates_of_non_transition_columns_only():
    rng = np.random.default_rng(0)
    n = rng.poisson(5, 5000).astype(np.float32)
    x = np.c_[n, n - rng.binomial(1, 0.002, 5000), rng.normal(size=5000), np.zeros(5000), n * 0.5]
    cols = ["tgt__n_30d", "trn__retail_to_retail", "trn__dt_mean_s", "trn__const", "trn__half"]
    got = derive_drop(x, cols)
    assert (
        set(got) == {"trn__retail_to_retail", "trn__half"}
        and got["trn__retail_to_retail"]["of"] == "tgt__n_30d"
    )


def test_registry_hash_depends_on_drops_but_storage_hash_does_not(monkeypatch):
    cfg = a1_config(Path(__file__).resolve().parents[2] / "configs/experiments/a1/e1_1_ladder.yaml")
    st, reg = R.storage_hash(cfg.vocab, cfg.win), R.registry_hash(cfg.vocab, cfg.win)
    monkeypatch.setattr(R, "load_drop", lambda: {"A1": ["trn__x"]})
    assert R.storage_hash(cfg.vocab, cfg.win) == st and R.registry_hash(cfg.vocab, cfg.win) != reg
    assert load_drop().get("A1") == ["trn__retail_to_retail"]
