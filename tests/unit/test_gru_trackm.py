import numpy as np
import torch

from csr.core.models import gru as G
from csr.modules.adoption import sequences as SQ
from csr.modules.adoption.report_trackm import DELTA_MIN, g2d


def _toy(n=600, L=12, seed=0):
    rng = np.random.default_rng(seed)
    tok = rng.integers(1, 6, (n, L)).astype(np.int16)
    ln = rng.integers(1, L + 1, n).astype(np.int16)
    for i, k in enumerate(ln):  # left padding
        tok[i, : L - k] = 0
    dt = rng.integers(0, SQ.N_DT, (n, L)).astype(np.int8)
    y = ((tok == 5).sum(1) >= 2).astype(np.int8)  # label depends on the multiset of tokens
    return tok, dt, ln, y


def test_gru_learns_a_token_count_rule_and_is_deterministic():
    tok, dt, ln, y = _toy()
    org = np.repeat([1, 2], len(y) // 2)
    p = G.GRUParams(hidden=16, d_cell=8, d_dt=4, head=8, batch=64, max_epochs=8, patience=8, lr=5e-3)
    tr, va = np.arange(0, 400), np.arange(400, 600)
    f1 = G.fit(tok, dt, ln, y, tr, va, org[va], 3, 5, SQ.N_DT, p)
    f2 = G.fit(tok, dt, ln, y, tr, va, org[va], 3, 5, SQ.N_DT, p)
    assert f1.best_ap > y[va].mean() * 1.5
    assert f1.curve == f2.curve or np.allclose(f1.curve, f2.curve, atol=1e-3)
    lg, emb = G.predict(f1.model, tok, dt, ln, batch=100, emb=True)
    assert lg.shape == (len(y),) and emb.shape == (len(y), p.head)
    assert np.allclose(lg, G.predict(f1.model, tok, dt, ln, batch=37), atol=1e-4)  # batch size does not matter


def test_padding_does_not_change_the_score():
    tok, dt, ln, y = _toy(50)
    p = G.GRUParams(hidden=8, d_cell=4, d_dt=2, head=4)
    m = G.GRUAdopt(5, SQ.N_DT, p).eval()
    a = G.predict(m, tok, dt, ln)
    dt2 = dt.copy()
    dt2[tok == 0] = 3  # whatever sits under the padding
    assert np.allclose(a, G.predict(m, tok, dt2, ln), atol=1e-5)


def test_g2d_rules():
    ok = {"r": 0.07}
    res = {"outcomes": {"A1": {"vs_q6": {"gru": {"r": -0.2}, "hyb_cf": ok}, "gru_cross_domain": {"r": 0.1}, "lgbm_cross_domain": {"r": 0.05}}}}
    g = g2d(res)
    assert g["pass"] and g["per_outcome"]["A1"]["delta_rule"] and not g["per_outcome"]["A1"]["sign_rule"] and DELTA_MIN == 0.064
    res["outcomes"]["A1"]["vs_q6"]["hyb_cf"] = {"r": 0.01}
    assert not g2d(res)["pass"]
    res["outcomes"]["A1"]["gru_cross_domain"] = {"r": -0.01}
    assert g2d(res)["pass"]


def test_require_cuda_refuses_the_cpu(monkeypatch):
    import pytest

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="refusing"):
        G.require_cuda()


def test_load_params_reads_the_outcome(tmp_path):
    import json

    from csr.modules.adoption.experiments.track_m import load_params

    f = tmp_path / "p.json"
    f.write_text(json.dumps({"params": {"A1": {"lr": 0.001, "hidden": 64, "d_cell": 16, "dropout": 0.2, "batch": 1024, "patience": 3, "max_epochs": 12}}}))
    p = load_params(f, "A1")
    assert (p.hidden, p.d_cell, p.batch, p.patience) == (64, 16, 1024, 3) and load_params(None, "A1") == G.GRUParams()
