"""The X1 tuning checkpoint: a restarted study loop keeps the probe, the derived number of trials and the finished studies."""
import json

import optuna.distributions as D
import pytest
import torch

from csr.modules.adoption.experiments import x1 as X

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _tune(ckpt, fit_fn, studies):
    dists = {"lr": D.FloatDistribution(3e-4, 3e-3, log=True)}
    return X._tune("toy", studies, 1.0, 17, 3, False, lambda o, v: (o, v), fit_fn, lambda t: {"lr": t.suggest_float("lr", 3e-4, 3e-3, log=True)}, {"lr": 1e-3}, {"lr": 1e-3}, dists,
                   {"lr": "log"}, lambda b: dict(b), log=lambda m: None, ckpt=ckpt)


def test_resume_after_interruption(tmp_path):
    ck = tmp_path / "p.partial.json"
    studies = [("A1", "all"), ("B1", "all")]
    calls = {"n": 0, "boom": True}

    def fit(d, p):
        calls["n"] += 1
        if d[0] == "B1" and calls["boom"] and calls["n"] > 3:  # the probes (2 calls) and the first study (2 trials) are done, the second study dies
            raise RuntimeError("killed")
        lr = p["lr"] if isinstance(p, dict) else 1e-3
        return 0.01, 0.01 + lr, 3

    with pytest.raises(RuntimeError, match="killed"):
        _tune(ck, fit, studies)
    part = json.loads(ck.read_text())
    assert set(part["studies"]) == {"A1/all"} and set(part["probe"]) == {"A1/all", "B1/all"} and part["n_trials"] == 3
    calls.update(n=0, boom=False)
    res = _tune(ck, fit, studies)
    assert set(res["studies"]) == {"A1/all", "B1/all"} and res["studies"]["A1/all"] == part["studies"]["A1/all"] and res["probe"] == part["probe"]
    assert calls["n"] == 2  # only the second study's two remaining trials ran: no new probe, the first study was not repeated
    assert res["n_trials"] == 3 and res["params"].keys() == {"A1/all", "B1/all"}


def test_checkpoint_of_another_budget_is_ignored(tmp_path):
    ck = tmp_path / "p.partial.json"
    ck.write_text(json.dumps({"kind": "toy", "probe": {"A1/all": {}}, "budget_gpu_h": 99, "studies": {"A1/all": {}}}))
    res = _tune(ck, lambda d, p: (0.01, 0.02, 1), [("A1", "all")])
    assert res["budget_gpu_h"] == 1.0 and res["studies"]["A1/all"]["n_done"] == 3
