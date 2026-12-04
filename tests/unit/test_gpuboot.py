"""GPU bootstrap (X4): same AP as the CPU ``Boot`` for identical multiplicities, GPU AP = ``lgbm.macro_ap``, gate arithmetic."""
import numpy as np
import polars as pl
import pytest
import torch

from csr.core.eval.boot import Boot, rel_stats
from csr.core.eval.gpuboot import GBoot, check_gate, gpu_macro_ap
from csr.core.models.lgbm import macro_ap

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _df(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    uid = rng.integers(0, 1500, n)
    y = (rng.random(n) < 0.05).astype(np.int8)
    z = rng.standard_normal(n)
    return pl.DataFrame({"user_id": uid, "target": rng.choice(["A1", "B1"], n), "origin": rng.choice([1235, 1242, 1249], n), "y": y,
                         "s_a": np.round(z, 1),  # ties on purpose
                         "s_b": np.round(z + 0.8 * y + rng.standard_normal(n) * 0.5, 1), "cohort": rng.choice(["naive", "aware"], n)})


def test_gpu_ap_equals_cpu_with_same_multiplicities():
    df = _df()
    mask = (df["cohort"] == "naive").to_numpy()
    cpu = Boot(df, ["s_a", "s_b"], {"naive": mask})
    gpu = GBoot(df, ["s_a", "s_b"], {"naive": mask})
    pairs = [("all", "s_a"), ("all", "s_b"), ("naive", "s_a"), ("naive", "s_b")]
    p_cpu, p_gpu = cpu._all(pairs, None), gpu._all(pairs, None)[0]
    assert np.allclose(p_cpu, p_gpu, rtol=1e-12, atol=0)
    rng = np.random.default_rng(1)
    u = len(cpu.users)
    mult = np.stack([np.bincount(rng.integers(0, u, u), minlength=u) for _ in range(5)])
    got = gpu._all(pairs, torch.as_tensor(mult, dtype=torch.float64, device="cuda"))
    for b in range(5):
        assert np.allclose(cpu._all(pairs, mult[b]), got[b], rtol=1e-10, atol=0)


def test_gpu_macro_ap_matches_lgbm_macro_ap():
    df = _df(3000, 3)
    y, s, o = df["y"].to_numpy(), df["s_b"].to_numpy(), df["origin"].to_numpy()
    assert gpu_macro_ap(y, s, o) == pytest.approx(macro_ap(y, s, o), rel=1e-12)


def test_run_is_reproducible_and_replicates_centre_on_point():
    df = _df(4000, 5)
    gb = GBoot(df, ["s_a", "s_b"])
    pairs = [("all", "s_a"), ("all", "s_b")]
    p1, r1 = gb.run(pairs, 64, seed=17, batch=16)
    p2, r2 = gb.run(pairs, 64, seed=17, batch=16)
    assert np.array_equal(r1, r2) and np.array_equal(p1, p2)
    assert abs(np.nanmean(r1[:, 1]) - p1[1]) < 0.15 * p1[1]
    _, r3 = gb.run(pairs, 64, seed=18, batch=16)
    assert not np.array_equal(r1, r3)


def test_gate_passes_against_its_own_cpu_bootstrap():
    df = _df(8000, 7)
    cpu = Boot(df, ["s_a", "s_b"])
    pairs = [("all", "s_a"), ("all", "s_b")]
    point, reps = cpu.run(pairs, 400, 17, threads=2)
    ref = rel_stats(point[0], point[1], reps[:, 0], reps[:, 1])
    g = check_gate(df, "s_a", "s_b", ref, seeds=(17, 23), n_boot=400, tol=0.25)
    assert g["point_ok"] and g["pass"], g
    bad = check_gate(df, "s_a", "s_b", {**ref, "r": ref["r"] * 1.01}, seeds=(17,), n_boot=50)
    assert not bad["pass"] and not bad["point_ok"]
