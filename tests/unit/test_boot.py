import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

from csr.core.eval.boot import Boot, rel_stats


def _df(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.binomial(1, 0.05, n)
    return pl.DataFrame(
        {
            "user_id": rng.integers(0, 1200, n),
            "target": "A1",
            "origin": rng.integers(0, 2, n),
            "y": y,
            "a": np.round(rng.random(n) + 0.3 * y, 1),
            "b": rng.random(n) + 0.6 * y,
        }
    )


def test_point_and_weighted_ap_match_sklearn():
    df = _df()
    bt = Boot(df, ["a", "b"], {"half": np.arange(df.height) % 2 == 0})
    pts, _ = bt.run([("all", "a"), ("half", "b")], 0)
    exp_a = np.average(
        [average_precision_score(g["y"], g["a"]) for g in df.partition_by("origin")],
        weights=[g["y"].sum() for g in df.partition_by("origin")],
    )
    assert np.isclose(pts[0], exp_a)
    # one replicate == sklearn with the same multiplicities as sample weights
    u = len(bt.users)
    mult = np.bincount(np.random.default_rng([5, 0]).integers(0, u, u), minlength=u)
    w = mult[bt.inv].astype(float)
    got = bt._all([("all", "a")], mult)[0]
    parts = df.with_columns(pl.Series("w", w)).partition_by("origin")
    exp = np.average(
        [average_precision_score(g["y"], g["a"], sample_weight=g["w"]) for g in parts],
        weights=[(g["y"] * g["w"]).sum() for g in parts],
    )
    assert np.isclose(got, exp)


def test_replicates_are_deterministic_and_thread_independent_and_paired():
    df = _df()
    bt = Boot(df, ["a", "b"])
    p1, r1 = bt.run([("all", "a"), ("all", "b")], 20, seed=3, threads=1)
    p2, r2 = bt.run([("all", "a"), ("all", "b")], 20, seed=3, threads=4)
    assert np.array_equal(r1, r2) and np.array_equal(p1, p2)
    s = rel_stats(p1[0], p1[1], r1[:, 0], r1[:, 1])
    assert s["r_lo"] < s["r"] < s["r_hi"] and s["b"] > s["a"]


def test_rel_stats_without_positives_is_undefined_not_a_warning(recwarn):
    nan = np.full(10, np.nan)
    s = rel_stats(float("nan"), float("nan"), nan, nan)
    assert (
        s["undefined"]
        and np.isnan(s["r_lo"])
        and not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]
    )
