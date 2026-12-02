import numpy as np

from csr.modules.adoption.experiments import x2


def test_parse_and_groups():
    cols = ["act__n_7d", "tgt__catalog__view__7d", "src__marketplace__search__click__30d", "src__offers__-__view__60d", "src__offers__n_items_7d", "srcvol__offers__n_60d"]
    assert x2.parse(cols[0]) is None and x2.parse(cols[1]) is None
    assert x2.parse(cols[2]) == ("marketplace", "search/click", "30d")
    assert x2.parse(cols[3]) == ("offers", "-/view", "60d")
    assert x2.parse(cols[4]) == ("offers", "n_items", "7d")
    assert x2.parse(cols[5]) == ("offers", "volume", "60d")
    g = x2.groups(cols)
    assert g["domain/offers"] == [3, 4, 5] and g["ref/act"] == [0] and g["window/60d"] == [3, 5]
    assert "offers/volume" not in x2.fam_cols(cols)


def test_rate_ratio_and_user_clusters():
    rng = np.random.default_rng(0)
    n = 4000
    users = rng.integers(0, 1000, n)
    inv = np.unique(users, return_inverse=True)[1]
    g1 = rng.random(n) < 0.3
    y = (rng.random(n) < np.where(g1, 0.2, 0.05)).astype(np.int8)
    r = x2.rate_ratio(inv, inv.max() + 1, g1, ~g1, y, 100, 17)
    assert 2.5 < r["lift"] < 6 and r["lo"] < r["lift"] < r["hi"] and r["n1"] == g1.sum()
