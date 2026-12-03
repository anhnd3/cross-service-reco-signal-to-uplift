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


def test_recency_table_uses_the_60_day_group_as_reference():
    from csr.modules.adoption import report_x2

    ci = {"r": -0.1, "r_lo": -0.2, "r_hi": 0.0}
    m = ("all", "naive", "aware", "highintent")
    sh = {"groups": {k: {"g": {"mean_abs": 0.1}} for k in m}, "source_shap_naive_minus_nonnaive": {"diff": 0.0, "lo": -0.1, "hi": 0.1, "note": "x"},
          "families": {"naive": {"offers/view": {"mean_abs": 0.1, "mean": 0.0}}}}
    res = {"A1": {"rows": 10, "positives": 2, "rounds": 5, "perm_importance": {k: {"g": ci} for k in m}, "shap": sh, "bridge": [],
                  "recency_reference": {"last_source_event_within_days": 60, "n": 5000, "pos": 5, "rate": 0.001, "n_no_source_event_60d": 90000, "pos_no_source_event_60d": 0},
                  "recency": [{"last_source_event_within_days": 1, "n1": 300, "rate1": 0.004, "rate0": 0.001, "lift": 4.0, "lo": 2.0, "hi": 7.0}]}}
    txt = report_x2.render(res, "val")
    assert "60 d (reference)" in txt and "4.00 [2.00, 7.00]" in txt and "0 adopters" in txt and "nan" not in txt.lower()
