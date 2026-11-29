import numpy as np

from csr.core.models import linear


def _data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.poisson(2.0, (n, 5)).astype(np.float32)
    x[rng.random(n) < 0.2, 4] = np.nan
    y = (rng.random(n) < 1 / (1 + np.exp(-(0.8 * np.log1p(x[:, 0]) - 3)))).astype(np.int8)
    return x, y


def test_prep_is_fit_on_train_and_handles_nan_and_negatives():
    x, y = _data()
    p = linear.Prep.fit(x)
    xt = p.transform(np.vstack([x[:10], [[-5, 0, 0, 0, np.nan]]]).astype(np.float32))
    assert xt.shape[1] == 5 + len(p.nan_cols) and np.isfinite(xt).all()


def test_select_c_returns_grid_value_and_fit_predicts_logits():
    x, y = _data(); xv, yv = _data(2000, 1)
    c, ap, per = linear.select_C(x, y, xv, yv, np.zeros(len(yv), int), grid=(0.01, 1.0))
    assert c in (0.01, 1.0) and ap == per[c] and ap > yv.mean()
    f = linear.fit(x, y, c)
    assert f.predict_logit(xv).shape == (2000,)
