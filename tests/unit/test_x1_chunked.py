"""X1 scoring in chunks (plan 31.3.1): bounded-memory token merge, chunked token files and chunk-wise scoring give exactly what the one-shot code gave."""
import numpy as np
import polars as pl

from csr.modules.adoption import sequences as SQ
from csr.modules.adoption.experiments import x1 as X


def _parts(rng, sizes, L=6):
    uid = rng.permutation(1000)[: sum(sizes)]
    out, o = [], 0
    for n in sizes:
        u = np.sort(uid[o : o + n]).astype(np.int64)
        out.append(SQ.SeqBatch(u, rng.integers(0, 50, (n, L)).astype(np.int16), rng.integers(0, 7, (n, L)).astype(np.int8), rng.integers(0, L, n).astype(np.int16)))
        o += n
    return out


def test_merge_sorted_equals_concatenate_and_argsort():
    parts = _parts(np.random.default_rng(1), [40, 25, 0, 60])
    ref = SQ.SeqBatch(*[np.concatenate([getattr(p, f) for p in parts]) for f in ("user_id", "tok", "dt", "length")])
    o = np.argsort(ref.user_id, kind="stable")
    ref = SQ.SeqBatch(ref.user_id[o], ref.tok[o], ref.dt[o], ref.length[o])
    got = SQ.merge_sorted(list(parts), 6)
    for f in ("user_id", "tok", "dt", "length"):
        assert np.array_equal(getattr(got, f), getattr(ref, f)), f


def _fake_ev(tmp_path, n=1000, L=5):
    rng = np.random.default_rng(0)
    d = tmp_path / "mm"
    d.mkdir()
    np.save(d / "tok.npy", rng.integers(0, 9, (n, L)).astype(np.uint8))
    np.save(d / "dt.npy", rng.integers(0, 7, (n, L)).astype(np.uint8))
    np.save(d / "ln.npy", rng.integers(0, L, n).astype(np.int16))
    meta = pl.DataFrame({"user_id": np.arange(n), "origin": np.where(np.arange(n) < n // 2, 1235, 1242).astype(np.int32), "y": (rng.random(n) < 0.1).astype(np.int8)})
    sd = object.__new__(X.SeqData)
    sd.ev = {"dir": d, "meta": meta, "y": meta["y"].to_numpy(), "org": meta["origin"].to_numpy()}
    sd.mk = lambda a: X.Seqs(a["tok"], a["dt"], a["ln"])
    return sd


def test_eval_chunks_cover_all_rows_in_order(tmp_path):
    sd = _fake_ev(tmp_path)
    full = np.load(sd.ev["dir"] / "tok.npy")
    seen = []
    for lo, hi, x in sd.eval_chunks(chunk=300):
        t, _, _ = x.fetch(np.arange(len(x)))
        assert np.array_equal(t, full[lo:hi].astype(np.int64))
        seen.append((lo, hi))
    assert seen == [(0, 300), (300, 600), (600, 900), (900, 1000)]


def test_chunked_scoring_assembles_one_file(tmp_path, monkeypatch):
    sd = _fake_ev(tmp_path)
    monkeypatch.setattr(X.G, "predict", lambda model, x, *a, **k: x.fetch(np.arange(len(x)))[0].sum(1).astype(np.float32))
    monkeypatch.setattr(X, "SCORE_CHUNK", 300)
    class P:  # GRUParams stand-in
        amp = False
    out = tmp_path / "out"
    lg = X.score_seq_chunked(sd, None, P, out, "preds_t")
    path = X.assemble_parts(out, "preds_t")
    df = pl.read_parquet(path)
    assert df.height == 1000 and np.allclose(df["logit"].to_numpy(), lg) and (df["user_id"].to_numpy() == np.arange(1000)).all()
    assert (df["y"].to_numpy() == sd.ev["y"]).all() and not (out / ".parts" / "preds_t").exists()
    assert np.allclose(lg, np.load(sd.ev["dir"] / "tok.npy").astype(np.int64).sum(1))
