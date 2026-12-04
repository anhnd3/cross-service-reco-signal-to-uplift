#!/usr/bin/env python3
"""X4 feasibility probe on SYNTHETIC data shaped like Q5 (docs/prereg/a1_x4_learners.md, section 9).

No val, gap or test origin is read. No AP, AUC, logloss or any other metric is computed, printed or
saved: the script records only device, VRAM, host RSS and wall time. Labels exist only because the
learners need a target; they are drawn from a weak synthetic signal and never scored.

    nice -n 19 uv run python scripts/run_guarded.py --limit-gb 24 -- \
        uv run python scripts/x4_probe.py xgb --out artifacts/m2b/x4_probe/xgb.json

Run one subcommand at a time (xgb, realmlp, tabicl), alone.
"""
from __future__ import annotations

import argparse
import json
import resource
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

N_FEAT = 165
POS_RATE = 0.005


def synth(n: int, seed: int = 0, n_feat: int = N_FEAT):
    """Float32 matrix with ~15% NaN (like sparse windows), heavy-tailed columns, ~0.5% positives."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, n_feat), dtype=np.float32)
    X[:, : n_feat // 2] = np.expm1(np.abs(X[:, : n_feat // 2]) * 1.5)  # count-like, heavy tail
    z = X[:, 0] * 0.3 + X[:, 1] * 0.2 - 0.5 * X[:, 2] + rng.standard_normal(n, dtype=np.float32)
    thr = np.quantile(z[: min(n, 200_000)], 1 - POS_RATE)
    y = (z > thr).astype(np.int8)
    X[rng.random(X.shape, dtype=np.float32) < 0.15] = np.nan
    return X, y


class Mon:
    """Poll nvidia-smi for GPU memory/util and getrusage for host RSS while a block runs."""

    def __init__(self, poll: float = 0.25):
        self.poll, self.vram, self.util, self._stop = poll, [], [], threading.Event()
        self.base = self._read()[0]

    @staticmethod
    def _read():
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True,
        ).stdout.strip().split(",")
        return float(out[0]), float(out[1])

    def _run(self):
        while not self._stop.is_set():
            m, u = self._read()
            self.vram.append(m)
            self.util.append(u)
            time.sleep(self.poll)

    def __enter__(self):
        self.t0 = time.perf_counter()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self.th.join()
        self.sec = time.perf_counter() - self.t0

    def summary(self):
        return {
            "sec": round(self.sec, 2),
            "vram_peak_mib_over_baseline": round(max(self.vram, default=0) - self.base, 0),
            "gpu_util_mean_pct": round(float(np.mean(self.util)), 1) if self.util else None,
            "gpu_util_max_pct": max(self.util, default=None),
            "host_peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024, 2),
        }


def probe_xgb(res: dict, n_train: int):
    import xgboost as xgb

    res["xgboost"] = xgb.__version__
    res["build_cuda"] = xgb.build_info().get("CUDA_VERSION")
    X, y = synth(n_train)
    n_val = 300_000
    Xv, _ = synth(n_val, seed=1)
    base = dict(device="cuda", tree_method="hist", max_depth=8, eta=0.1, subsample=0.8,
                colsample_bytree=0.8, min_child_weight=5, max_bin=256, seed=17)

    with Mon() as m:
        dtr = xgb.QuantileDMatrix(X, y, max_bin=256)
    res["quantile_dmatrix_1M"] = m.summary()

    def fit(name, params, rounds=200, d=dtr, obj=None):
        with Mon() as mm:
            b = xgb.train(params, d, rounds, obj=obj)
        res[name] = {**mm.summary(), "rounds": rounds, "sec_per_round": round(mm.sec / rounds, 3)}
        return b

    b = fit("binary_logistic_1M_200r_depth8", {**base, "objective": "binary:logistic"})
    with Mon() as m:
        b.predict(xgb.DMatrix(Xv))
    res["predict_300k"] = {**m.summary(), "rows_per_sec": round(n_val / m.sec)}
    # same booster and device, device check
    res["booster_device"] = json.loads(b.save_config())["learner"]["generic_param"].get("device")

    # rank:map, group = origin (three groups, rows sorted by group)
    sizes = [n_train // 3, n_train // 3, n_train - 2 * (n_train // 3)]
    d_rank = xgb.QuantileDMatrix(X, y, max_bin=256)
    d_rank.set_group(sizes)
    fit("rank_map_group_origin_1M_100r", {**base, "objective": "rank:map"}, rounds=100, d=d_rank)

    # focal loss as custom objective (gamma = 2)
    def focal(preds, dtrain):
        yy = dtrain.get_label()
        p = 1.0 / (1.0 + np.exp(-preds))
        g = 2.0
        pt = np.where(yy == 1, p, 1 - p)
        # numerically stable surrogate: weight the logistic gradient by (1 - pt)^gamma
        w = (1 - pt) ** g
        grad = w * (p - yy)
        hess = np.maximum(w * p * (1 - p), 1e-6)
        return grad, hess

    fit("focal_custom_obj_1M_100r", {k: v for k, v in base.items()}, rounds=100,
        d=xgb.QuantileDMatrix(X, y, max_bin=256), obj=focal)
    # per-cohort model: ~1/3 of the rows (naive-like subset), repeated for two cohorts
    idx = np.arange(n_train) % 3 == 0
    fit("per_cohort_333k_200r", {**base, "objective": "binary:logistic"},
        d=xgb.QuantileDMatrix(X[idx], y[idx], max_bin=256))


def probe_kmeans(res: dict, n_train: int):
    import torch

    X, _ = synth(n_train)
    x = torch.from_numpy(np.nan_to_num(X, nan=0.0)).cuda()
    x = (x - x.mean(0)) / (x.std(0) + 1e-6)
    torch.cuda.reset_peak_memory_stats()
    with Mon() as m:
        k = 64
        gen = torch.Generator(device="cuda").manual_seed(17)
        c = x[torch.randperm(x.shape[0], device="cuda", generator=gen)[:k]].clone()
        for _ in range(20):
            lab = torch.cdist(x, c).argmin(1)
            c = torch.stack([x[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
        torch.cuda.synchronize()
    res["kmeans_torch_k64_20it_1M"] = {**m.summary(),
                                       "torch_peak_alloc_mib": round(torch.cuda.max_memory_allocated() / 2**20)}


def probe_realmlp(res: dict, n_train: int):
    import importlib.metadata as md

    import torch
    from pytabkit import RealMLP_TD_S_Classifier
    res["pytabkit"] = md.version("pytabkit")
    def prep(A):  # pytabkit refuses NaN: median-style impute (0) + one NaN flag per column
        nanm = np.isnan(A)
        return np.concatenate([np.where(nanm, 0.0, A), nanm.astype(np.float32)], axis=1)

    X, y = synth(n_train)
    X = prep(X)
    Xv = prep(synth(200_000, seed=1)[0])
    res["realmlp_input_cols"] = X.shape[1]
    torch.cuda.reset_peak_memory_stats()
    # n_epochs=4 to measure cost per epoch; internal early stopping and val split disabled by n_cv=1
    # (val_fraction 0.1 of the synthetic rows). No metric is read.
    for ep in (1, 10, 30):
        clf = RealMLP_TD_S_Classifier(device="cuda", n_epochs=ep, random_state=17, val_fraction=0.1,
                                      batch_size=1024, verbosity=0, n_threads=6)
        with Mon() as m:
            clf.fit(X, y)
        res[f"realmlp_td_s_fit_1M_{ep}ep_bs1024"] = {**m.summary(), "sec_per_epoch_incl_setup": round(m.sec / ep, 1)}
    with Mon() as m:
        clf.predict_proba(Xv)
    res["realmlp_predict_200k"] = {**m.summary(), "rows_per_sec": round(200_000 / m.sec)}
    res["torch_peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    res["device_param"] = "cuda"


def probe_tabicl(res: dict, contexts: list[int]):
    import importlib.metadata as md

    import torch
    from tabicl import TabICLClassifier

    res["tabicl"] = md.version("tabicl")
    res["settings"] = {"n_estimators": ARGS.n_est, "batch_size": ARGS.bs, "kv_cache": ARGS.kv,
                       "query_chunk": ARGS.chunk, "n_query": ARGS.n_query}
    Xq, _ = synth(ARGS.n_query, seed=9)
    for n_ctx in contexts:
        X, y = synth(n_ctx, seed=3)
        y[: 2000] = 1  # make sure there are positives in every context
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        key = f"ctx_{n_ctx}"
        try:
            kv = {"none": False, "kv": "kv", "repr": "repr"}[ARGS.kv]
            clf = TabICLClassifier(device="cuda", n_estimators=ARGS.n_est, batch_size=ARGS.bs,
                                   kv_cache=kv, random_state=17, allow_auto_download=True, verbose=False)
            with Mon() as m:
                clf.fit(X, y)
            fit = m.summary()
            with Mon() as m:
                for i in range(0, ARGS.n_query, ARGS.chunk):
                    clf.predict_proba(Xq[i : i + ARGS.chunk])
            res[key] = {"fit": fit, "predict": {**m.summary(), "rows_per_sec": round(ARGS.n_query / m.sec, 1)},
                        "torch_peak_alloc_mib": round(torch.cuda.max_memory_allocated() / 2**20), "ok": True}
        except Exception as e:  # OOM or other: record and stop growing the context
            res[key] = {"ok": False, "error": repr(e)[:300]}
            torch.cuda.empty_cache()
            break
        Path(ARGS.out).write_text(json.dumps(res, indent=1))


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["xgb", "kmeans", "realmlp", "tabicl"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-train", type=int, default=1_000_000)
    ap.add_argument("--n-est", type=int, default=4)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--kv", choices=["none", "kv", "repr"], default="none")
    ap.add_argument("--chunk", type=int, default=5000)
    ap.add_argument("--n-query", type=int, default=20000)
    ap.add_argument("--contexts", type=int, nargs="*", default=[10_000, 25_000, 50_000, 100_000])
    ARGS = ap.parse_args()
    Path(ARGS.out).parent.mkdir(parents=True, exist_ok=True)
    res: dict = {"probe": ARGS.which, "synthetic": True, "n_feat": N_FEAT, "pos_rate": POS_RATE,
                 "n_train": ARGS.n_train, "no_metric_computed": True}
    {"xgb": lambda: probe_xgb(res, ARGS.n_train), "kmeans": lambda: probe_kmeans(res, ARGS.n_train),
     "realmlp": lambda: probe_realmlp(res, ARGS.n_train),
     "tabicl": lambda: probe_tabicl(res, ARGS.contexts)}[ARGS.which]()
    Path(ARGS.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
