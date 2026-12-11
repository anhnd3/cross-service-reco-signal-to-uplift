#!/usr/bin/env python3
"""Equivalence and speed check of the XGBoost-GPU fast path on the REAL X6 tables. Run only after X6 has finished (it times stages: nothing else may use the GPU / CPU).

Re-runs a few X6 studies, final fits and lattice nodes with the default path and with the fast / parallel variants, and compares each against what X6 saved in
``<exec-root>/artifacts/x6`` (read only: nothing is written there) and against the default re-run. Outputs go to ``--out`` (default ``artifacts/perf_eq`` of this worktree).

    cd /home/aiden/Workspace/csr-perf
    PYTHONPATH=src /home/aiden/Workspace/csr-a1-exec/.venv/bin/python scripts/perf_equivalence_x6.py            # default selection, all variants
    PYTHONPATH=src /home/aiden/Workspace/csr-a1-exec/.venv/bin/python scripts/perf_equivalence_x6.py --studies A1/q2,B1/q2l --fits A1/q2 --variants default,fast_full,fast_cache

Variants: ``default`` (the old code), ``fast_full`` (fast path, margin = old call: bit-identical expected), ``fast_cache`` / ``fast_chunk`` (incremental margins: same decisions expected, margins
equal to float32 rounding), ``fast_cache_par`` (fast_cache + ``--workers`` worker processes). Per variant: wall time, speed-up against ``default``, per-trial time split (data build / train / eval),
and the equalities. Exit code 1 if a check that must hold fails: ``default`` != saved X6 (the baseline is not reproducible: nothing else can be judged), ``fast_full`` != ``default``, any variant with
different TPE parameters / best rounds / saved booster bytes / predictions beyond ``--tol``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

WORKTREE = Path(__file__).resolve().parents[1]
EXEC_DEFAULT = Path("/home/aiden/Workspace/csr-a1-exec")
VARIANTS = {"default": dict(fast=False, margin=None, workers=1), "fast_full": dict(fast=True, margin="full", workers=1), "fast_cache": dict(fast=True, margin="cache", workers=1),
            "fast_chunk": dict(fast=True, margin="chunk", workers=1), "fast_cache_par": dict(fast=True, margin="cache", workers=None)}
BIT_IDENTICAL = {"default", "fast_full"}  # variants whose fits must equal the saved X6 byte for byte
LOG = print


def gpu_busy_mib() -> float:
    try:
        return float(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.split()[0])
    except Exception:
        return float("nan")


def other_x6_running() -> bool:
    out = subprocess.run(["pgrep", "-af", "cli_x6|queue_x6|csr.cli"], capture_output=True, text=True).stdout.splitlines()
    return any("pgrep" not in ln and "perf_equivalence" not in ln for ln in out)


def make_env(root: Path):
    """The X6 environment, built from the exec root's data and configs (what ``cli_x6.make_env`` does, with explicit paths and without the git guards)."""
    from csr.modules.adoption import x6_blocks as B
    from csr.modules.adoption.config_a1 import a1_config
    from csr.modules.adoption.store import Store
    from csr.modules.adoption.x6_arms import Env
    from csr.modules.adoption.x6_guards import X5_BLOCKS

    cfg = a1_config(root / "configs" / "experiments" / "a1" / "e1_1_ladder.yaml")
    store = Store(root / "data" / "interim" / "tecd", root / "data" / "processed" / "a1")
    cat, sets = json.loads((root / "configs" / "x6" / "receipt_categories.json").read_text()), json.loads((root / "configs" / "x6" / "receipt_item_sets.json").read_text())
    cj = root / "configs" / "x6" / "brand_clusters.json"
    meta = B.check_clusters(root / "data" / "processed" / "a1" / "brand_clusters_k32.parquet", cj) if cj.exists() else None
    p_block = (root / "artifacts" / "x5" / "primary_block.txt").read_text().strip()
    r_block = (root / "artifacts" / "x6" / "primary_receipts_block.txt").read_text().strip()
    return Env(store, cfg, B.LSPEC, p_block, r_block, cat, sets, meta), X5_BLOCKS[p_block]


def split_key(k: str) -> tuple[str, str]:
    o, f = k.split("/")
    return o, f


# ------------------------------------------------------------------------------------------------ comparisons
def cmp_study(saved: dict, new: dict, tol: float) -> dict:
    sa, sb = saved["trials"], new["trials"]
    n = min(len(sa), len(sb))
    d_ap = [abs(sa[i]["ap"] - sb[i]["ap"]) for i in range(n)]
    return {"n_trials": [len(sa), len(sb)], "params_identical": [t["params"] for t in sa] == [t["params"] for t in sb], "best_rounds_identical": [t.get("best") for t in sa] == [t.get("best") for t in sb],
            "ap_identical": all(d == 0 for d in d_ap), "max_ap_abs_diff": max(d_ap, default=0.0), "best_trial": [saved["best_trial"], new["best_trial"]], "best_params_identical": saved["best_params"] == new["best_params"],
            "ok": bool(len(sa) == len(sb) and [t["params"] for t in sa] == [t["params"] for t in sb] and [t.get("best") for t in sa] == [t.get("best") for t in sb] and max(d_ap, default=0.0) <= tol
                       and saved["best_trial"] == new["best_trial"])}


def cmp_fit(root: Path, out: Path, oid: str, fs: str, seed: int, tol: float, exact: bool) -> dict:
    from csr.modules.adoption.experiments import x6

    sx = root / "artifacts" / "x6"
    r: dict = {"cell": f"{oid}/{fs}", "seed": seed}
    a, b = x6.model_path(sx, fs, oid, seed), x6.model_path(out, fs, oid, seed)
    r["booster_bytes_identical"] = a.read_bytes() == b.read_bytes()
    pa, pb = np.asarray(__import__("polars").read_parquet(x6.preds_path(sx, "val", fs, oid, seed))["logit"]), np.asarray(__import__("polars").read_parquet(x6.preds_path(out, "val", fs, oid, seed))["logit"])
    r["preds_identical"], r["max_abs_logit_diff"] = bool(len(pa) == len(pb) and np.array_equal(pa, pb)), float(np.max(np.abs(pa - pb))) if len(pa) == len(pb) else float("inf")
    r["pred_corr"] = float(np.corrcoef(pa, pb)[0, 1]) if len(pa) == len(pb) and np.std(pa) > 0 and np.std(pb) > 0 else float("nan")
    ra, rb = json.loads((sx / "runs" / f"{fs}_{oid}_s{seed}.json").read_text()), json.loads((out / "runs" / f"{fs}_{oid}_s{seed}.json").read_text())
    r["best_round"] = [ra["best_round"], rb["best_round"]]
    r["ap_val"] = [ra["ap_val"], rb["ap_val"]]
    r["inner_val_ap"] = [ra["inner_val_ap"], rb["inner_val_ap"]]
    r["fit_s"], r["refit_s"], r["score_s"] = [ra["fit_s"], rb["fit_s"]], [ra["refit_s"], rb["refit_s"]], [ra["score_s"], rb["score_s"]]
    r["ok"] = bool(ra["best_round"] == rb["best_round"] and r["max_abs_logit_diff"] <= tol and abs(ra["ap_val"] - rb["ap_val"]) <= tol and r["pred_corr"] >= 0.99999 and (not exact or (r["booster_bytes_identical"] and r["preds_identical"])))
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exec-root", type=Path, default=EXEC_DEFAULT)
    ap.add_argument("--out", type=Path, default=WORKTREE / "artifacts" / "perf_eq")
    ap.add_argument("--studies", default="A1/q2,B1/q2l", help="X6 studies to re-tune (outcome/feature set); '' = none")
    ap.add_argument("--fits", default="A1/q2,B1/q2l", help="cells to re-fit (outcome/feature set); '' = none")
    ap.add_argument("--seeds", default="17,23,42")
    ap.add_argument("--lattice", default="", help="outcome(s) of the lattice check, e.g. A1 or A1,B1 ('' = none; the parallel variant runs one worker per outcome; loads the 400-column top table)")
    ap.add_argument("--masks", default="0,5,31")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--workers", type=int, default=2, help="workers of the _par variant (2 to 4)")
    ap.add_argument("--max-trials", type=int, default=50)
    ap.add_argument("--tol", type=float, default=1e-9, help="largest AP / logit difference accepted for the tolerance-level variants (cache, chunk); the bit-identical ones must be 0")
    ap.add_argument("--force", action="store_true", help="run although the GPU is in use / another X6 process is running (wall times are then meaningless)")
    a = ap.parse_args()

    import csr

    assert Path(csr.__file__).resolve().is_relative_to(WORKTREE), f"csr is imported from {csr.__file__}, not from this worktree: run with PYTHONPATH=src"
    busy = gpu_busy_mib()
    if not a.force and (other_x6_running() or busy > 700):
        print(f"refused: the GPU holds {busy:.0f} MiB or an X6 process is running; wall times need an idle machine (--force to override)", file=sys.stderr)
        return 2
    from csr.modules.adoption import perf_xgb as PX
    from csr.modules.adoption.experiments import x6

    root = a.exec_root
    env, p_fs = make_env(root)
    studies = [split_key(k) for k in a.studies.split(",") if k]
    fits = [split_key(k) for k in a.fits.split(",") if k]
    seeds = tuple(int(s) for s in a.seeds.split(","))
    names = [v for v in a.variants.split(",") if v]
    x4p, x5p, saved_params = root / "artifacts" / "x4" / "params" / "xgb.json", root / "artifacts" / "x5" / "params" / "xgb_x5.json", root / "artifacts" / "x6" / "params" / "xgb_x6.json"
    saved = json.loads(saved_params.read_text())["studies"]
    report: dict = {"exec_root": str(root), "worktree": str(WORKTREE), "time": time.strftime("%F %T"), "gpu_busy_mib_at_start": busy, "variants": {}, "ok": True}
    a.out.mkdir(parents=True, exist_ok=True)
    for name in names:
        v = VARIANTS[name]
        workers = v["workers"] or a.workers
        os.environ["CSR_XGB_MARGIN"] = v["margin"] or "cache"
        out = a.out / name
        rv: dict = {"config": {**PX.config_summary(workers=workers, fast=v["fast"]), "variant": name}}
        LOG(f"=== variant {name}: fast={v['fast']} margin={v['margin']} workers={workers}")
        exact = name in BIT_IDENTICAL
        tol = 0.0 if exact else a.tol
        if studies:
            t0 = time.perf_counter()
            res = x6.tune_x6(env, studies, out / "params" / "xgb_x6.json", a.max_trials, 0.5, "S2", x4p, x5p, p_fs, 1e9, LOG, workers=workers, fast=v["fast"])
            wall = time.perf_counter() - t0
            cmp = {f"{o}/{f}": cmp_study(saved[f"{o}/{f}"], res["studies"][f"{o}/{f}"], tol) for o, f in studies}
            rv["tune"] = {"wall_s": round(wall, 1), "trial_time_sum": PX.summarize_studies(res["studies"]), "vs_saved_x6": cmp, "trial_wall_s_sum": round(sum(t["gpu_hours"] for s in res["studies"].values() for t in s["trials"]) * 3600, 1)}
            report["ok"] &= all(c["ok"] for c in cmp.values())
        if fits:
            t0 = time.perf_counter()
            f_outs, f_sets = tuple(dict.fromkeys(o for o, _ in fits)), tuple(dict.fromkeys(f for _, f in fits))
            assert sorted(fits) == sorted((o, f) for o in f_outs for f in f_sets), "--fits must be the full product outcomes x feature sets (one run_x6 call, so that the cells can run in parallel)"
            x6.run_x6(env, saved_params, out, outcomes=f_outs, fsets=f_sets, seeds=seeds, tier_train="S2", tier_eval="S3", log=LOG, workers=workers, fast=v["fast"])
            wall = time.perf_counter() - t0
            cmp = [cmp_fit(root, out, o, f, s, tol, exact) for o, f in fits for s in seeds]
            rv["fits"] = {"wall_s": round(wall, 1), "vs_saved_x6": cmp}
            report["ok"] &= all(c["ok"] for c in cmp)
        if a.lattice:
            masks = [int(m) for m in a.masks.split(",")]
            louts = tuple(o for o in a.lattice.split(",") if o)
            t0 = time.perf_counter()
            x6.run_lattice(env, saved_params, out, outcomes=louts, masks=masks, tier_train="S2", tier_eval="S3", log=LOG, workers=workers, fast=v["fast"])
            wall = time.perf_counter() - t0
            from csr.modules.adoption import x6_arms as A

            cmp = [cmp_fit(root, out, o, A.lattice_name(m), 17, tol, exact) for o in louts for m in masks]
            rv["lattice"] = {"wall_s": round(wall, 1), "vs_saved_x6": cmp}
            report["ok"] &= all(c["ok"] for c in cmp)
        report["variants"][name] = rv
        (a.out / "perf_equivalence_x6.json").write_text(json.dumps(report, indent=1, default=float))

    base = report["variants"].get("default")
    LOG("\n=== summary (wall seconds; speed-up against the default re-run; the first trial of every study includes the CUDA warm-up)")
    for name, rv in report["variants"].items():
        row = [f"{name:15s}"]
        for part in ("tune", "fits", "lattice"):
            if part in rv:
                w = rv[part]["wall_s"]
                sp = f" x{base[part]['wall_s'] / w:.2f}" if base and part in base and w > 0 else ""
                row.append(f"{part} {w:8.1f}s{sp}")
        if "tune" in rv:
            s = rv["tune"]["trial_time_sum"]
            row.append(f"trials: data {s['data_s']:.0f}s train {s['train_s']:.0f}s eval {s['eval_s']:.0f}s other {s['other_s']:.0f}s hits {s['n_dm_hits']}/{s['n_fits']}")
        LOG("  ".join(row))
    LOG(f"\nall must-hold checks passed: {report['ok']}   (details: {a.out / 'perf_equivalence_x6.json'})")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
