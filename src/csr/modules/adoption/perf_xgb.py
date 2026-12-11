"""Opt-in speed-ups of the XGBoost-GPU tuning and fitting code (no torch, no xgboost import at module level).

Everything here is OFF by default: with no flag set the code in ``experiments/x4.py`` and ``experiments/x6.py`` runs exactly as before. Switches (a function argument wins over the
environment variable of the same meaning):

``CSR_XGB_FAST=1`` / ``fast=True``
    The fast fit path of ``x4.xgb_fit_es``: (1) the train and inner-val ``QuantileDMatrix`` are built once per (data, ``max_bin``) and reused by the trials of a study (``DMCache``);
    (2) the inner-val margins of the checkpoints are not recomputed from tree 0 (``MarginTracker``); (3) per-trial timing (data build / train / eval) is recorded; (4) the lattice slices the
    columns of the matrices it already holds once per subset (``x6.fit_arm``).
``CSR_XGB_MARGIN=cache|chunk|full``  (default ``cache``; only read by the fast path)
    ``full``  = the old call ``predict(iteration_range=(0, n))`` (bit-identical to the default path, still O(n^2) trees over a fit);
    ``cache`` = the Booster is created with the inner-val DMatrix in its cache list and the whole model is predicted: XGBoost adds only the new trees to its prediction cache;
    ``chunk`` = the margins of the trees ``(n-check, n)`` are predicted and added in float64 after subtracting the base margin (independent of XGBoost internals; tolerance-level equal).
``CSR_XGB_WORKERS=N``  (default 1 = sequential, at most 3)
    ``perf_sched.run_jobs``: independent studies / final fits / lattice outcomes run in N worker processes (see ``perf_sched``).
``CSR_XGB_NTHREAD=k``  (default 6)
    CPU threads of one XGBoost process (the scheduler sets it to ``6 // N`` in the workers).
``CSR_XGB_DMCACHE=m``  (default 2)
    Maximum number of cached (train, inner-val) DMatrix pairs (one per ``max_bin`` value of the search space).
``CSR_XGB_TIMING=1``
    Record the per-trial timing without the other speed-ups (the fast path always records it).
"""

from __future__ import annotations

import gc
import os
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable
from contextlib import contextmanager

import numpy as np

ENV_FAST, ENV_MARGIN, ENV_WORKERS, ENV_NTHREAD, ENV_DMCACHE, ENV_TIMING = "CSR_XGB_FAST", "CSR_XGB_MARGIN", "CSR_XGB_WORKERS", "CSR_XGB_NTHREAD", "CSR_XGB_DMCACHE", "CSR_XGB_TIMING"
MARGIN_MODES = ("cache", "chunk", "full")
DEFAULT_NTHREAD = 6
MAX_WORKERS = 3


def _truthy(v) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def fast_enabled(fast: bool | None = None) -> bool:
    return _truthy(os.environ.get(ENV_FAST, "0")) if fast is None else bool(fast)


def timing_enabled() -> bool:
    return fast_enabled() or _truthy(os.environ.get(ENV_TIMING, "0"))


def margin_mode(mode: str | None = None) -> str:
    m = (mode or os.environ.get(ENV_MARGIN) or "cache").strip().lower()
    if m not in MARGIN_MODES:
        raise ValueError(f"{ENV_MARGIN} must be one of {MARGIN_MODES}, not {m!r}")
    return m


def nthread() -> int:
    return max(1, int(os.environ.get(ENV_NTHREAD, DEFAULT_NTHREAD)))


def n_workers(workers: int | None = None) -> int:
    w = int(workers) if workers else int(os.environ.get(ENV_WORKERS, "1") or 1)
    return max(1, min(w, MAX_WORKERS))


def config_summary(workers: int | None = None, fast: bool | None = None) -> dict:
    """What is switched on (written to the stage JSON next to the timings)."""
    f = fast_enabled(fast)
    return {"fast": f, "margin_mode": margin_mode() if f else "full (default path)", "workers": n_workers(workers), "nthread": nthread(), "dm_cache_max": int(os.environ.get(ENV_DMCACHE, "2")) if f else 0}


# ------------------------------------------------------------------------------------------------ timing
class Timer:
    """Named wall-time spans of one fit (seconds, accumulated)."""

    def __init__(self):
        self.t: dict[str, float] = {}

    @contextmanager
    def span(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.t[name] = self.t.get(name, 0.0) + time.perf_counter() - t0

    def as_dict(self, **extra) -> dict:
        return {**{k: round(v, 4) for k, v in self.t.items()}, **extra}


TIMING_KEYS = ("data_s", "train_s", "eval_s", "total_s")


def summarize(timings: Iterable[dict | None]) -> dict:
    """Sum of the per-fit timing dicts (``data_s``, ``train_s``, ``eval_s``, ``total_s``; ``other_s`` = total - the three spans) and the number of fits and DMatrix cache hits."""
    ts = [t for t in timings if t]
    out = {k: round(sum(float(t.get(k, 0.0)) for t in ts), 3) for k in TIMING_KEYS}
    out["other_s"] = round(out["total_s"] - out["data_s"] - out["train_s"] - out["eval_s"], 3)
    out["n_fits"] = len(ts)
    out["n_dm_hits"] = int(sum(bool(t.get("dm_hit", False)) for t in ts))
    out["n_checks"] = int(sum(int(t.get("n_checks", 0)) for t in ts))
    return out


def summarize_studies(studies: dict, keys: Iterable[str] | None = None) -> dict:
    """``summarize`` over the trials of tuning studies (``studies[key]["trials"][i]["timing"]``); studies without timing are ignored."""
    ks = list(studies) if keys is None else [k for k in keys if k in studies]
    return summarize(tr.get("timing") for k in ks for tr in studies[k].get("trials", []))


# ------------------------------------------------------------------------------------------------ DMatrix cache
class DMCache:
    """Bounded LRU cache of (train DMatrix, inner-val DMatrix) pairs, used by the trials of ONE study and freed when the study ends (``close``, or the owner is garbage collected).

    The key must identify the data exactly (the cache never looks at the arrays): the callers key on (data object, row selection, ``max_bin``, ranking groups). ``max_entries`` bounds
    the memory: the least recently used pair is dropped (and ``gc`` run, so the GPU pages are released) BEFORE a new pair is built, so at most ``max_entries`` pairs are alive.
    """

    def __init__(self, max_entries: int | None = None):
        self.max_entries = max(1, int(os.environ.get(ENV_DMCACHE, "2")) if max_entries is None else int(max_entries))
        self._d: OrderedDict = OrderedDict()
        self.hits = self.misses = self.evictions = 0

    def __len__(self) -> int:
        return len(self._d)

    def get(self, key, build: Callable[[], object]):
        """(value, hit). ``build()`` runs only on a miss."""
        if key in self._d:
            self._d.move_to_end(key)
            self.hits += 1
            return self._d[key], True
        self.misses += 1
        dropped = False
        while len(self._d) >= self.max_entries:
            self._d.popitem(last=False)
            self.evictions += 1
            dropped = True
        if dropped:
            gc.collect()
        val = build()
        self._d[key] = val
        return val, False

    def clear(self) -> None:
        if self._d:
            self._d.clear()
            gc.collect()

    close = clear

    def stats(self) -> dict:
        return {"entries": len(self._d), "hits": self.hits, "misses": self.misses, "evictions": self.evictions, "max_entries": self.max_entries}


# ------------------------------------------------------------------------------------------------ inner-val margins
class MarginTracker:
    """Margins of the inner-val rows after ``n`` rounds for n = check, 2 check, ... (``margin(n)`` is called with growing n).

    ``full``  : ``predict(dva, output_margin=True, iteration_range=(0, n))`` (the old code; bit-identical to it).
    ``cache`` : ``predict(dva, output_margin=True)`` on a Booster whose cache list contains ``dva``: XGBoost keeps the prediction of ``dva`` and adds only the trees grown since the last
                call. Same trees, same order; the float32 accumulator is continued instead of re-summed, so it may differ from ``full`` in the last bit (association of the float32 sum).
    ``chunk`` : ``predict(dva, output_margin=True, iteration_range=(n - check, n))`` of the new trees only, summed in float64 after removing the base margin that every call adds.
                The base margin is estimated once from three 1- and 2-tree predictions (b = p(0,1) + p(1,2) - p(0,2), median over the rows); needs ``check >= 2``.
                Tolerance-level equal (float32 rounding of each chunk, about 1e-7 relative).
    """

    def __init__(self, bst, dva, mode: str, check: int):
        self.bst, self.dva, self.check = bst, dva, int(check)
        self.mode = margin_mode(mode)
        if self.mode == "chunk" and self.check < 2:
            self.mode = "cache"
        self._acc: np.ndarray | None = None
        self._base = 0.0
        self._n = 0

    def _pred(self, rng: tuple[int, int]) -> np.ndarray:
        return self.bst.predict(self.dva, output_margin=True, iteration_range=rng)

    def margin(self, n: int) -> np.ndarray:
        if self.mode == "full":
            return self._pred((0, n))
        if self.mode == "cache":
            return self.bst.predict(self.dva, output_margin=True)
        # chunk
        if self._acc is None:
            p01, p12, p02 = (self._pred(r).astype(np.float64) for r in ((0, 1), (1, 2), (0, 2)))
            self._base = float(np.median(p01 + p12 - p02))
            self._acc, self._n = np.full(len(p01), self._base, dtype=np.float64), 0
        assert n == self._n + self.check, f"chunk margins need consecutive checkpoints (got n={n} after {self._n})"
        self._acc += self._pred((self._n, n)).astype(np.float64) - self._base
        self._n = n
        return self._acc.copy()
