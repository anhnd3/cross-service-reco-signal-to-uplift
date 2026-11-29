"""Article-1 export consumed by article 2 (contract checked by `csr decision check-inputs`).

artifacts/runs/<run_id>/preds.parquet   one row per (user, target, origin, model, seed):
    user_id i64, target str, origin datetime, split {val, gap, test}, model str, seed i32,
    logit f64 (LightGBM raw_score), label_strict i8, label_confirmed i8 (null if censored), neg_w f64 in (0, 1]
    + task, outcome_id, cohort, embargo_outcome, label_def_hash, retrospective, origin_day
artifacts/runs/<run_id>/value_ref.parquet   target, median_price_proxy, n_adopters, price_min, price_max, monetary
    median catalog price of the item of the first outcome event among adopters whose first outcome is in
    the train period and 30 days before the first val origin; null where the domain has no price (offers).
    Uses no val or test information. **T-ECD prices are anonymised** (retail range [-10, 5.6] with 99% negative values,
    marketplace [-10, 10]): they are an order-preserving score on an unknown transformed scale, not an amount of money,
    so ``monetary`` is always False and article 2 must not read the proxy as currency.

The real pipeline exports only the splits it was allowed to score: val before the pre-registration is
frozen; test and gap (``retrospective = true``) only at M3b.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from csr.core.time.windows import DAY_US
from csr.modules.adoption.config_a1 import A1Config
from csr.modules.adoption.sources.tecd import EPOCH
from csr.modules.adoption.store import Store

MODEL_NAME = {"q1_act": "lightgbm_act", "q2_act_tgt": "lightgbm_act_tgt", "q3_act_tgt_ntv": "lightgbm_act_tgt_ntv",
              "q4_act_tgt_srcvol": "lightgbm_act_tgt_srcvol", "q5_all_tab": "lightgbm", "q6_all_tab_trans": "lightgbm_trans"}


def model_name(arm: str, model: str = "lgbm") -> str:
    if model == "lgbm":
        return MODEL_NAME.get(arm, f"lightgbm_{arm}")
    return f"{model}_{arm}"


def make_preds(scored: pl.DataFrame, cfg: A1Config, arms: list[str], seed: int, neg_w: float, model: str = "lgbm") -> pl.DataFrame:
    parts = []
    for oid, od in cfg.outcomes.items():
        s = scored.filter(pl.col("outcome_id") == oid)
        if s.height == 0:
            continue
        h = cfg.label_hash(oid)
        for arm in arms:
            if f"s_{arm}" not in s.columns or s[f"s_{arm}"].null_count() == s.height:
                continue
            parts.append(s.select(
                pl.col("user_id").cast(pl.Int64),
                pl.col("outcome_id").alias("target"),
                (pl.lit(EPOCH) + pl.duration(days=pl.col("origin"))).dt.cast_time_unit("us").alias("origin"),
                pl.col("origin").cast(pl.Int32).alias("origin_day"),
                pl.col("split").cast(pl.Utf8),
                pl.lit(model_name(arm, model)).alias("model"),
                pl.lit(seed, dtype=pl.Int32).alias("seed"),
                pl.col(f"s_{arm}").cast(pl.Float64).alias("logit"),
                pl.col("y_strict").cast(pl.Int8).alias("label_strict"),
                pl.col("y_confirmed").cast(pl.Int8).alias("label_confirmed"),
                pl.lit(neg_w, dtype=pl.Float64).alias("neg_w"),
                pl.lit(od.task).alias("task"), pl.col("outcome_id"), pl.col("cohort"),
                pl.col("embargo_outcome").cast(pl.Int8),
                pl.lit(h).alias("label_def_hash"),
                (pl.col("split") == "gap").alias("retrospective"),
            ))
    return pl.concat(parts)


def value_ref(store: Store, cfg: A1Config, scope: str = "dev") -> pl.DataFrame:
    lo = min(cfg.cal.train) * DAY_US
    hi = (min(cfg.cal.val) - 30) * DAY_US
    fo = pl.read_parquet(store.index_dir / f"first_outcome_{scope}.parquet")
    rows = []
    for oid, od in cfg.outcomes.items():
        cat_path = store.catalog_dir / f"{od.domain}.pq"
        cat = pl.read_parquet(cat_path)
        price = cat.select("item_id", "price") if "price" in cat.columns else None
        pmin, pmax = (cat["price"].min(), cat["price"].max()) if price is not None else (None, None)
        a = fo.filter((pl.col("outcome_id") == oid) & (pl.col("first_ts") >= lo) & (pl.col("first_ts") < hi))
        med = None
        if price is not None and a.height:
            med = a.join(price, left_on="first_item_id", right_on="item_id", how="left")["price"].median()
        rows.append({"target": oid, "median_price_proxy": med, "n_adopters": a.height, "price_min": pmin, "price_max": pmax,
                     "monetary": False})
    return pl.DataFrame(rows, schema={"target": pl.Utf8, "median_price_proxy": pl.Float64, "n_adopters": pl.Int64,
                                      "price_min": pl.Float64, "price_max": pl.Float64, "monetary": pl.Boolean})


def write_export(run_dir: Path, preds: pl.DataFrame, vref: pl.DataFrame) -> None:
    preds.write_parquet(run_dir / "preds.parquet")
    vref.write_parquet(run_dir / "value_ref.parquet")

