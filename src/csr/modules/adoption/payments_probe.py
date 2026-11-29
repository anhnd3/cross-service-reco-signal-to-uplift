"""G1a-P step 1: identity consistency between T-ECD Small and Full (plan section 10).

Overlap is not used as evidence. Two checks decide whether Small user ids and Full user ids mean
the same thing: attribute agreement on shared users, and event agreement on a shared day.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

DAY = 1082


def identity_consistency(small: Path, full: Path) -> dict:
    su = pl.read_parquet(small / "users.pq")
    fu = pl.read_parquet(full / "users.pq")
    both = su.join(fu, on="user_id", how="inner", suffix="_full")
    n = both.height
    attr = {
        "region": round(float((both["region"] == both["region_full"]).mean()), 6) if n else None,
        "socdem_cluster": round(float((both["socdem_cluster"] == both["socdem_cluster_full"]).mean()), 6) if n else None,
    }
    cols = ["user_id", "item_id", "action_type"]
    s = pl.read_parquet(small / "retail/events/01082.pq")
    f = pl.read_parquet(full / "retail/events/01082.pq")
    s_users = s["user_id"].unique()
    f_in_small_users = f.filter(pl.col("user_id").is_in(s_users.implode()))
    exact = s.join(f_in_small_users.select(s.columns), on=s.columns, how="anti").height  # all columns incl. timestamp
    # event-level match on (user, item, action, day): count-aware (multiset) containment
    sk = s.group_by(cols).agg(pl.len().alias("ns"))
    fk = f.group_by(cols).agg(pl.len().alias("nf"))
    j = sk.join(fk, on=cols, how="left").with_columns(pl.col("nf").fill_null(0))
    matched_rows = int(j.select(pl.min_horizontal("ns", "nf").sum()).item())
    return {
        "small_users": su.height, "full_users": fu.height, "shared_users": n,
        "shared_share_of_small": round(n / su.height, 4),
        "attr_agreement": attr,
        "retail_1082": {
            "small_rows": s.height, "full_rows": f.height, "small_users": s["user_id"].n_unique(),
            "small_users_in_full_events": int(s["user_id"].unique().is_in(f["user_id"].unique().implode()).sum()),
            "full_rows_of_small_users": f_in_small_users.height,
            "small_rows_matched_in_full": matched_rows,
            "match_share": round(matched_rows / s.height, 4),
            "distinct_key_match_share": round(float((j["nf"] > 0).mean()), 4),
            "small_rows_without_identical_full_row": exact,
        },
    }


def passes(res: dict) -> bool:
    a = res["attr_agreement"]
    return bool(a["region"] and a["region"] >= 0.99 and a["socdem_cluster"] >= 0.99
                and res["retail_1082"]["match_share"] >= 0.90)


def payments_probe(small: Path, full: Path, days: range = range(1082, 1089)) -> dict:
    """G1a-P step 2 on the 7-day Full payments probe, restricted to Small users.

    Only measurable things are reported: the probe has no train/val history, so prevalence on
    train + val and source-history coverage at the real origins cannot be computed from it.
    """
    su = pl.scan_parquet(small / "users.pq").select("user_id")
    per_day, parts = [], []
    for d in days:
        lf = pl.scan_parquet(full / f"payments/events/{d:05d}.pq")
        tot = lf.select(pl.len().alias("rows"), pl.col("user_id").n_unique().alias("users")).collect(engine="streaming").row(0)
        sm = (
            lf.join(su, on="user_id", how="semi")
            .group_by("user_id").agg(pl.len().alias("n"), (pl.col("price") < 0).sum().alias("neg"))
            .collect(engine="streaming")
        )
        per_day.append({"day": d, "full_rows": tot[0], "full_users": tot[1], "small_user_rows": int(sm["n"].sum()),
                        "small_users": sm.height, "neg_price_share": round(float(sm["neg"].sum() / sm["n"].sum()), 4)})
        parts.append(sm.select("user_id", pl.lit(d).alias("day"), "n"))
    allp = pl.concat(parts)
    first_day = allp.group_by("user_id").agg(pl.col("day").min().alias("first_day"))
    new_per_day = first_day.group_by("first_day").len().sort("first_day").rows()
    pay_users = first_day["user_id"]
    # Small-domain activity in the same days
    act = []
    for dom in ("retail", "marketplace", "offers"):
        fs = [small / dom / "events" / f"{d:05d}.pq" for d in days]
        act.append(pl.scan_parquet([str(f) for f in fs]).select("user_id").unique().with_columns(pl.lit(1).alias(dom)).collect(engine="streaming"))
    active = act[0].join(act[1], on="user_id", how="full", coalesce=True).join(act[2], on="user_id", how="full", coalesce=True).fill_null(0)
    both = active.filter(pl.col("user_id").is_in(pay_users.implode()))
    return {
        "days": [days.start, days.stop - 1], "per_day": per_day, "small_users_with_payment_in_probe": pay_users.len(),
        "share_of_small_users": round(pay_users.len() / pl.read_parquet(small / "users.pq").height, 4),
        "new_payment_users_by_first_day": new_per_day,
        "small_active_users_in_probe": active.height,
        "payment_users_active_in_small_domains": both.height,
        "share_of_payment_users_with_small_history": round(both.height / pay_users.len(), 4),
        "share_of_small_active_with_payment": round(both.height / active.height, 4),
        "payment_users_with_domain": {dom: int((both[dom] == 1).sum()) for dom in ("retail", "marketplace", "offers")},
    }
