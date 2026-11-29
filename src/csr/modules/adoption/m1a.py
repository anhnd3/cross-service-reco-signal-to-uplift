"""M1a full profiling of T-ECD Small (plan section 15).

Three stages, each run as its own process so that peak RSS is measured per stage:

* ``integrity``  every file of all 227 days: schema signature, rows, users, timestamp/day check,
  sha256. Integrity only, no outcome is computed.
* ``build_halfday``  half-day aggregates (user, hd, domain, action, subdomain) for days < 1264.
  Days >= 1264 belong to the locked-test label window and are never read for outcomes.
* ``profile_m1a``  decision tables for G1a on the **train and val** origins of the main calendar
  (eligible population, positives, embargo outcomes, source history, A2 coverage, ...).

Time is kept as integer microseconds since the undisclosed origin; one half-day is 43.2e9 us, so
every window boundary of the plan (origin 00:00, g = 12 h, whole-day widths) is a bucket boundary.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import polars as pl

from csr.core.hashing import uhash_v1
from csr.modules.adoption import calendar_a1 as cal
from csr.modules.adoption.sources.tecd import day_files

DAY_US = 86_400_000_000
HD_US = DAY_US // 2
DOMAINS = ("retail", "marketplace", "offers", "reviews")
EVENT_DOMAINS = ("retail", "marketplace", "offers")  # the three domains with an action_type
TARGETS = {"A1": ("retail", "order"), "B1": ("marketplace", "clickout"), "B2": ("offers", "clickout")}
DEV_BUCKETS = 100


def md(df: pl.DataFrame) -> str:
    cols = df.columns
    rows = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    rows += ["| " + " | ".join("" if v is None else str(v) for v in r) + " |" for r in df.iter_rows()]
    return "\n".join(rows)


def discovery_files(root: Path, domain: str) -> list[Path]:
    """Daily files with day < 1264. Outcome profiling never reads anything later."""
    files = [f for f in day_files(root, domain) if int(f.stem) < cal.DISCOVERY_END]
    assert files and max(int(f.stem) for f in files) < cal.DISCOVERY_END
    return files


# ---------------------------------------------------------------- integrity (all days)
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def integrity(root: Path, out_parquet: Path, manifest: Path, dataset_sha: str) -> pl.DataFrame:
    """Per-file rows/users/timestamp check plus sha256 manifest of every parquet under ``root``."""
    rows = []
    for dom in DOMAINS:
        for f in day_files(root, dom):
            lf = pl.scan_parquet(f)
            schema = lf.collect_schema()
            sig = hashlib.md5(str(sorted((k, str(v)) for k, v in schema.items())).encode()).hexdigest()[:8]
            n, u, mn, mx = lf.select(
                pl.len(), pl.col("user_id").n_unique(), pl.col("timestamp").min().alias("mn"), pl.col("timestamp").max().alias("mx")
            ).collect().row(0)
            day = int(f.stem)
            rows.append({
                "domain": dom, "day": day, "rows": n, "users": u, "bytes": f.stat().st_size,
                "schema_sig": sig, "day_ok": mn.days == day and mx.days == day,
            })
    df = pl.DataFrame(rows)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_parquet)
    files = {str(p.relative_to(root)): {"bytes": p.stat().st_size, "sha256": _sha256(p)}
             for p in sorted(root.rglob("*.pq"))}
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(
        {"repo": "t-tech/T-ECD", "dataset_sha": dataset_sha, "path": "dataset/small", "files": files}, indent=1))
    return df


# ---------------------------------------------------------------- half-day aggregates
def build_halfday(root: Path, out: Path, uhash_lt: int = DEV_BUCKETS) -> int:
    """One parquet per (domain, day) with rows (user_id, hd, domain, action, subdomain, n, min_ts, max_ts).

    Resumable: existing files are kept. ``uhash_lt < 100`` keeps only users whose ``uhash_v1`` bucket
    is below it (S1 = 5).
    """
    written = 0
    for dom in DOMAINS:
        (out / dom).mkdir(parents=True, exist_ok=True)
        for f in discovery_files(root, dom):
            dst = out / dom / f"{int(f.stem):05d}.pq"
            if dst.exists():
                continue
            lf = pl.scan_parquet(f)
            names = lf.collect_schema().names()
            lf = lf.select(
                pl.col("user_id"),
                pl.col("timestamp").dt.total_microseconds().alias("ts"),
                (pl.col("action_type") if "action_type" in names else pl.lit("review")).alias("action"),
                (pl.col("subdomain") if "subdomain" in names else pl.lit("-")).alias("subdomain"),
            )
            if uhash_lt < DEV_BUCKETS:
                lf = lf.filter(uhash_v1(pl.col("user_id")) < uhash_lt)
            res = (
                lf.with_columns((pl.col("ts") // HD_US).alias("hd"))
                .group_by("user_id", "hd", "action", "subdomain")
                .agg(pl.len().cast(pl.UInt32).alias("n"), pl.col("ts").min().alias("min_ts"), pl.col("ts").max().alias("max_ts"))
                .with_columns(pl.lit(dom).alias("domain"))
                .collect(engine="streaming")
            )
            tmp = dst.with_suffix(".tmp")
            res.write_parquet(tmp, compression="zstd")
            tmp.rename(dst)
            written += 1
    return written


def scan_halfday(hd_dir: Path) -> pl.LazyFrame:
    return pl.scan_parquet(str(hd_dir / "*" / "*.pq"))


# ---------------------------------------------------------------- outcomes and per-origin tables
def load_outcomes(root: Path) -> dict[str, pl.DataFrame]:
    """Qualifying outcome events (days < 1264 only) per target: user_id, ts (us), day, item_id, subdomain."""
    out = {}
    for tid, (dom, action) in TARGETS.items():
        lf = pl.scan_parquet([str(f) for f in discovery_files(root, dom)])
        names = lf.collect_schema().names()
        out[tid] = (
            lf.filter(pl.col("action_type") == action)
            .select(
                "user_id",
                pl.col("timestamp").dt.total_microseconds().alias("ts"),
                pl.col("item_id"),
                (pl.col("subdomain") if "subdomain" in names else pl.lit("-")).alias("subdomain"),
            )
            .with_columns((pl.col("ts") // DAY_US).alias("day"))
            .collect(engine="streaming")
        )
        assert out[tid]["day"].max() < cal.DISCOVERY_END
    return out


def first_events(hd: pl.LazyFrame) -> pl.DataFrame:
    """First observed event per user over the three event domains (reviews excluded)."""
    return (
        hd.filter(pl.col("domain") != "reviews").group_by("user_id").agg(pl.col("min_ts").min().alias("first_ts"))
        .collect(engine="streaming")
    )


def user_window_table(hd: pl.LazyFrame, d: int) -> pl.DataFrame:
    """Per-user activity in the history window [c - W, c) of origin day d (half-day buckets)."""
    lo, hi, lo30 = 2 * (d - cal.W_DAYS) - 1, 2 * d - 1, 2 * d - 1 - 60
    ev = hd.filter((pl.col("hd") >= lo) & (pl.col("hd") < hi))
    n, dom, act, h = pl.col("n"), pl.col("domain"), pl.col("action"), pl.col("hd")
    base = (
        ev.filter(dom != "reviews")
        .group_by("user_id")
        .agg(
            n.sum().alias("n_w"),
            n.filter(h >= lo30).sum().alias("n_30"),
            *[n.filter(dom == x).sum().alias(f"n_{x}") for x in EVENT_DOMAINS],
            n.filter((dom == "retail") & (act == "added_to_cart") & (h >= lo30)).sum().alias("atc_30"),
            n.filter((dom == "retail") & (act == "click") & (h >= lo30)).sum().alias("clk_ret_30"),
            n.filter((dom == "marketplace") & (act == "click") & (h >= lo30)).sum().alias("clk_mkt_30"),
            n.filter((dom == "marketplace") & (act == "like") & (h >= lo30)).sum().alias("like_mkt_30"),
            n.filter((dom == "offers") & (act == "click") & (h >= lo30)).sum().alias("clk_off_30"),
            n.filter((dom == "offers") & (act == "like") & (h >= lo30)).sum().alias("like_off_30"),
            h.n_unique().alias("n_hd"),
        )
    )
    rev = ev.filter(dom == "reviews").group_by("user_id").agg(n.sum().alias("n_reviews"))
    return base.join(rev, on="user_id", how="left").with_columns(pl.col("n_reviews").fill_null(0)).collect(engine="streaming")


def _q(s: pl.Series, p: float) -> float | None:
    v = s.quantile(p)
    return None if v is None else round(float(v), 2)


def origin_stats(hd, first_ev, outcomes, firsts, d, split, prev_pos, conf_mode="days"):
    """Eligible population, positives, embargo outcomes etc. for every target at origin day d.

    ``conf_mode``: ``"days"`` = outcomes on >= 2 calendar days in [t, t + H_eff) (M1a);
    ``"24h"`` = a second outcome >= 24 h after the first one in [t, t + H_eff) (M1b). The confirmed
    count is ``None`` when the window would reach day 1264 (the locked-test label window).
    """
    t, c = d * DAY_US, d * DAY_US - DAY_US // 2
    burn = c - cal.B_DAYS * DAY_US
    base = user_window_table(hd, d).join(first_ev, on="user_id", how="inner")
    base = base.filter(pl.col("first_ts") < burn)  # burn-in; active is implied by the window table
    n_active_burn = base.height
    rows, pos_users = [], {}
    for tid, (dom, _) in TARGETS.items():
        x = base.join(firsts[tid], on="user_id", how="left").filter(
            pl.col("fo_ts").is_null() | (pl.col("fo_ts") >= c)  # no qualifying outcome before c
        )
        pos = (pl.col("fo_ts") >= t) & (pl.col("fo_ts") < t + cal.H_DAYS * DAY_US)
        emb = (pl.col("fo_ts") >= c) & (pl.col("fo_ts") < t)
        p = x.filter(pos)
        # confirmed: outcomes on >= 2 different days inside [t, t + H + 14d)
        oc = outcomes[tid].filter((pl.col("ts") >= t) & (pl.col("ts") < t + cal.H_EFF_DAYS * DAY_US))
        if d + cal.H_EFF_DAYS > cal.DISCOVERY_END:
            conf = None
        elif conf_mode == "24h":
            conf = (
                oc.join(p.select("user_id", "fo_ts"), on="user_id").filter(pl.col("ts") >= pl.col("fo_ts") + DAY_US)["user_id"].n_unique()
            )
        else:
            conf = (
                oc.join(p.select("user_id"), on="user_id", how="semi").group_by("user_id").agg(pl.col("day").n_unique().alias("nd"))
                .filter(pl.col("nd") >= 2).height
            )
        n_ev_rows = oc.join(p.select("user_id"), on="user_id", how="semi").filter(pl.col("ts") < t + cal.H_DAYS * DAY_US)
        pos_users[tid] = p["user_id"]
        prev = prev_pos.get(tid)
        repeated = int(p["user_id"].is_in(prev).sum()) if prev is not None else None
        srcs = [f"n_{s}" for s in EVENT_DOMAINS if s != dom]
        has_src = pl.any_horizontal(*[pl.col(s) > 0 for s in srcs])
        row = {
            "target": tid, "origin": d, "split": split, "active_burn_users": n_active_burn,
            "eligible": x.height, "pos": p.height, "prevalence": round(p.height / max(x.height, 1), 6),
            "embargo_outcome": int(x.filter(emb).height), "pos_confirmed": conf,
            "pos_outcome_rows": n_ev_rows.height, "pos_dist_outcome_events": n_ev_rows.select(["user_id", "ts"]).unique().height,
            "pos_repeated_from_prev": repeated,
            "src_any_pos": round(float(p.select(has_src.mean()).item() or 0), 4) if p.height else None,
            "src_any_elig": round(float(x.select(has_src.mean()).item() or 0), 4),
            "target_dom_pos": round(float(p.select((pl.col(f"n_{dom}") > 0).mean()).item() or 0), 4) if p.height else None,
            "naive_elig": round(float(x.select((pl.col(f"n_{dom}") == 0).mean()).item() or 0), 4),
            "naive_pos": round(float(p.select((pl.col(f"n_{dom}") == 0).mean()).item() or 0), 4) if p.height else None,
            "review_pos": round(float(p.select((pl.col("n_reviews") > 0).mean()).item() or 0), 4) if p.height else None,
            "n_w_p50_elig": _q(x["n_w"], 0.5), "n_w_p90_elig": _q(x["n_w"], 0.9),
            "hist_days_p50_elig": _q(((c - x["first_ts"]) / DAY_US), 0.5),
        }
        for s in EVENT_DOMAINS:
            if s != dom:
                row[f"has_{s}_pos"] = round(float(p.select((pl.col(f"n_{s}") > 0).mean()).item() or 0), 4) if p.height else None
                row[f"has_{s}_elig"] = round(float(x.select((pl.col(f"n_{s}") > 0).mean()).item() or 0), 4)
        if tid == "A1":
            row["atc30_elig"] = round(float(x.select((pl.col("atc_30") > 0).mean()).item() or 0), 4)
            row["atc30_pos"] = round(float(p.select((pl.col("atc_30") > 0).mean()).item() or 0), 4) if p.height else None
        rows.append(row)
    return rows, pos_users, base


def order_semantics(root: Path, orders: pl.DataFrame, sample_lt: int = 10) -> dict:
    """Retail ``order`` checks on days < 1264. Prior-event checks use a ``uhash_v1 < sample_lt`` user sample."""
    sub = orders.group_by("subdomain").agg(pl.len().alias("rows"), pl.col("user_id").n_unique().alias("users")).sort("rows", descending=True)
    per_user_day = orders.group_by("user_id", "day").agg(pl.len().alias("n"))
    groups = orders.select("user_id", "ts").unique().height
    dup = orders.height - orders.select("user_id", "ts", "item_id").unique().height
    s = orders.filter(uhash_v1(pl.col("user_id")) < sample_lt).with_row_index("oid")
    prev = (
        pl.scan_parquet([str(f) for f in discovery_files(root, "retail")])
        .filter(uhash_v1(pl.col("user_id")) < sample_lt)
        .filter(pl.col("action_type").is_in(["view", "click", "added_to_cart"]))
        .select("user_id", "item_id", "action_type", pl.col("timestamp").dt.total_microseconds().alias("pts"))
        .group_by("user_id", "item_id", "action_type").agg(pl.col("pts").min())
        .collect(engine="streaming")
    )
    j = s.join(prev, on=["user_id", "item_id"], how="inner").filter(pl.col("pts") < pl.col("ts"))
    share = {a: round(j.filter(pl.col("action_type") == a)["oid"].n_unique() / max(s.height, 1), 4) for a in ("added_to_cart", "click", "view")}
    share["any_prior"] = round(j["oid"].n_unique() / max(s.height, 1), 4)
    return {
        "subdomain": sub, "rows": orders.height, "users": orders["user_id"].n_unique(), "groups_user_ts": groups,
        "dup_user_ts_item": dup, "per_user_day_p50": _q(per_user_day["n"], 0.5), "per_user_day_p90": _q(per_user_day["n"], 0.9),
        "per_user_day_max": int(per_user_day["n"].max()), "sample_orders": s.height, "prior_share": share,
    }


def catalog_checks(root: Path) -> pl.DataFrame:
    """Item catalog cardinality and the unmatched rate of events against it (days < 1264)."""
    out = []
    for dom in EVENT_DOMAINS:
        items = pl.scan_parquet(root / dom / "items.pq")
        cols = items.collect_schema().names()
        sel = [c for c in ("item_id", "brand_id", "category", "subcategory", "price") if c in cols]
        it = items.select(sel).collect()
        ev = (
            pl.scan_parquet([str(f) for f in discovery_files(root, dom)]).group_by("item_id").agg(pl.len().alias("rows"))
            .collect(engine="streaming")
        )
        unmatched = ev.join(it.select("item_id"), on="item_id", how="anti")
        out.append({
            "domain": dom, "items_rows": it.height, "items_unique": it["item_id"].n_unique(),
            "brand_null": it["brand_id"].null_count() if "brand_id" in sel else None,
            "category_null": it["category"].null_count() if "category" in sel else None,
            "n_categories": it["category"].n_unique() if "category" in sel else None,
            "n_subcategories": it["subcategory"].n_unique() if "subcategory" in sel else None,
            "event_items": ev.height, "event_items_unmatched": unmatched.height,
            "event_rows_unmatched_share": round(unmatched["rows"].sum() / ev["rows"].sum(), 6),
        })
    return pl.DataFrame(out)


def a2_coverage(root: Path, orders: pl.DataFrame, bases: dict[int, pl.DataFrame]) -> dict:
    """A2: first order per category/brand inside the outcome windows of train + val origins."""
    items = pl.scan_parquet(root / "retail" / "items.pq").select("item_id", "brand_id", "category", "subcategory").collect()
    o = orders.join(items, on="item_id", how="left")
    matched = 1 - o["category"].null_count() / max(o.height, 1)
    res = {"orders_with_category": round(matched, 4)}
    for level in ("category", "subcategory", "brand_id"):
        fo = o.drop_nulls(level).group_by("user_id", level).agg(pl.col("ts").min().alias("fo_ts"))
        parts = []
        for d, base in bases.items():
            t = d * DAY_US
            e = fo.join(base.select("user_id"), on="user_id", how="semi").filter(
                (pl.col("fo_ts") >= t) & (pl.col("fo_ts") < t + cal.H_DAYS * DAY_US)
            ).with_columns(pl.lit(d).alias("origin"))
            parts.append(e)
        allp = pl.concat(parts)
        per = allp.group_by(level).agg(pl.len().alias("pos_rows"), pl.col("user_id").n_unique().alias("pos_users"))
        res[level] = {
            "n_values_with_pos": per.height,
            "n_ge_200_users": int((per["pos_users"] >= 200).sum()),
            "n_ge_100_users": int((per["pos_users"] >= 100).sum()),
            "top5": per.sort("pos_users", descending=True).head(5).rows(),
        }
    return res


def event_action_table(hd: pl.LazyFrame) -> pl.DataFrame:
    return (
        hd.group_by("domain", "subdomain", "action")
        .agg(pl.col("n").sum().alias("rows"), pl.col("user_id").n_unique().alias("users"))
        .collect(engine="streaming").sort("domain", "rows", descending=[False, True])
    )


def retail_drift(hd: pl.LazyFrame) -> pl.DataFrame:
    """Mean retail rows/day per action in 14-day blocks (days < 1264): a drift check for train vs val."""
    daily = (
        hd.filter(pl.col("domain") == "retail").with_columns((pl.col("hd") // 2).alias("day"))
        .group_by("day", "action").agg(pl.col("n").sum()).collect(engine="streaming")
        .pivot(on="action", index="day", values="n").fill_null(0)
    )
    cols = [c for c in daily.columns if c != "day"]
    return (
        daily.with_columns(((pl.col("day") - cal.T_START) // 14).alias("b"))
        .group_by("b").agg(pl.col("day").min().alias("from_day"), *[pl.col(c).mean().round(0) for c in cols]).sort("b").drop("b")
    )


def directed_overlap(hd: pl.LazyFrame) -> pl.DataFrame:
    """P(user in column domain | user in row domain), any action, days < 1264."""
    flags = (
        hd.group_by("user_id", "domain").agg(pl.lit(1).alias("x")).collect(engine="streaming")
        .pivot(on="domain", index="user_id", values="x").fill_null(0)
    )
    rows = []
    for a in DOMAINS:
        base = flags.filter(pl.col(a) == 1)
        row = {"from \\ to": a, "users": base.height}
        for b in DOMAINS:
            row[b] = round(float(base[b].mean()), 4)
        rows.append(row)
    return pl.DataFrame(rows)


# ---------------------------------------------------------------- the report
def _pooled(df: pl.DataFrame, col: str) -> float | None:
    """Positive-weighted pooled share of a per-origin share column."""
    tot = df["pos"].sum()
    return None if not tot else round(float((df[col].fill_null(0) * df["pos"]).sum() / tot), 4)


def gates(stats: pl.DataFrame) -> dict:
    """G1a on val (3 origins) for each target. Data-only: no power or CI here."""
    res = {}
    for tid in TARGETS:
        v = stats.filter((pl.col("target") == tid) & (pl.col("split") == "val"))
        tv = stats.filter((pl.col("target") == tid) & (pl.col("split").is_in(["train", "val"])))
        pos_val = v["pos"].to_list()
        res[tid] = {
            "val_pos_per_origin": pos_val,
            "val_prevalence": v["prevalence"].to_list(),
            "val_pos_rows_total": int(sum(pos_val)),
            "min_pos_per_origin_ge_300": min(pos_val) >= 300,
            "val_rows_ge_1000": sum(pos_val) >= 1000,
            "val_embargo_over_pos": [round(a / max(b, 1), 4) for a, b in zip(v["embargo_outcome"], v["pos"])],
            "val_src_history_pos_share": _pooled(v, "src_any_pos"),
            "trainval_src_history_pos_share": _pooled(tv, "src_any_pos"),
            "val_naive_pos_share": _pooled(v, "naive_pos"),
            "val_review_pos_share": _pooled(v, "review_pos"),
            "trainval_review_pos_share": _pooled(tv, "review_pos"),
        }
        for s_ in EVENT_DOMAINS:
            col = f"has_{s_}_pos"
            if col in v.columns and v[col].null_count() < v.height:
                res[tid][f"val_{col}"] = _pooled(v, col)
        res[tid]["src_history_ge_20pct"] = res[tid]["val_src_history_pos_share"] >= 0.20
        res[tid]["reviews_ge_5pct_of_pos"] = (res[tid]["trainval_review_pos_share"] or 0) >= 0.05
    return res


PROVENANCE = [
    "## Provenance of static metadata and dataset limits (dataset card, sha `79bcf78c...`)", "",
    "- `users.pq` carries `region` and `socdem_cluster` with no timestamp; the card calls them 'anonymized user attributes' and gives no snapshot date.",
    ("- Item catalogs list 'category information (if available)'; the card does not say whether the taxonomy is a static snapshot. Category/subcategory/brand_id of `items.pq` therefore have **uncertain availability**: "
    "per the plan they are kept out of the main F_src_semantic and tested as sensitivity (F_static)."),
    ("- Data collection: event chains were sampled from real logs, ids pseudonymized, then 'controlled perturbation' was applied: timestamp jitter, perturbation of numerical attributes, "
    "generalization of rare values, and a small amount of event deletion paired with synthetic event injection."),
    ("- The card asks for a minimum 12-hour gap between the last event used and the prediction timestamp (temporal noise); the plan's g = 12 h follows it. "
    "A 48 h embargo stays as a diagnostic."),
    "- Card-reported fidelity cost: Recall@200 drops 20-35% versus the original logs, with model ranking preserved. Conclusions are claims about T-ECD, not about the source ecosystem.", "",
]


def resources(rd: Path) -> pl.DataFrame:
    rows = []
    for f in sorted(rd.glob("*.time")):
        txt = f.read_text()
        wall = next((ln.split(": ", 1)[1] for ln in txt.splitlines() if "Elapsed (wall clock)" in ln), "")
        rss = next((int(ln.split(": ", 1)[1]) for ln in txt.splitlines() if "Maximum resident set size" in ln), 0)
        rows.append({"stage": f.stem, "wall": wall, "peak_rss_GB": round(rss / 1e6, 2)})
    return pl.DataFrame(rows)


def profile_m1a(root: Path, hd_dir: Path, out_md: Path, out_json: Path, integrity_pq: Path | None = None) -> dict:
    cal.check_main_calendar()
    hd = scan_halfday(hd_dir)
    first_ev = first_events(hd)
    outcomes = load_outcomes(root)
    firsts = {k: v.group_by("user_id").agg(pl.col("ts").min().alias("fo_ts")) for k, v in outcomes.items()}

    stats_rows, bases, pos_sets = [], {}, {}
    prev_by_target: dict[int, dict] = {}
    for split, origins in (("train", cal.TRAIN), ("val", cal.VAL)):
        for d in origins:
            rows, pu, base = origin_stats(hd, first_ev, outcomes, firsts, d, split, prev_by_target.get(d - 7, {}))
            prev_by_target[d] = pu
            stats_rows += rows
            pos_sets[d] = pu
            bases[d] = base.select("user_id")
    stats = pl.DataFrame(stats_rows, infer_schema_length=None)
    stats.write_parquet(hd_dir.parent / "origin_stats.parquet")
    gate = gates(stats)

    # unique positive users across origins, per target and split
    uniq = []
    for tid in TARGETS:
        for split, origins in (("train", cal.TRAIN), ("val", cal.VAL), ("train+val", cal.TRAIN + cal.VAL)):
            ids = pl.concat([pos_sets[d][tid] for d in origins])
            uniq.append({"target": tid, "split": split, "positive_rows": ids.len(), "unique_positive_users": ids.n_unique(),
                         "repeat_rate": round(1 - ids.n_unique() / max(ids.len(), 1), 4)})
    uniq_df = pl.DataFrame(uniq)

    last_train = stats.filter((pl.col("target") == "A1") & (pl.col("origin") == cal.TRAIN[-1]))["eligible"].item()
    pop = stats.filter(pl.col("target") == "A1").select(
        "origin", "split", "active_burn_users", "eligible",
        (pl.col("eligible") / last_train).round(3).alias("share_of_last_train"),
    )
    sem = order_semantics(root, outcomes["A1"])
    cat = catalog_checks(root)
    a2 = a2_coverage(root, outcomes["A1"], {d: bases[d] for d in cal.TRAIN + cal.VAL})
    acts = event_action_table(hd)
    ovl = directed_overlap(hd)

    res = {"gates": gate, "order_semantics": {k: v for k, v in sem.items() if k != "subdomain"}, "a2": a2,
           "unique": uniq, "calendar": {"train": cal.TRAIN, "val": cal.VAL, "test": cal.TEST}}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1, default=str))

    intro = (
        f"Outcome tables use days < {cal.DISCOVERY_END} only; origins are the train and val origins of the main calendar "
        f"(W={cal.W_DAYS}, B={cal.B_DAYS}, H={cal.H_DAYS}, g=12h). Reviews are excluded from `first_ts` and from `active`."
    )
    sec = ["# T-ECD Small: M1a profile (train + val only)", "", intro, ""]
    sec += ["## G1a (data only)", "", "```json", json.dumps(gate, indent=1), "```", ""]
    sec += ["## Eligible population per origin (A1) and burn-in", "", md(pop), ""]
    sec += ["## Per origin x target", "", md(stats), ""]
    sec += ["## Unique positive users and repeated positives", "", md(uniq_df), ""]
    sec += ["## Retail `order` semantics", "", md(sem["subdomain"]), "",
            "```json", json.dumps({k: v for k, v in sem.items() if k != "subdomain"}, indent=1), "```", ""]
    sec += ["## A2 coverage (first order per category / subcategory / brand, train + val)", "", "```json", json.dumps(a2, indent=1, default=str), "```", ""]
    sec += ["## Catalog join", "", md(cat), ""]
    sec += ["## action x domain x subdomain (days < 1264)", "", md(acts), ""]
    sec += ["## Retail drift: mean rows/day per action, 14-day blocks (days < 1264)", "", md(retail_drift(hd)), ""]
    sec += ["## Directed overlap P(column | row), days < 1264", "", md(ovl), ""]
    if integrity_pq and integrity_pq.exists():
        it = pl.read_parquet(integrity_pq)
        per = it.group_by("domain").agg(
            pl.len().alias("files"), pl.col("rows").sum().alias("rows"), (pl.col("bytes").sum() / 1e9).round(2).alias("GB"),
            pl.col("users").mean().round(0).alias("users/day"), pl.col("schema_sig").n_unique().alias("schemas"),
            pl.col("day_ok").all().alias("day_ok"), pl.col("day").min().alias("d_min"), pl.col("day").max().alias("d_max"),
        ).sort("domain")
        sec += ["## Integrity, all 227 days", "", md(per), ""]
        growth = (
            it.with_columns(((pl.col("day") - cal.T_START) // 30).alias("block"))
            .group_by("domain", "block")
            .agg(pl.col("day").min().alias("from_day"), pl.col("rows").mean().round(0).alias("rows/day"),
                 pl.col("users").mean().round(0).alias("users/day"))
            .sort("domain", "block").drop("block")
        )
        sec += ["## Volume per 30-day block (all days, integrity only)", "", md(growth), ""]
    sec += PROVENANCE
    for name, label in (("tecd_payments_probe.json", "G1a-P: Small vs Full identity and 7-day payments probe"),):
        pj = out_md.parent / name
        if pj.exists():
            sec += [f"## {label}", "", "```json", pj.read_text(), "```", ""]
    rd = hd_dir.parents[3] / "artifacts" / "m1a" if hd_dir.parts[-3:-1] == ("interim", "m1a") else None
    if rd is not None and rd.exists():
        sec += ["## Resources per stage (`/usr/bin/time -v`, whole process)", "", md(resources(rd)), ""]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(sec))
    return res
