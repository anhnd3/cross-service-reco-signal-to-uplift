"""Leakage suite: must be green before any E1.x run (deep-dive doc, section 7.1 phase B)."""
from datetime import timedelta

import polars as pl
from polars.testing import assert_frame_equal

from csr.core.features.base import compute_blocks, history_slice
from csr.core.time.windows import Windows
from csr.modules.adoption.features.blocks import ActBlock, DomainBlock
from csr.modules.adoption.labels import LabelDef, build_samples
from csr.modules.adoption.synthetic import day

WIN = Windows()
LDEF = LabelDef(
    strict={"retail": ("order",), "marketplace": ("order",), "offers": ("transition",)},
    targets=("marketplace", "offers"),
)
ORIGINS = [day(120), day(150)]


def test_history_slice_respects_embargo(events):
    for t in ORIGINS:
        h = history_slice(events, t, WIN)
        assert h["ts"].max() <= t - WIN.g
        assert h["ts"].min() >= t - WIN.W


def test_canary_future_events_do_not_change_features(events):
    """For each origin t, inject a burst of events in (t - g, t + H]; its features must not move."""
    users = events["user_id"].unique().head(50)
    for t in ORIGINS:
        base = compute_blocks(events, [t], [ActBlock(), DomainBlock()], WIN)
        canary = []
        for off in (timedelta(minutes=1), timedelta(hours=11), timedelta(days=3), WIN.H):
            ts = t - WIN.g + off
            canary.append(pl.DataFrame({
                "user_id": users, "ts": pl.Series([ts] * len(users)).cast(pl.Datetime("ms", "UTC")),
                "domain": ["marketplace"] * len(users), "action": ["order"] * len(users),
                "value": pl.Series([999.0] * len(users), dtype=pl.Float32),
            }))
        poisoned = pl.concat([events, *canary]).sort(["user_id", "ts"])
        after = compute_blocks(poisoned, [t], [ActBlock(), DomainBlock()], WIN)
        key = ["user_id", "origin"]
        # float sums may differ in the last bits because group_by order is not fixed
        assert_frame_equal(base.sort(key), after.select(base.columns).sort(key), rel_tol=1e-9)


def test_canary_is_detected_when_embargo_is_broken(events):
    """Sanity check of the canary itself: with embargo 0 an event at t - 1min must leak in."""
    t = ORIGINS[0]
    no_gap = Windows(embargo_hours=0)
    u = int(events["user_id"][0])
    extra = pl.DataFrame({
        "user_id": [u], "ts": pl.Series([t - timedelta(minutes=1)]).cast(pl.Datetime("ms", "UTC")),
        "domain": ["marketplace"], "action": ["order"], "value": pl.Series([1.0], dtype=pl.Float32),
    })
    a = compute_blocks(events, [t], [ActBlock()], no_gap).filter(pl.col("user_id") == u)
    b = compute_blocks(pl.concat([events, extra]), [t], [ActBlock()], no_gap).filter(pl.col("user_id") == u)
    assert b["act__n_1d"][0] == a["act__n_1d"][0] + 1


def test_eligible_users_have_no_prior_positive(events):
    s = build_samples(events, ORIGINS, LDEF, WIN)
    for target in LDEF.targets:
        prior = (
            events.filter((pl.col("domain") == target)
                          & pl.col("action").is_in(list(LDEF.actions(target, "lenient"))))
            .group_by("user_id").agg(pl.col("ts").min().alias("first_pos"))
        )
        bad = (s.filter(pl.col("target") == target).join(prior, on="user_id")
               .filter(pl.col("first_pos") < pl.col("origin")))
        assert bad.height == 0


def test_non_adopters_are_kept(events):
    s = build_samples(events, ORIGINS, LDEF, WIN)
    assert s["y"].sum() > 0 and (s["y"] == 0).sum() > 0


def test_confirmed_is_subset_of_strict(events):
    key = ["user_id", "target", "origin"]
    strict = build_samples(events, ORIGINS, LDEF, WIN, label="strict").filter(pl.col("y") == 1)
    conf = build_samples(events, ORIGINS, LDEF, WIN, label="confirmed").filter(pl.col("y") == 1)
    assert conf.join(strict, on=key, how="anti").height == 0
