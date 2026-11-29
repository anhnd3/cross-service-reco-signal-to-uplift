"""Calendar of the A1 main experiment (plan section 4.4). All times are in days since the
undisclosed T-ECD origin; an origin t is 00:00 of day d, the information cutoff is c = t - g.

The full calendar validator (history window, burn-in, censoring, purge for every config) lives in
``core/time/split.py`` (M1c). This module only holds the main calendar and a purge check that the
M1a profile asserts before it touches any outcome.
"""
from __future__ import annotations

T_START = 1082
T_END = 1309  # exclusive: the last data day is 1308
DISCOVERY_END = 1264  # first day of the locked-test label window; outcome profiling stops before it

W_DAYS, B_DAYS, H_DAYS, H_EFF_DAYS = 60, 60, 14, 28
G_DAYS = 0.5  # 12 h embargo

TRAIN = tuple(range(1143, 1207, 7))  # 1143 ... 1206
INNER_TRAIN = tuple(o for o in TRAIN if o <= 1185)
INNER_VAL = (1206,)
VAL = (1221, 1228, 1235)
GAP = (1242, 1249, 1256)  # not used in Article 1; export deferred
TEST = (1264, 1271, 1278, 1285, 1292)


def purge_ok(prev: tuple[int, ...], nxt: tuple[int, ...], h_eff: int, g: float = G_DAYS) -> bool:
    """max(prev_origin + H_eff) <= min(next_origin - g)."""
    return max(prev) + h_eff <= min(nxt) - g


def check_main_calendar() -> None:
    """Raise if the main calendar breaks the plan's conditions."""
    for o in TRAIN:  # complete history window: c - W >= T_START
        assert o - G_DAYS - W_DAYS >= T_START, f"origin {o}: incomplete history window"
    assert purge_ok(INNER_TRAIN, INNER_VAL, H_DAYS), "inner-train -> inner-val"
    assert purge_ok(TRAIN, VAL, H_DAYS), "train -> val (strict labels)"
    assert purge_ok(VAL, TEST, H_EFF_DAYS), "val -> test (confirmed labels, H_eff = 28)"
    assert max(TEST) + H_DAYS <= T_END, "strict test labels are censored"
    assert max(VAL) + H_EFF_DAYS <= DISCOVERY_END, "val labels reach into the locked-test window"
