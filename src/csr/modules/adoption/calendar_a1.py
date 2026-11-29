"""Calendar of the A1 main experiment (plan section 4.4). All times are in days since the
undisclosed T-ECD origin; an origin t is 00:00 of day d, the information cutoff is c = t - g.

The full calendar validator (history window, burn-in, censoring, purge for every config) lives in
``core/time/split.py`` (M1c). This module only holds the main calendar and a purge check that the
M1a profile asserts before it touches any outcome.
"""
from __future__ import annotations

from dataclasses import replace

from csr.core.time.split import DayCalendar, assert_valid, validate_calendar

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


def _range(a: int, b: int) -> tuple[int, ...]:
    return tuple(range(a, b + 1, 7))


# Calendars are validated by core.time.split.validate_calendar (see `check_all`).
# MAIN_V1 is the original section 4.4 calendar used in M1a; MAIN is the drift-aware calendar
# adopted at M1b (plan section 16, item 1): retail views grow ~2.4x from day ~1208.
MAIN_V1 = DayCalendar(
    name="main_v1", train=TRAIN, val=VAL, test=TEST, gap=GAP, inner_train=INNER_TRAIN, inner_val=INNER_VAL,
    val_confirmed=True,
)
MAIN = DayCalendar(
    name="main", train=_range(1150, 1220), val=(1235, 1242, 1249), test=TEST, gap=(1256,),
    # M2b amendment (plan 18.1): two inner-val origins make early stopping less noisy; 1192 + 14 = 1206 <= 1213 - 0.5
    inner_train=_range(1150, 1192), inner_val=(1213, 1220), val_confirmed=False,
)
SENSITIVITY = {
    "main_v1": MAIN_V1,
    "B30": replace(MAIN, name="B30", B=30),
    "B90": replace(MAIN, name="B90", B=90, train=_range(1178, 1220), inner_train=_range(1178, 1192)),
    "W90": replace(MAIN, name="W90", W=90, train=_range(1178, 1220), inner_train=_range(1178, 1192)),
    # H = 28: strict labels look 28 days ahead; val/test shift earlier so that purge holds
    "H28": DayCalendar(name="H28", train=_range(1150, 1192), val=(1221, 1228, 1235), test=(1264, 1271, 1278),
                       inner_train=_range(1150, 1157), inner_val=(1192,), H=28, conf_extra=0),
    # g = 48 h diagnostic embargo: val shrinks to two origins, test unchanged
    "g48": DayCalendar(name="g48", train=_range(1150, 1213), val=(1235, 1242), test=TEST, g=2.0,
                       inner_train=_range(1150, 1192), inner_val=(1213,)),
}


def check_all() -> dict[str, list[str]]:
    """Problems per calendar; empty lists mean every assertion holds."""
    return {c.name: validate_calendar(c) for c in (MAIN, *SENSITIVITY.values())}


def check_main_calendar() -> None:
    """The M1a calendar (main_v1) must stay valid; M1a reports were produced with it."""
    assert_valid(MAIN_V1)
