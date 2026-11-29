"""Global temporal split over prediction origins, with purging between splits."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta


def make_origins(start: datetime, end: datetime, step_days: int = 7) -> list[datetime]:
    """Origins from start to end inclusive, every step_days."""
    out, t = [], start
    while t <= end:
        out.append(t)
        t += timedelta(days=step_days)
    return out


@dataclass(frozen=True)
class TemporalSplit:
    train: list[datetime]
    val: list[datetime]
    test: list[datetime]
    horizon: timedelta
    # gap origins sit between val and test; never trained or tuned on in article 1.
    # They are scored and exported so article 2 can refit calibrators under label delay
    # (a refit for test origin t may only use origins <= t - H).
    gap: tuple[datetime, ...] = ()

    def __post_init__(self) -> None:
        for name, a, b in (("train", self.train, self.val), ("val", self.val, self.test)):
            if not a or not b:
                raise ValueError("every split needs at least one origin")
            # purging: the last label window of a split must end before the next split starts
            if max(a) + self.horizon > min(b):
                raise ValueError(
                    f"{name} label window ends {max(a) + self.horizon} after next split "
                    f"starts {min(b)}; move origins or shorten H"
                )

        for g in self.gap:
            if not (max(self.val) < g < max(self.test)) or g in self.test:
                raise ValueError(f"gap origin {g} must lie after val and before the last test origin")

    def split_of(self, origin: datetime) -> str:
        for name in ("train", "val", "gap", "test"):
            if origin in getattr(self, name):
                return name
        raise KeyError(origin)

    @property
    def all(self) -> list[datetime]:
        return sorted([*self.train, *self.val, *self.gap, *self.test])


# ---------------------------------------------------------------------------------------------
# Day-based calendar validator (plan section 4.4). Every (W, B, H, g) configuration goes through
# `validate_calendar`; a calendar with problems must not be run.
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class DayCalendar:
    """Origins are whole days; ``g`` (days) is the embargo, so the information cutoff is ``t - g``."""

    name: str
    train: tuple[int, ...]
    val: tuple[int, ...]
    test: tuple[int, ...]
    inner_train: tuple[int, ...] = ()
    inner_val: tuple[int, ...] = ()
    gap: tuple[int, ...] = ()
    W: int = 60
    B: int = 60
    H: int = 14
    g: float = 0.5
    conf_extra: int = 14  # confirmed labels look H + conf_extra days ahead (H_eff)
    val_confirmed: bool = False  # does PG4 / promotion on val use confirmed labels?
    t_start: int = 1082
    t_end: int = 1309  # exclusive

    @property
    def h_eff(self) -> int:
        return self.H + self.conf_extra

    @property
    def all(self) -> tuple[int, ...]:
        return tuple(sorted({*self.train, *self.val, *self.gap, *self.test}))


def purge_ok(prev: tuple[int, ...], nxt: tuple[int, ...], h: float, g: float) -> bool:
    """max(prev_origin + h) <= min(next_origin - g)."""
    return max(prev) + h <= min(nxt) - g


def validate_calendar(c: DayCalendar) -> list[str]:
    """Return the list of violated conditions (empty = valid)."""
    bad: list[str] = []
    for nm in ("train", "val", "test"):
        o = getattr(c, nm)
        if not o or list(o) != sorted(set(o)):
            bad.append(f"{nm}: origins must be non-empty, sorted and distinct")
    if bad:
        return bad
    # 1. complete history window; 2. burn-in feasible (someone can have first_ts < c - B)
    for o in c.all:
        if o - c.g - c.W < c.t_start:
            bad.append(f"origin {o}: history window starts before data ({o - c.g - c.W} < {c.t_start})")
        if o - c.g - c.B <= c.t_start:
            bad.append(f"origin {o}: burn-in infeasible (c - B = {o - c.g - c.B} <= {c.t_start})")
    # 3/5. labels available (right-censoring): strict labels for every scored origin
    for o in (*c.train, *c.val, *c.test):
        if o + c.H > c.t_end:
            bad.append(f"origin {o}: strict label censored ({o + c.H} > {c.t_end})")
    if c.val_confirmed:
        for o in c.val:
            if o + c.h_eff > c.t_end:
                bad.append(f"val origin {o}: confirmed label censored")
    # 4. purge at the three boundaries; confirmed labels on val extend the val -> test horizon
    if c.inner_train and c.inner_val:
        if not set(c.inner_train + c.inner_val) <= set(c.train):
            bad.append("inner-train/inner-val must be train origins")
        if not purge_ok(c.inner_train, c.inner_val, c.H, c.g):
            bad.append("purge: inner-train -> inner-val")
    if not purge_ok(c.train, c.val, c.H, c.g):
        bad.append("purge: train -> val")
    if not purge_ok(c.val, c.test, c.h_eff if c.val_confirmed else c.H, c.g):
        bad.append("purge: val -> test")
    for o in c.gap:
        if not (max(c.val) < o < min(c.test)):
            bad.append(f"gap origin {o} must lie between val and test")
    return bad


def assert_valid(c: DayCalendar) -> DayCalendar:
    bad = validate_calendar(c)
    if bad:
        raise ValueError(f"calendar {c.name!r} is invalid: " + "; ".join(bad))
    return c
