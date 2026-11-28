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
