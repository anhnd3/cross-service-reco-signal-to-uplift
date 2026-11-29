"""Window parameters of one sample: history W, burn-in B, horizon H, embargo g (plan section 4.1).

All windows are half-open. For the origin t (00:00 of day d) the information cutoff is ``c = t - g``;
history is ``[c - W, c)``, the embargo interval ``[c, t)`` and the outcome window ``[t, t + H)``.

Two time axes exist:

* ``datetime`` (legacy synthetic frames, sequence builder): ``history_bounds`` / ``history_slice``.
* integer microseconds since the undisclosed T-ECD origin (the real pipeline): ``*_us`` helpers.
  One half-day bucket is ``HD_US``; with an origin at 00:00, g a multiple of 12 h and whole-day
  widths, **both** bounds of every window ``[c - k, c)`` are bucket boundaries (``hd_bounds``).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

DAY_US = 86_400_000_000
HD_US = DAY_US // 2
HOUR_US = 3_600_000_000


@dataclass(frozen=True)
class Windows:
    W_days: int = 60
    B_days: int = 60
    H_days: int = 14
    embargo_hours: int = 12
    confirm_extra_days: int = 14
    confirm_gap_hours: int = 24  # `confirmed`: a second outcome at least this long after the first
    feature_days: tuple[int, ...] = (1, 7, 30, 60)

    def __post_init__(self) -> None:
        if max(self.feature_days) > self.W_days:
            raise ValueError("feature windows must fit inside W")
        if self.embargo_hours % 12:
            raise ValueError("embargo must be a multiple of 12 h so that cutoffs sit on half-day buckets")

    # ---- datetime axis (legacy frames)
    @property
    def W(self) -> timedelta:
        return timedelta(days=self.W_days)

    @property
    def B(self) -> timedelta:
        return timedelta(days=self.B_days)

    @property
    def H(self) -> timedelta:
        return timedelta(days=self.H_days)

    @property
    def g(self) -> timedelta:
        return timedelta(hours=self.embargo_hours)

    @property
    def confirm(self) -> timedelta:
        return timedelta(days=self.H_days + self.confirm_extra_days)

    # ---- integer-microsecond axis
    @property
    def g_us(self) -> int:
        return self.embargo_hours * HOUR_US

    @property
    def h_eff_days(self) -> int:
        return self.H_days + self.confirm_extra_days

    def origin_us(self, day: int) -> int:
        return day * DAY_US

    def cutoff_us(self, day: int) -> int:
        """Information cutoff c = t - g."""
        return day * DAY_US - self.g_us

    def history_us(self, day: int, k_days: int | None = None) -> tuple[int, int]:
        """Half-open ``[c - k, c)`` in microseconds (k defaults to W)."""
        c = self.cutoff_us(day)
        return c - (self.W_days if k_days is None else k_days) * DAY_US, c

    def hd_bounds(self, day: int, k_days: int | None = None) -> tuple[int, int]:
        """Half-open bucket range ``[lo, hi)`` that tiles exactly ``[c - k, c)``."""
        lo, hi = self.history_us(day, k_days)
        assert lo % HD_US == 0 and hi % HD_US == 0, "window bound is not on a half-day boundary"
        return lo // HD_US, hi // HD_US

    def burn_in_us(self, day: int) -> int:
        """Eligibility needs ``first_ts < c - B``."""
        return self.cutoff_us(day) - self.B_days * DAY_US
