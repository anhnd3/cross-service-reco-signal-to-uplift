"""Window parameters of one sample: history W, burn-in B, horizon H, embargo g."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta


@dataclass(frozen=True)
class Windows:
    W_days: int = 90
    B_days: int = 60
    H_days: int = 14
    embargo_hours: int = 12
    confirm_extra_days: int = 14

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
