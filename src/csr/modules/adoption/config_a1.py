"""Typed view of the resolved A1 experiment config (configs/experiments/a1/*.yaml)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from csr.core.config import config_hash, load_config
from csr.core.time.split import DayCalendar, assert_valid
from csr.core.time.windows import Windows
from csr.modules.adoption import calendar_a1 as cal_a1
from csr.modules.adoption.labels import OutcomeDef, label_def_hash
from csr.modules.adoption.vocab import TECD, Vocab


@dataclass(frozen=True)
class A1Config:
    raw: dict
    win: Windows
    cal: DayCalendar
    outcomes: dict[str, OutcomeDef]
    click_threshold: dict[str, int]
    vocab: Vocab = field(default=TECD)
    dev_end: int = cal_a1.DISCOVERY_END  # outcome events of days >= dev_end are the locked-test label window
    t_end: int = cal_a1.T_END

    @property
    def seeds(self) -> list[int]:
        return list(self.raw.get("eval", {}).get("seeds", [17]))

    @property
    def hash(self) -> str:
        return config_hash(self.raw)

    def label_hash(self, oid: str) -> str:
        return label_def_hash(self.outcomes[oid], self.win, self.click_threshold, self.cal.name)

    def scope_end(self, scope: str) -> int:
        return {"dev": self.dev_end, "full": self.t_end}[scope]

    def split_of(self, day: int) -> str:
        for name in ("train", "val", "gap", "test"):
            if day in getattr(self.cal, name):
                return name
        raise KeyError(day)


def a1_config(path: Path) -> A1Config:
    raw = load_config(path)
    w = raw["windows"]
    win = Windows(W_days=w["W_days"], B_days=w["B_days"], H_days=w["H_days"], embargo_hours=w["g_hours"],
                  confirm_extra_days=w["confirmed"]["horizon_days"] - w["H_days"])
    name = raw.get("calendar", "main")
    cals = {"main": cal_a1.MAIN, **cal_a1.SENSITIVITY}
    cal = assert_valid(cals[name])
    outcomes = {
        oid: OutcomeDef(id=oid, task=o["task"], domain=o["domain"], action=o["action"], role=o.get("role", ""),
                        name=o.get("name", ""), level=o.get("level"))
        for oid, o in raw["outcomes"].items() if o.get("status") != "deferred_until_after_primary"
    }
    return A1Config(raw, win, cal, outcomes, dict(raw["cohorts"]["click_threshold"]))
