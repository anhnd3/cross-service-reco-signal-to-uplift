"""Calendar validator (plan section 4.4): the adopted calendars pass, and each rule can fail."""
from dataclasses import replace

import pytest

from csr.core.time.split import DayCalendar, assert_valid, validate_calendar
from csr.modules.adoption import calendar_a1 as cal


def test_all_named_calendars_are_valid():
    assert not any(cal.check_all().values())


def test_main_calendar_matches_plan_section_16():
    m = cal.MAIN
    assert m.train == tuple(range(1150, 1221, 7)) and m.val == (1235, 1242, 1249) and m.gap == (1256,)
    assert m.test == (1264, 1271, 1278, 1285, 1292)
    assert m.inner_val == (1213, 1220) and m.inner_train[-1] == 1192 and not m.val_confirmed


@pytest.mark.parametrize(
    ("change", "needle"),
    [
        ({"train": (1130, 1150)}, "history window"),
        ({"W": 90}, "history window"),
        ({"val": (1230,)}, "purge: train -> val"),
        ({"test": (1260, 1271)}, "purge: val -> test"),
        ({"test": (1264, 1300)}, "censored"),
        ({"val_confirmed": True}, "purge: val -> test"),  # 1249 + 28 > 1263.5
        ({"inner_val": (1206,)}, "purge: inner-train -> inner-val"),
        ({"gap": (1300,)}, "gap origin"),
    ],
)
def test_each_rule_can_fail(change, needle):
    bad = validate_calendar(replace(cal.MAIN, **change))
    assert any(needle in b for b in bad), bad


def test_assert_valid_raises_and_returns():
    with pytest.raises(ValueError, match="invalid"):
        assert_valid(replace(cal.MAIN, val=(1230,)))
    assert assert_valid(cal.MAIN) is cal.MAIN
    assert isinstance(cal.MAIN, DayCalendar)
