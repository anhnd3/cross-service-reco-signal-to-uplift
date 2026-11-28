from datetime import UTC, datetime, timedelta

import pytest

from csr.core.time.split import TemporalSplit, make_origins

D = lambda d: datetime(2025, 1, 1, tzinfo=UTC) + timedelta(days=d)


def test_make_origins_step():
    assert make_origins(D(0), D(14), 7) == [D(0), D(7), D(14)]


def test_purge_ok_when_label_window_ends_at_next_origin():
    TemporalSplit([D(90), D(140)], [D(154)], [D(182)], timedelta(days=14))


def test_purge_violation_raises():
    with pytest.raises(ValueError, match="label window"):
        TemporalSplit([D(90), D(147)], [D(154)], [D(182)], timedelta(days=14))
