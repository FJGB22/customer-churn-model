from datetime import date, timedelta

import pytest
from helpers import line, make_db

from src import dataset as ds


def test_snapshot_keeps_only_recently_active_customers():
    con = make_db(
        [
            line("1", "recent", "2011-08-01 10:00"),
            line("2", "dormant", "2010-12-01 10:00"),  # 274 days before the cutoff
            line("3", "x", "2011-12-09 10:00"),  # sets the end of the data
        ]
    )
    snap = ds.snapshot(con, date(2011, 9, 1))
    assert list(snap["customer_id"]) == ["recent"]
    assert snap["cutoff"].iloc[0].date() == date(2011, 9, 1)


def test_snapshot_refuses_a_window_past_the_data():
    con = make_db([line("1", "a", "2011-08-01 10:00"), line("2", "b", "2011-10-01 10:00")])
    with pytest.raises(ValueError, match="past the end"):
        ds.snapshot(con, date(2011, 9, 1))


def test_training_labels_end_before_the_evaluation_cutoff():
    cutoffs = ds.train_cutoffs_before(date(2011, 9, 1), date(2010, 12, 1))
    assert cutoffs[0] == date(2010, 12, 1)
    assert cutoffs[-1] == date(2011, 6, 1)
    assert all(c + timedelta(days=ds.HORIZON_DAYS) <= date(2011, 9, 1) for c in cutoffs)


def test_month_starts_cross_the_year():
    assert ds.month_starts(date(2010, 11, 1), date(2011, 2, 1)) == [
        date(2010, 11, 1),
        date(2010, 12, 1),
        date(2011, 1, 1),
        date(2011, 2, 1),
    ]
