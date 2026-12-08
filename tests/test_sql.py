import pytest
from helpers import features, labels, line, make_db

# Customer A: three orders before the 1 Sep 2011 cutoff, one after.
# Customer B: one order long ago, nothing after.
# Customer C: first order after the cutoff, so unknown at the cutoff.
# A guest line (no customer) and a cancellation by A complete the picture.
LINES = [
    line("500001", "A", "2010-10-15 10:00", quantity=2, price=5.0),  # 10.00, same window last year
    line("500002", "A", "2011-05-01 10:00", quantity=1, price=30.0),  # 30.00
    line("500002", "A", "2011-05-01 10:00", quantity=1, price=20.0, stock="10002"),  # same invoice
    line("500003", "A", "2011-08-22 09:00", quantity=4, price=5.0),  # 20.00, 10 days before cutoff
    line("C500004", "A", "2011-08-23 09:00", quantity=-1, price=5.0),  # cancellation
    line("500005", "A", "2011-10-01 12:00"),  # after the cutoff
    line("500006", "B", "2011-03-04 08:00", country="France"),
    line("500007", "C", "2011-09-15 08:00"),
    line("500008", None, "2011-08-01 08:00"),  # guest order
]
CUTOFF = "2011-09-01"


@pytest.fixture
def con():
    return make_db(LINES)


def test_only_customers_known_at_cutoff(con):
    assert set(features(con, CUTOFF)) == {"A", "B"}


def test_recency_tenure_and_orders(con):
    a = features(con, CUTOFF)["A"]
    assert a["recency_days"] == 10
    assert a["tenure_days"] == 321  # 15 Oct 2010 to 1 Sep 2011
    assert a["orders"] == 3  # invoices, not lines: 500002 has two lines


def test_money_features(con):
    a = features(con, CUTOFF)["A"]
    assert a["revenue"] == pytest.approx(80.0)
    assert a["avg_order_value"] == pytest.approx(26.67)  # 80 / 3, rounded to pennies
    assert a["revenue_last_90d"] == pytest.approx(20.0)


def test_window_counts(con):
    a = features(con, CUTOFF)["A"]
    assert a["orders_last_90d"] == 1  # 22 Aug
    assert a["orders_prev_90d"] == 1  # 1 May is 123 days before
    assert a["orders_same_window_last_year"] == 1  # 15 Oct 2010 is 321 days before


def test_cancellations_and_country(con):
    f = features(con, CUTOFF)
    assert f["A"]["cancelled_orders"] == 1
    assert f["A"]["is_uk"] == 1
    assert f["B"]["is_uk"] == 0


def test_distinct_products(con):
    assert features(con, CUTOFF)["A"]["distinct_products"] == 2


def test_no_leakage_from_after_the_cutoff():
    # Adding a big order after the cutoff must not change a single feature value.
    before = features(make_db(LINES), CUTOFF)
    later = [line("599999", "B", "2011-09-02 10:00", quantity=100, price=99.0)]
    after = features(make_db(LINES + later), CUTOFF)
    assert before == after


def test_label_marks_who_came_back(con):
    lab = labels(con, CUTOFF)
    assert lab == {"A": 0, "B": 1}  # A bought on 1 Oct, B never did; C is not scored


def test_label_window_end_is_exclusive():
    # 30 Nov 2011 is exactly 90 days after the cutoff: outside the window, so still churned.
    con = make_db(LINES[:1] + [line("500009", "A", "2011-11-30 00:00")])
    assert labels(con, CUTOFF)["A"] == 1
    con = make_db(LINES[:1] + [line("500009", "A", "2011-11-29 23:59")])
    assert labels(con, CUTOFF)["A"] == 0


def test_same_window_last_year_edges():
    # The predicted window is the next 90 days; one year earlier that is 275 to 364 days back.
    con = make_db(
        [
            line("1", "D", "2010-11-30 10:00"),  # 275 days before: inside
            line("2", "D", "2010-09-02 10:00"),  # 364 days before: inside
            line("3", "D", "2010-09-01 10:00"),  # 365 days before: outside
            line("4", "D", "2010-12-01 10:00"),  # 274 days before: outside
        ]
    )
    assert features(con, CUTOFF)["D"]["orders_same_window_last_year"] == 2


def test_home_country_tie_is_broken_the_same_way_every_time():
    # Two lines in each country: the alphabetically last name wins, on every run.
    tie = [
        line("1", "E", "2011-08-01 10:00", country="France"),
        line("2", "E", "2011-08-02 10:00", country="France", stock="10002"),
        line("3", "E", "2011-08-03 10:00", country="United Kingdom"),
        line("4", "E", "2011-08-04 10:00", country="United Kingdom", stock="10002"),
    ]
    assert {features(make_db(tie), CUTOFF)["E"]["is_uk"] for _ in range(5)} == {1}
