"""Turn the transaction log into labelled snapshots: features before a cutoff, churn after it."""

from datetime import date, timedelta

import duckdb
import pandas as pd

HORIZON_DAYS = 90  # churned = no purchase in the 90 days after the cutoff
ACTIVE_DAYS = 180  # only customers who bought in the 180 days before the cutoff are scored

# The SQL also returns `revenue`, but it equals orders x avg_order_value exactly. Feeding all
# three to a model splits one signal across them and makes feature importance misleading.
FEATURES = [
    "recency_days",
    "tenure_days",
    "orders",
    "avg_order_value",
    "orders_last_90d",
    "orders_prev_90d",
    "revenue_last_90d",
    "orders_same_window_last_year",
    "distinct_products",
    "cancelled_orders",
    "is_uk",
]


def data_end(con: duckdb.DuckDBPyConnection) -> date:
    """The day after the last sale: the first moment the data knows nothing about."""
    last = con.execute("SELECT max(invoice_date) FROM clean_sales").fetchall()[0][0]
    return last.date() + timedelta(days=1)


def snapshot(
    con: duckdb.DuckDBPyConnection,
    cutoff: date,
    horizon_days: int = HORIZON_DAYS,
    active_days: int = ACTIVE_DAYS,
) -> pd.DataFrame:
    """One row per active customer at `cutoff`: features from before it, label from after it."""
    if cutoff + timedelta(days=horizon_days) > data_end(con):
        # A customer whose window runs past the data would look churned only because the
        # data stops, so such a snapshot is refused rather than silently mislabelled.
        raise ValueError(f"label window after {cutoff} runs past the end of the data")
    df = con.execute(
        """
        SELECT f.*, l.churned
        FROM customer_features($cutoff) f
        JOIN churn_label($cutoff, $horizon) l USING (customer_id)
        WHERE f.recency_days < $active
        ORDER BY f.customer_id
        """,
        {"cutoff": cutoff, "horizon": horizon_days, "active": active_days},
    ).df()
    df.insert(0, "cutoff", pd.Timestamp(cutoff))
    return df


def month_starts(first: date, last: date) -> list[date]:
    out, d = [], first
    while d <= last:
        out.append(d)
        d = date(d.year + d.month // 12, d.month % 12 + 1, 1)
    return out


def stack(con: duckdb.DuckDBPyConnection, cutoffs: list[date], **kwargs) -> pd.DataFrame:
    return pd.concat([snapshot(con, c, **kwargs) for c in cutoffs], ignore_index=True)


def train_cutoffs_before(evaluate_at: date, first: date, horizon_days: int = HORIZON_DAYS):
    """Monthly training cutoffs whose label windows end before `evaluate_at`.

    A training label looks `horizon_days` ahead, so a cutoff closer than that to the evaluation
    cutoff would teach the model about purchases made after the evaluation starts.
    """
    last = evaluate_at - timedelta(days=horizon_days)
    return month_starts(first, last)
