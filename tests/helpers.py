from datetime import datetime

import duckdb
import pandas as pd

from src.db import build, load_frame


def line(invoice, customer, when, quantity=1, price=10.0, stock="10001", country="United Kingdom"):
    """One invoice line in the same shape as the real data."""
    return {
        "invoice": invoice,
        "stock_code": stock,
        "description": "item",
        "quantity": quantity,
        "invoice_date": datetime.fromisoformat(when),
        "price": price,
        "customer_id": customer,
        "country": country,
    }


def make_db(lines: list[dict]) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    load_frame(con, pd.DataFrame(lines))
    build(con)
    return con


def features(con, cutoff: str) -> dict:
    df = con.execute("SELECT * FROM customer_features($c)", {"c": cutoff}).df()
    return {r["customer_id"]: r for r in df.to_dict("records")}


def labels(con, cutoff: str, horizon: int = 90) -> dict:
    df = con.execute("SELECT * FROM churn_label($c, $h)", {"c": cutoff, "h": horizon}).df()
    return dict(zip(df["customer_id"], df["churned"], strict=True))
