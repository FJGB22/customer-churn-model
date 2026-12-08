"""Load Online Retail II into DuckDB and define the SQL views and macros from sql/."""

from pathlib import Path

import duckdb

SQL_DIR = Path(__file__).resolve().parent.parent / "sql"

# Column names in the official .xlsx -> the snake_case names every query uses.
RENAME = {
    "Invoice": "invoice",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_date",
    "Price": "price",
    "Customer ID": "customer_id",
    "Country": "country",
}


def load_raw(con: duckdb.DuckDBPyConnection, path: str | Path) -> None:
    """Create the table `raw` from the .xlsx, or from the Parquet copy made on the first run.

    Reading ~1 million rows from Excel takes minutes, so the .xlsx is converted once and every
    later run reads the Parquet file in about a second. Passing the .parquet directly also works.
    """
    path = Path(path)
    cache = path if path.suffix == ".parquet" else path.with_suffix(".parquet")
    if not cache.exists():
        import pandas as pd

        sheets = pd.read_excel(
            path, sheet_name=None, dtype={"Invoice": str, "StockCode": str, "Description": str}
        )
        df = pd.concat(sheets.values(), ignore_index=True).rename(columns=RENAME)
        df = df[list(RENAME.values())]
        # Missing customers make pandas read this column as float (13085.0); store it as text.
        df["customer_id"] = df["customer_id"].astype("Int64").astype("string")
        con.register("raw_df", df)
        con.execute(f"COPY (SELECT * FROM raw_df) TO '{cache.as_posix()}' (FORMAT parquet)")
        con.unregister("raw_df")
    con.execute(f"CREATE OR REPLACE TABLE raw AS SELECT * FROM read_parquet('{cache.as_posix()}')")


def load_frame(con: duckdb.DuckDBPyConnection, df) -> None:
    """Use an in-memory table as `raw`; the tests build tiny hand-made ones this way."""
    con.register("raw_df", df)
    con.execute("CREATE OR REPLACE TABLE raw AS SELECT * FROM raw_df")
    con.unregister("raw_df")


def build(con: duckdb.DuckDBPyConnection) -> None:
    """Run every sql/NN_*.sql file in name order; each one defines a view or a macro."""
    for path in sorted(SQL_DIR.glob("*.sql")):
        try:
            con.execute(path.read_text(encoding="utf-8"))
        except duckdb.Error as error:
            raise RuntimeError(f"{path.name} failed: {error}") from error


def connect(path: str | Path) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    load_raw(con, path)
    build(con)
    return con
