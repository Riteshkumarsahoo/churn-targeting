"""Part A: load, clean and reconcile."""
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from .config import DATA_URL

COLS = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]


def load_raw(path=None, data_dir="data"):
    """Read both yearly sheets (downloads from UCI on first run). `sheet` records the source."""
    data_dir = Path(data_dir)
    cache = data_dir / "raw.pkl"
    if path is None and cache.exists():
        return pd.read_pickle(cache)
    if path is None:
        data_dir.mkdir(exist_ok=True)
        xlsx = data_dir / "online_retail_II.xlsx"
        if not xlsx.exists():
            print("Downloading dataset...")
            blob = urllib.request.urlopen(DATA_URL, timeout=300).read()
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                xlsx.write_bytes(z.read("online_retail_II.xlsx"))
    else:
        xlsx = Path(path)
    print("Reading Excel (takes a few minutes)...")
    sheets = pd.read_excel(xlsx, sheet_name=None, dtype={"Invoice": str, "StockCode": str})
    raw = pd.concat(
        [df[COLS].assign(sheet=i) for i, df in enumerate(sheets.values())], ignore_index=True
    )
    if path is None:
        raw.to_pickle(cache)
    return raw


def clean(raw):
    """Return (clean transactions, ledger). Each row is removed for exactly one reason.

    Cancellations are KEPT as negative lines with their own date, so that features can
    net them off only once they have actually happened.
    """
    df = raw.copy()
    df["revenue"] = df["Quantity"] * df["Price"]
    ledger = [("raw input", len(df), df["revenue"].sum())]

    def drop(reason, mask):
        nonlocal df
        ledger.append((reason, -int(mask.sum()), -df.loc[mask, "revenue"].sum()))
        df = df.loc[~mask]

    # The two sheets both contain early December 2010.
    second_start = df.loc[df["sheet"] == 1, "InvoiceDate"].min()
    drop("overlap between the two sheets", (df["sheet"] == 0) & (df["InvoiceDate"] >= second_start))
    drop("exact duplicate lines", df.duplicated(subset=COLS))
    # Real products have 5-digit codes; POST, DOT, M, BANK CHARGES etc. do not.
    drop("non-product codes (postage, fees, manual)", ~df["StockCode"].astype(str).str.match(r"^\d{5}"))
    drop("zero or negative price", df["Price"] <= 0)
    drop("missing Customer ID", df["Customer ID"].isna())

    ledger.append(("clean output", len(df), df["revenue"].sum()))
    ledger = pd.DataFrame(ledger, columns=["step", "rows", "revenue"])
    body, final = ledger.iloc[:-1], ledger.iloc[-1]
    assert body["rows"].sum() == final["rows"], "row counts do not reconcile"
    assert abs(body["revenue"].sum() - final["revenue"]) < 0.01, "revenue does not reconcile"

    df = df.drop(columns="sheet").rename(columns={"Customer ID": "customer_id"})
    df["customer_id"] = df["customer_id"].astype(int)
    df["is_cancel"] = df["Invoice"].astype(str).str.startswith("C") | (df["Quantity"] < 0)
    return df.sort_values(["InvoiceDate", "Invoice", "StockCode"]).reset_index(drop=True), ledger


def customer_table(tx):
    """One row per customer over the full history (reporting only, never used for modelling)."""
    buys = tx[~tx["is_cancel"]]
    t = tx.groupby("customer_id").agg(
        net_revenue=("revenue", "sum"),
        first_seen=("InvoiceDate", "min"),
        last_seen=("InvoiceDate", "max"),
        n_countries=("Country", "nunique"),
        main_country=("Country", lambda s: s.mode().iat[0]),
    )
    t["orders"] = buys.groupby("customer_id")["Invoice"].nunique()
    t["cancel_value"] = -tx[tx["is_cancel"]].groupby("customer_id")["revenue"].sum()
    t = t.fillna({"orders": 0, "cancel_value": 0})
    t["wholesale_flag"] = t["net_revenue"] >= t["net_revenue"].quantile(0.99)
    return t.reset_index()
