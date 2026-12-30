"""Part B: point-in-time features and labels."""
import numpy as np
import pandas as pd

from .config import ACTIVE_DAYS, HORIZON

FEATURES = [
    "recency", "tenure", "orders", "one_order", "spend_total", "spend_90", "spend_365",
    "avg_order", "cancel_rate", "n_products", "gap_days", "q4_share", "n_countries", "is_uk",
]
LOG = ["orders", "spend_total", "spend_90", "spend_365", "avg_order", "n_products"]


def build_features(tx, cutoff):
    """Features for customers active at `cutoff`, using only rows dated strictly before it."""
    past = tx[tx["InvoiceDate"] < cutoff]
    buys = past[~past["is_cancel"]]
    g = buys.groupby("customer_id")
    f = pd.DataFrame({
        "recency": (cutoff - g["InvoiceDate"].max()).dt.days,
        "tenure": (cutoff - g["InvoiceDate"].min()).dt.days,
        "orders": g["Invoice"].nunique(),
        "n_products": g["StockCode"].nunique(),
    })

    def net_since(days):
        recent = past[past["InvoiceDate"] >= cutoff - pd.Timedelta(days=days)]
        return recent.groupby("customer_id")["revenue"].sum()

    f["spend_total"] = past.groupby("customer_id")["revenue"].sum()
    f["spend_90"] = net_since(90)
    f["spend_365"] = net_since(365)
    f["cancel_rate"] = (
        -past[past["is_cancel"]].groupby("customer_id")["revenue"].sum()
        / g["revenue"].sum()
    )
    f["q4_share"] = buys.assign(q4=buys["InvoiceDate"].dt.month >= 10).groupby("customer_id")["q4"].mean()
    country = past.groupby(["customer_id", "Country"]).size().rename("n").reset_index()
    country = country.sort_values(["customer_id", "n", "Country"], ascending=[True, False, True])
    f["n_countries"] = country.groupby("customer_id").size()
    f["is_uk"] = (country.drop_duplicates("customer_id").set_index("customer_id")["Country"]
                  == "United Kingdom").astype(int)

    f = f[(f["recency"] <= ACTIVE_DAYS) & (f["spend_total"] > 0)].copy()
    f[["spend_90", "spend_365"]] = f[["spend_90", "spend_365"]].fillna(0).clip(lower=0)
    f["cancel_rate"] = f["cancel_rate"].fillna(0).clip(0, 1)
    f["one_order"] = (f["orders"] == 1).astype(int)
    f["avg_order"] = f["spend_total"] / f["orders"]
    f["gap_days"] = np.where(f["orders"] > 1, (f["tenure"] - f["recency"]) / (f["orders"] - 1).clip(lower=1),
                             f["tenure"])
    return f[FEATURES].sort_index()


def add_label(features, tx, cutoff):
    """churn = 1 if the customer places no purchase in [cutoff, cutoff + 90 days)."""
    end = cutoff + pd.Timedelta(days=HORIZON)
    window = tx[(tx["InvoiceDate"] >= cutoff) & (tx["InvoiceDate"] < end) & ~tx["is_cancel"]]
    return features.assign(churn=(~features.index.isin(window["customer_id"])).astype(int))


def check_no_leakage(tx, cutoff):
    """Deleting everything from the cutoff onwards must not change a single feature."""
    full = build_features(tx, cutoff)
    truncated = build_features(tx[tx["InvoiceDate"] < cutoff], cutoff)
    pd.testing.assert_frame_equal(full, truncated)
