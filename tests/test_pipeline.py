import pandas as pd

from src.config import CUTOFFS, HORIZON
from src.data import clean
from src.features import add_label, build_features, check_no_leakage
from src.policy import evaluate, select

CUT = pd.Timestamp("2011-06-01")


def make_raw(rows):
    base = [{"Invoice": inv, "StockCode": code, "Description": "x", "Quantity": q,
             "InvoiceDate": pd.Timestamp(d), "Price": p, "Customer ID": c,
             "Country": "United Kingdom", "sheet": 1} for inv, code, q, d, p, c in rows]
    return pd.DataFrame(base)


ROWS = [
    ("1", "10001", 10, "2011-05-01", 5.0, 1),
    ("C2", "10001", -10, "2011-07-01", 5.0, 1),   # cancelled AFTER the cutoff
    ("3", "POST", 1, "2011-05-01", 9.0, 1),
    ("4", "10002", 1, "2011-05-02", 2.0, None),
]


def test_totals_reconcile_and_reasons():
    tx, ledger = clean(make_raw(ROWS))
    assert len(tx) == 2
    assert ledger.iloc[:-1]["rows"].sum() == ledger.iloc[-1]["rows"]
    assert abs(ledger.iloc[:-1]["revenue"].sum() - ledger.iloc[-1]["revenue"]) < 1e-9


def test_future_cancellation_does_not_leak():
    tx, _ = clean(make_raw(ROWS))
    f = build_features(tx, CUT)
    assert f.loc[1, "spend_total"] == 50 and f.loc[1, "cancel_rate"] == 0
    check_no_leakage(tx, CUT)
    assert add_label(f, tx, CUT).loc[1, "churn"] == 1   # a cancellation is not a purchase


def test_windows_do_not_overlap():
    assert all(a + pd.Timedelta(days=HORIZON) <= b for a, b in zip(CUTOFFS, CUTOFFS[1:]))


def test_policies_respect_budget_and_value():
    df = pd.DataFrame({"recency": [300, 10], "p_churn": [0.9, 0.5],
                       "spend_90": [0.0, 1000.0], "churn": [1, 1]})
    assert list(select(df, "C", 100, 15, 0.3, 0.25)) == [1]
    assert (evaluate(df, 15, 15, 0.3, 0.25)["spend"] <= 15).all()
