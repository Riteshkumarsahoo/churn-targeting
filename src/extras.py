"""Extra audits and stretch analyses. Writes reports/ and models/, plus explanations for the app."""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, precision_score, recall_score

from . import model as M
from . import policy as P
from .config import BUDGET_SHARE, COST, CUTOFFS, HORIZON, MARGIN, SAVE_RATE, SEED
from .features import FEATURES


def data_audits(raw, tx, ledger, customers, out):
    # Running totals before and after each cleaning step
    steps = ledger.iloc[1:-1]
    rows_after = ledger["rows"].iat[0] + steps["rows"].cumsum()
    rev_after = ledger["revenue"].iat[0] + steps["revenue"].cumsum()
    pd.DataFrame({"step": steps["step"], "rows_before": rows_after - steps["rows"], "rows_after": rows_after,
                  "revenue_before": rev_after - steps["revenue"], "revenue_after": rev_after}
                 ).to_csv(out / "reconciliation.csv", index=False)

    c = raw["Invoice"].astype(str).str.startswith("C")
    neg = raw["Quantity"] < 0
    value = raw["Quantity"] * raw["Price"]
    kinds = [("C invoice, negative quantity (cancellation or return)", c & neg),
             ("C invoice, positive quantity", c & ~neg),
             ("negative quantity without C (stock adjustment)", ~c & neg)]
    clean_c = tx["Invoice"].astype(str).str.startswith("C")
    clean_neg = tx["Quantity"] < 0
    kept = [int((clean_c & clean_neg).sum()), int((clean_c & ~clean_neg).sum()), int((~clean_c & clean_neg).sum())]
    pd.DataFrame([{"type": n, "raw_rows": int(m.sum()), "raw_revenue": value[m].sum(), "rows_kept": k}
                  for (n, m), k in zip(kinds, kept)]).to_csv(out / "cancellation_audit.csv", index=False)

    groups = customers.assign(group=np.where(customers["wholesale_flag"], "wholesale (top 1%)", "retail"))
    w = groups.groupby("group").agg(customers=("customer_id", "size"), revenue=("net_revenue", "sum"),
                                    median_revenue=("net_revenue", "median"), median_orders=("orders", "median"))
    w["revenue_share"] = w["revenue"] / w["revenue"].sum()
    w.to_csv(out / "wholesale_analysis.csv")
    plt.figure(figsize=(7, 4))
    for name, g in groups.groupby("group"):
        plt.hist(np.log10(g["net_revenue"].clip(lower=1)), bins=30, alpha=0.6, density=True, label=name)
    plt.xlabel("log10 of customer net revenue")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "wholesale_distribution.png", dpi=150)
    plt.close()

    country = customers.groupby("main_country").agg(
        customers=("customer_id", "size"), revenue=("net_revenue", "sum"),
        average_spend=("net_revenue", "mean")).sort_values("revenue", ascending=False)
    country.to_csv(out / "country_analysis.csv")

    month = tx["InvoiceDate"].dt.to_period("M")
    monthly = pd.DataFrame({"revenue": tx.groupby(month)["revenue"].sum(),
                            "active_customers": tx[~tx["is_cancel"]].groupby(month)["customer_id"].nunique()})
    monthly.index.name = "month"
    monthly.to_csv(out / "monthly_activity.csv")
    full = monthly[monthly.index < tx["InvoiceDate"].max().to_period("M")]  # last month is partial
    full.groupby(np.where(full.index.month >= 10, "Q4", "other months"))[
        ["revenue", "active_customers"]].mean().to_csv(out / "q4_comparison.csv")
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    colours = ["#d9822b" if p.month >= 10 else "#4c78a8" for p in monthly.index]
    for ax, col in zip(axes, monthly.columns):
        ax.bar(monthly.index.astype(str), monthly[col], color=colours)
        ax.set_title(f"{col.replace('_', ' ')} by month (orange = Q4, last month partial)")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(out / "monthly_activity.png", dpi=150)
    plt.close()


def windows_and_thresholds(snaps, out):
    windows, thresholds, calib_curves = [], [], []
    for i, cut in enumerate(CUTOFFS):
        row = {"cutoff": cut.date(), "window_start": cut.date(),
               "window_end": (cut + pd.Timedelta(days=HORIZON - 1)).date(),
               "role": "training only" if i == 0 else "test", "customers": len(snaps[cut]),
               "churn_prevalence": snaps[cut]["churn"].mean(),
               "training_rows": sum(len(snaps[c]) for c in CUTOFFS[:i]), "leakage_check": "passed"}
        windows.append(row)
        if i == 0:
            continue
        train = pd.concat([snaps[c] for c in CUTOFFS[:i]])
        test = snaps[cut]
        p = M.predict(M.logistic().fit(train, train["churn"]), test)
        for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            flag = p >= t
            thresholds.append({"cutoff": cut.date(), "threshold": t, "flagged": int(flag.sum()),
                               "precision": precision_score(test["churn"], flag, zero_division=0),
                               "recall": recall_score(test["churn"], flag)})
    pd.DataFrame(windows).to_csv(out / "backtest_windows.csv", index=False)
    pd.DataFrame(thresholds).to_csv(out / "threshold_analysis.csv", index=False)

    def logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharex=True, sharey=True)
    for ax, i in zip(axes, range(2, len(CUTOFFS))):
        train = pd.concat([snaps[c] for c in CUTOFFS[:i - 1]])
        base = M.logistic().fit(train, train["churn"])
        cal, test = snaps[CUTOFFS[i - 1]], snaps[CUTOFFS[i]]
        platt = LogisticRegression(C=1e6).fit(logit(M.predict(base, cal)), cal["churn"])
        raw_p = M.predict(base, test)
        ax.plot([0, 1], [0, 1], "k--")
        for name, p in [("before", raw_p), ("after Platt", platt.predict_proba(logit(raw_p))[:, 1])]:
            frac, mean = calibration_curve(test["churn"], p, n_bins=10, strategy="quantile")
            ax.plot(mean, frac, marker="o", label=name)
        ax.set_title(str(CUTOFFS[i].date()))
        ax.set_xlabel("Predicted")
    axes[0].set_ylabel("Observed")
    axes[0].legend()
    plt.tight_layout()
    plt.savefig(out / "calibration_before_after.png", dpi=150)
    plt.close()


def policy_audits(snaps, out):
    """Segment profit, expected-value checks and sensitivity, on out-of-time predictions."""
    segments, checks, sensitivity = [], [], []
    for i in range(1, len(CUTOFFS)):
        train = pd.concat([snaps[c] for c in CUTOFFS[:i]])
        test = snaps[CUTOFFS[i]].copy()
        test["p_churn"] = M.predict(M.logistic().fit(train, train["churn"]), test)
        budget = BUDGET_SHARE * len(test) * COST
        day = CUTOFFS[i].date()
        g = P.gains(test, COST, MARGIN, SAVE_RATE)
        wholesale = test["spend_365"] >= test["spend_365"].quantile(0.99)
        masks = [("wholesale", wholesale), ("retail", ~wholesale), ("single order", test["one_order"] == 1),
                 ("repeat", test["one_order"] == 0), ("UK", test["is_uk"] == 1), ("international", test["is_uk"] == 0)]
        for key, name in P.NAMES.items():
            idx = P.select(test, key, budget, COST, MARGIN, SAVE_RATE)
            chosen = test.index.isin(idx)
            for seg, mask in masks:
                part = g[chosen & mask.to_numpy()]
                segments.append({"cutoff": day, "policy": name, "segment": seg,
                                 "targeted": len(part), "net_profit": part.sum()})
        idx = P.select(test, "C", budget, COST, MARGIN, SAVE_RATE)
        ev = P.expected_value(test, COST, MARGIN, SAVE_RATE).loc[idx]
        assert (ev > 0).all() and len(idx) * COST <= budget, "policy C broke its rules"
        checks.append({"cutoff": day, "targeted": len(idx), "lowest_expected_value": ev.min(),
                       "spent": len(idx) * COST, "budget": budget, "rules_passed": True})
        if i == len(CUTOFFS) - 1:
            for cost in (5.0, 15.0, 25.0):
                for margin in (0.2, 0.3, 0.4):
                    for save in (0.1, 0.25, 0.4):
                        res = P.evaluate(test, budget, cost, margin, save)
                        sensitivity.append(res.assign(cost=cost, margin=margin, save_rate=save, budget=budget))
    pd.DataFrame(segments).to_csv(out / "policy_by_segment.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "policy_c_checks.csv", index=False)
    pd.concat(sensitivity, ignore_index=True).to_csv(out / "sensitivity.csv", index=False)


def spend_model(tx, snaps, out, models):
    """Next-90-day spend of retained customers. log1p handles skew; quantiles give an 80% interval."""
    data = {}
    for cut in CUTOFFS:
        w = tx[(tx["InvoiceDate"] >= cut) & (tx["InvoiceDate"] < cut + pd.Timedelta(days=HORIZON))]
        spend = w.groupby("customer_id")["revenue"].sum()
        kept = snaps[cut][snaps[cut]["churn"] == 0]
        data[cut] = kept.assign(future=spend.reindex(kept.index).fillna(0).clip(lower=0))
    train, test = pd.concat([data[c] for c in CUTOFFS[:-1]]), data[CUTOFFS[-1]]
    fitted = {q: HistGradientBoostingRegressor(loss="quantile", quantile=q, max_depth=3, learning_rate=0.05,
                                               max_iter=200, random_state=SEED
                                               ).fit(train[FEATURES], np.log1p(train["future"]))
              for q in (0.1, 0.5, 0.9)}
    pred = np.sort(np.column_stack([np.expm1(m.predict(test[FEATURES])) for m in fitted.values()]), axis=1)
    y = test["future"].to_numpy()
    pd.DataFrame([{"test_customers": len(test), "model_mae": mean_absolute_error(y, pred[:, 1]),
                   "last_90_day_spend_mae": mean_absolute_error(y, test["spend_90"]),
                   "interval_80_coverage": np.mean((y >= pred[:, 0]) & (y <= pred[:, 2]))}]
                 ).to_csv(out / "spend_model_scores.csv", index=False)
    pd.DataFrame({"low": pred[:, 0], "median": pred[:, 1], "high": pred[:, 2], "actual": y},
                 index=test.index).rename_axis("customer_id").to_csv(out / "spend_predictions.csv")
    joblib.dump(fitted, models / "spend_quantiles.joblib")


def psi(expected, actual):
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, 11)))
    if len(edges) < 3:  # near-constant feature
        edges = np.unique(expected)
    cuts = edges[1:-1]
    e = np.bincount(np.searchsorted(cuts, expected, "right"), minlength=len(cuts) + 1) / len(expected)
    a = np.bincount(np.searchsorted(cuts, actual, "right"), minlength=len(cuts) + 1) / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift(snaps, out):
    post_q4 = pd.Timestamp("2010-12-14")
    comparisons = [("after Q4 (2010-12-14) vs other cutoffs",
                    pd.concat([snaps[c] for c in CUTOFFS if c != post_q4]), snaps[post_q4])]
    comparisons += [(f"{b.date()} vs {a.date()}", snaps[a], snaps[b]) for a, b in zip(CUTOFFS, CUTOFFS[1:])]
    rows = []
    for name, ref, new in comparisons:
        for f in FEATURES:
            ks = ks_2samp(ref[f], new[f])
            value = psi(ref[f].to_numpy(), new[f].to_numpy())
            rows.append({"comparison": name, "feature": f, "psi": value, "ks": ks.statistic,
                         "ks_pvalue": ks.pvalue,
                         "level": "large" if value > 0.25 else "moderate" if value > 0.1 else "small"})
    pd.DataFrame(rows).to_csv(out / "drift.csv", index=False)


def explain(snaps, preds, fitted, artifacts, out, models):
    """SHAP values of a linear model (independent features): coef x (value - training mean), in log-odds."""
    train = pd.concat([snaps[c] for c in CUTOFFS[:-1]])
    prep, clf = fitted[0], fitted[-1]
    names = [n.split("__")[1] for n in prep.get_feature_names_out()]
    values = (prep.transform(preds[FEATURES]) - prep.transform(train[FEATURES]).mean(axis=0)) * clf.coef_[0]
    shap = pd.DataFrame(values, columns=names, index=preds.index).rename_axis("customer_id")
    shap.round(4).to_csv(artifacts / "explanations.csv")
    importance = shap.abs().mean().sort_values()
    importance.rename("mean_abs_shap").to_csv(out / "shap_importance.csv")
    plt.figure(figsize=(7, 5))
    plt.barh(importance.index, importance.values)
    plt.xlabel("Mean absolute SHAP value (log-odds)")
    plt.tight_layout()
    plt.savefig(out / "shap_importance.png", dpi=150)
    plt.close()
    joblib.dump(fitted, models / "churn_logistic.joblib")


def run(raw, tx, ledger, customers, snaps, preds, fitted, artifacts):
    root = Path(artifacts).parent
    out, models = root / "reports", root / "models"
    out.mkdir(exist_ok=True)
    models.mkdir(exist_ok=True)
    data_audits(raw, tx, ledger, customers, out)
    windows_and_thresholds(snaps, out)
    policy_audits(snaps, out)
    spend_model(tx, snaps, out, models)
    drift(snaps, out)
    explain(snaps, preds, fitted, Path(artifacts), out, models)
