"""Run everything: python -m src.pipeline"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression

from . import extras
from . import model as M
from . import policy as P
from .config import BUDGET_SHARE, COST, CUTOFFS, HORIZON, MARGIN, SAVE_RATE
from .data import clean, customer_table, load_raw
from .features import add_label, build_features, check_no_leakage


def md(df):
    def fmt(v):
        return f"{v:,.3f}" if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def recommend(results, ci):
    """Three sentences, written from whatever the numbers say."""
    last = results[results["cutoff"] == results["cutoff"].max()]
    best = last.loc[last["net_profit"].idxmax()]
    c = ci.set_index("policy").loc[best["policy"]]
    wins = results.loc[results.groupby("cutoff")["net_profit"].idxmax(), "policy"]
    held = int((wins == best["policy"]).sum())
    if best["net_profit"] <= 0:
        first = "Do not launch this campaign on the current assumptions: no policy made money in the latest test window."
    else:
        letter, label = best["policy"].split(". ", 1)
        first = f"Use policy {letter} ({label.lower()}), contacting {int(best['targeted'])} customers."
    others = last[last["policy"] != best["policy"]]["net_profit"].max()
    second = (f"In the latest 90-day test it returned a simulated net {best['net_profit']:,.0f} "
              f"(95% interval {c['low']:,.0f} to {c['high']:,.0f}), {best['net_profit'] - others:,.0f} more than the "
              f"next-best policy, and ranked first in {held} of "
              f"{len(wins)} test windows.")
    third = ("The biggest risk is the assumed 25% save rate, which this data cannot verify, "
             "so hold out a random control group before scaling up.")
    return " ".join([first, second, third])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", help="local xlsx instead of downloading")
    ap.add_argument("--out", default="artifacts")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # A
    raw = load_raw(args.input)
    tx, ledger = clean(raw)
    customers = customer_table(tx)
    ledger.to_csv(out / "data_quality.csv", index=False)
    customers.to_csv(out / "customers.csv", index=False)

    # B
    assert tx["InvoiceDate"].max() >= CUTOFFS[-1] + pd.Timedelta(days=HORIZON - 1), "last window incomplete"
    snaps = {}
    for c in CUTOFFS:
        check_no_leakage(tx, c)
        snaps[c] = add_label(build_features(tx, c), tx, c)

    # C + D, walking forward: train only on windows that finished before the test cutoff
    scores, results, checks, preds = [], [], [], None
    cis, slices, folds = [], [], {}
    for i in range(1, len(CUTOFFS)):
        test_cut = CUTOFFS[i]
        assert all(c + pd.Timedelta(days=HORIZON) <= test_cut for c in CUTOFFS[:i])
        train = pd.concat([snaps[c] for c in CUTOFFS[:i]])
        test = snaps[test_cut].copy()
        y = test["churn"].to_numpy()
        day = str(test_cut.date())
        for name, make in [("recency baseline", M.baseline), ("logistic regression", M.logistic)]:
            fitted = make().fit(train, train["churn"])
            p = M.predict(fitted, test)
            scores.append({"cutoff": day, "model": name, "customers": len(test), **M.metrics(y, p)})
        test["p_churn"] = p
        budget = BUDGET_SHARE * len(test) * COST
        res = P.evaluate(test, budget, COST, MARGIN, SAVE_RATE)
        results.append(res.assign(cutoff=day))
        # Sanity check: does policy C beat a plain "biggest recent spenders" rule?
        g = P.gains(test, COST, MARGIN, SAVE_RATE)
        chosen = P.select(test, "C", budget, COST, MARGIN, SAVE_RATE)
        rule = test["spend_90"].sort_values(ascending=False, kind="stable").index[:int(budget // COST)]
        total = g.loc[chosen].sum()
        saved = (test.loc[chosen, "churn"] * test.loc[chosen, "spend_90"]).sum() * MARGIN
        checks.append({"cutoff": day, "break_even_save_rate": COST * len(chosen) / saved if saved else float("nan"), "policy_C": total, "spend_rule": g.loc[rule].sum(),
                       "top10_share_of_C": g.loc[chosen].nlargest(10).sum() / total if total > 0 else float("nan")})
        cis.append(P.bootstrap_ci(test, budget, COST, MARGIN, SAVE_RATE).assign(cutoff=day))
        wholesale = test["spend_365"] >= test["spend_365"].quantile(0.99)
        for name, mask in [("top 1% spend (wholesale)", wholesale), ("retail", ~wholesale),
                           ("single order", test["one_order"] == 1), ("repeat", test["one_order"] == 0),
                           ("UK", test["is_uk"] == 1), ("international", test["is_uk"] == 0)]:
            part = test[mask]
            if part["churn"].nunique() == 2:
                slices.append({"cutoff": day, "slice": name, "customers": len(part),
                               **M.metrics(part["churn"], part["p_churn"])})
        folds[day] = (test, M.predict(M.baseline().fit(train, train["churn"]), test))
        preds, last_fit = test, fitted
    scores, results = pd.DataFrame(scores), pd.concat(results, ignore_index=True)
    cis, slices = pd.concat(cis, ignore_index=True), pd.DataFrame(slices)
    ci = cis[cis["cutoff"] == cis["cutoff"].max()]

    # Stretch: Platt calibration, each time fitted on the fold just before the test fold
    def logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    calib = []
    for i in range(2, len(CUTOFFS)):   # the first test window has no earlier fold to spare
        base_train = pd.concat([snaps[c] for c in CUTOFFS[:i - 1]])
        base = M.logistic().fit(base_train, base_train["churn"])
        cal, test = snaps[CUTOFFS[i - 1]], snaps[CUTOFFS[i]]
        platt = LogisticRegression(C=1e6).fit(logit(M.predict(base, cal)), cal["churn"])
        raw_p = M.predict(base, test)
        cal_p = platt.predict_proba(logit(raw_p))[:, 1]
        y = test["churn"].to_numpy()
        for name, p in [("uncalibrated", raw_p), ("Platt", cal_p)]:
            calib.append({"cutoff": str(CUTOFFS[i].date()), "version": name, "ece": M.ece(y, p),
                          "brier": M.metrics(y, p)["brier"]})
    calib = pd.DataFrame(calib)

    fig, axes = plt.subplots(2, 2, figsize=(9, 9), sharex=True, sharey=True)
    for ax, (day, (fold, base_p)) in zip(axes.flat, folds.items()):
        ax.plot([0, 1], [0, 1], "k--", label="perfect")
        for label, p in [("logistic regression", fold["p_churn"]), ("recency baseline", base_p)]:
            frac, mean = calibration_curve(fold["churn"], p, n_bins=10, strategy="quantile")
            ax.plot(mean, frac, marker="o", label=label)
        ax.set_title(f"Test window from {day}")
    axes[0, 0].legend()
    fig.supxlabel("Predicted churn probability")
    fig.supylabel("Observed churn rate")
    fig.tight_layout()
    fig.savefig(out / "reliability.png", dpi=150)

    coefs = pd.DataFrame({
        "feature": [n.split("__")[1] for n in last_fit[0].get_feature_names_out()],
        "coefficient": last_fit[-1].coef_[0],
    }).sort_values("coefficient", key=abs, ascending=False)

    keep = ["recency", "orders", "one_order", "spend_90", "spend_365", "is_uk", "p_churn", "churn"]
    preds[keep].rename_axis("customer_id").to_csv(out / "predictions.csv")
    scores.to_csv(out / "model_scores.csv", index=False)
    results.to_csv(out / "policy_results.csv", index=False)
    text = recommend(results, ci)
    (out / "recommendation.txt").write_text(text)
    report = [
        "# Results (generated by `python -m src.pipeline`)",
        "## Recommendation", text,
        "## A. Data quality and reconciliation", md(ledger),
        f"Customers: {len(customers):,}. Customers seen in more than one country: "
        f"{int((customers['n_countries'] > 1).sum()):,}.",
        "## B. Leakage check", f"Passed for all {len(CUTOFFS)} cutoffs.",
        "## C. Model vs baseline, every test window", md(scores),
        "![Reliability chart](reliability.png)",
        "### Logistic coefficients (latest fold, standardised)", md(coefs),
        "## D. Policies, every test window (budget = 10% of active customers x cost)", md(results),
        "### Bootstrap 95% interval, every test window", md(cis),
        "## Sanity check: policy C vs targeting the biggest last-90-day spenders", md(pd.DataFrame(checks)),
        "`top10_share_of_C` is the share of policy C's net profit that comes from its 10 best customers.",
        "## Calibration (fit on the previous fold, tested on the next)", md(calib),
        "## Slice audit, every test window", md(slices),
    ]
    extras.run(raw, tx, ledger, customers, snaps, preds, last_fit, out)
    (out / "RESULTS.md").write_text("\n\n".join(report) + "\n")
    print((out / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()
