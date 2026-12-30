# Who is worth saving? Churn targeting on a fixed budget

**Live app:** https://kiit-churn-targeting.streamlit.app/  |  **All numbers:** [artifacts/RESULTS.md](artifacts/RESULTS.md)

## Run
```bash
pip install -r requirements.txt      # Python 3.12+
python -m src.pipeline               # downloads UCI Online Retail II, writes artifacts/
pytest -q
streamlit run app/streamlit_app.py
```

## Layout
`src/data.py` cleaning, `src/features.py` point-in-time features, `src/model.py` models,
`src/policy.py` targeting, `src/pipeline.py` runner, `app/` UI, `tests/` checks.

## The five data traps
| Trap | Handling |
|---|---|
| Missing Customer ID | Removed (cannot be assigned to a customer); revenue shown in the ledger |
| Cancellations | Kept as negative lines on their own date; netted only once they have happened |
| Wholesale buyers | Kept; spend and count features are log-scaled; audited as a separate slice |
| Several countries | One row per customer; most frequent country as of the cutoff, plus a country count |
| Q4 seasonality | `q4_share` feature; every test window reported separately |

Also handled: the two Excel sheets overlap in December 2010, exact duplicate lines, and non-product codes.

## Backtest and leakage proof
- Five cutoffs 90 days apart; four walk-forward test windows.
- A model tested at cutoff T trains only on windows that ended on or before T.
- Features use rows dated before T. **Check:** features built from the full data must equal features
  built after deleting every row from T onwards (`check_no_leakage`, run for every cutoff).
- An order placed before T and cancelled after T still looks like a normal order at T, because that is
  all anyone knew then. This is unit tested.

## Who counts as active
At least one purchase in the 365 days before the cutoff and positive net spend to date. One-order
customers are included, because deciding whether they are worth a retention offer is part of the problem;
`one_order` is a feature and they are audited separately. Customers silent for over a year are treated
as already lost.

**Churn** means no purchase in the next 90 days.

**Customer types at a cutoff:** single-order = exactly one order so far; repeat = two or more; new = a
single-order customer whose purchase was recent. All are eligible if active; only the single-order and repeat
split is used in the model and the audits.

**Currency:** the dataset is in GBP and the brief gives costs in USD. No exchange rate is applied: the 15 cost
and all revenue are treated as one unit, so profit figures are in "assumed units", not real dollars.

## Extra reports (`reports/`)
| Topic | Files |
|---|---|
| Cleaning | `reconciliation.csv`, `cancellation_audit.csv` |
| Customers and season | `wholesale_analysis.csv`, `wholesale_distribution.png`, `country_analysis.csv`, `monthly_activity.*`, `q4_comparison.csv` |
| Backtest and model | `backtest_windows.csv`, `threshold_analysis.csv`, `calibration_before_after.png` |
| Policy | `policy_by_segment.csv`, `policy_c_checks.csv`, `sensitivity.csv` |
| Stretch | `spend_model_scores.csv`, `spend_predictions.csv`, `drift.csv`, `shap_importance.*` |

The dataset has no separate "return" flag, so returns cannot be told apart from cancellations. Calibration
needs an earlier out-of-time fold, so it covers three test windows, not the first. The spend model is analysis
only; the policies still use last-90-day spend, as the brief asks. SHAP values are computed directly for the
linear model, assuming independent features. Saved models are in `models/`.

## Models and policies
- Baseline: recency only. Model: L2 logistic regression (chosen because every coefficient can be explained).
- Expected value = P(churn) x save rate x margin x last-90-day spend - cost.
- Realised profit counts a benefit only for targeted customers who actually churned.
- Policy A ranks the longest-inactive first. Those customers often have no last-90-day spend, so under
  the brief's spend definition they can add no value.

## What the results show
- Logistic regression beats the recency rule on PR-AUC and ROC-AUC in all four test windows. Its Brier score is
  worse in the first (0.281 vs 0.274), where it had only one window to train on.
- Only policy C makes money, in all four windows (about 4,200 to 19,900). A and B pick customers with little or
  no last-90-day spend.
- Platt calibration, fitted on the previous window, helped in two of three windows (ECE 0.271 to 0.051, then
  0.049 to 0.028) and hurt in the latest (0.127 to 0.150). Churn fell from 64% in the calibration window to
  49% in the latest test window (the Q4 buying season), so the earlier correction did not carry over.
- Policy C's bootstrap 95% interval stays above zero in all four windows.
- The model is unreliable for the top 1% of spenders: ROC-AUC ranges from 0.52 to 0.96. Each window has only
  about 43 of them and very few leave. Review these accounts individually.
- One-order customers are harder to rank (ROC-AUC 0.60 to 0.73) than repeat customers (0.73 to 0.78).
- `spend_total` has a positive coefficient while `spend_365` is negative. The two are correlated, so read them
  together: high lifetime spend with little recent spend signals leaving.

## Does the model matter?
Policy C beat a plain "target the biggest last-90-day spenders" rule in all four test windows
(latest: 4,250 vs 813), so churn probability adds value beyond spend alone.

**Risk:** the profit is concentrated. The 10 best customers supply 29% to 56% of policy C's net profit,
so losing or misjudging a few of them would change the result a lot. These customers deserve
individual follow-up.

## How wrong can the save rate be?
Keeping the same customer list, policy C still breaks even if the save rate is only about 15% in the
latest window, against the 25% assumed. Across the four windows the break-even rate ranges from 6% to 15%.

**Next step before scaling:** randomly hold back part of the target list, contact the rest, and compare
how many of each group buy again within 90 days. This measures the real save rate.

## Limitations
- Profit is simulated. The save rate is an assumption; only a randomised holdout can measure it.
- Last-90-day spend is zero for many likely churners, so policy C ignores them even if they were once valuable.
- The data is in GBP; the brief's costs are in dollars. Amounts are treated 1:1.
- About two years of data means only one full Q4 before the last window, which itself falls in Q4.
- Exact duplicate lines might occasionally be genuine repeat scans.
- A purchase later cancelled still counts as activity in the churn label.
- Platt calibration is reported as an experiment; the policies use the uncalibrated probabilities.
