import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import policy as P  # noqa: E402
from src.config import BUDGET_SHARE, COST, MARGIN, SAVE_RATE  # noqa: E402

st.set_page_config(page_title="Retention targeting", page_icon="🎯", layout="wide")
st.title("🎯 Who is worth saving?")
st.markdown("Spend a limited retention budget on the customers where it pays back.")
path = ROOT / "artifacts" / "predictions.csv"
if not path.exists():
    st.error("No results found. Run `python -m src.pipeline` and commit the artifacts folder.")
    st.stop()


@st.cache_data
def load():
    return pd.read_csv(path, index_col="customer_id")


df = load()
LABELS = {"recency": "Days since last purchase", "tenure": "Time as a customer", "orders": "Number of orders",
          "one_order": "Single-order status", "spend_total": "Lifetime spend", "spend_90": "Spend, last 90 days",
          "spend_365": "Spend, last 365 days", "avg_order": "Average order value", "cancel_rate": "Cancellation rate",
          "n_products": "Product variety", "gap_days": "Gap between orders", "q4_share": "Share of orders in Q4",
          "n_countries": "Number of countries", "is_uk": "UK or international"}
s = st.sidebar
s.header("⚙️ Assumptions")
cost = s.slider("Offer cost per customer", 1.0, 50.0, COST, 1.0)
margin = s.slider("Gross margin", 0.05, 0.80, MARGIN, 0.05)
save = s.slider("Save rate", 0.05, 0.80, SAVE_RATE, 0.05)
max_budget = int(len(df) * 50)
budget = s.slider("Budget", 0, max_budget, int(BUDGET_SHARE * len(df) * COST), 100)
s.caption(f"Latest out-of-time test window: {len(df):,} active customers. "
          "Profit is simulated from the save rate you choose.")

res = P.evaluate(df, budget, cost, margin, save)
best = res.loc[res["net_profit"].idxmax()]
if best["net_profit"] > 0:
    st.success(f"**Best choice: {best['policy']}**. Contact {int(best['targeted']):,} customers "
               f"for a simulated net profit of **{best['net_profit']:,.0f}**.")
else:
    st.warning("No policy makes money with these settings.")

compare, lookup, breakeven, history = st.tabs(
    ["📊 Compare policies", "🔍 Customer lookup", "🔥 Break-even", "🗓️ All test windows"])

with compare:
    for col, r in zip(st.columns(3), res.itertuples()):
        with col.container(border=True):
            st.metric(r.policy, f"{r.net_profit:,.0f}", f"ROI {r.roi:.0%}",
                      delta_color="green" if r.net_profit > 0 else "red", delta_arrow="off")
            st.caption(f"{r.targeted:,} targeted, {r.spend:,.0f} spent")
    bars = alt.Chart(res).mark_bar(cornerRadius=4).encode(
        x=alt.X("net_profit:Q", title="Net profit"),
        y=alt.Y("policy:N", title=None, sort=None, axis=alt.Axis(labelLimit=220)),
        color=alt.condition("datum.net_profit > 0", alt.value("#2e9e5b"), alt.value("#d9534f")),
        tooltip=["policy", alt.Tooltip("net_profit:Q", format=",.0f"), "targeted"],
    ).properties(height=220)
    st.altair_chart(bars, width="stretch")

with lookup:
    cid = st.selectbox("Customer ID", df.index)
    row = df.loc[[cid]]
    p_leave = float(row["p_churn"].iat[0])
    ev = P.expected_value(row, cost, margin, save).iat[0]
    chosen = cid in P.select(df, "C", budget, cost, margin, save)
    a, b, c = st.columns(3)
    a.metric("Chance of leaving", f"{p_leave:.0%}", border=True)
    b.metric("Expected net value", f"{ev:,.2f}", border=True)
    c.metric("Decision (policy C)", "✅ Target" if chosen else "⏭️ Skip", border=True)
    st.progress(p_leave, text="Churn risk")
    st.caption(f"Days since last purchase: {int(row['recency'].iat[0])}  |  "
               f"Orders: {int(row['orders'].iat[0])}  |  "
               f"Spend in last 90 days: {row['spend_90'].iat[0]:,.0f}")
    if ev > 0 and not chosen:
        st.info("Positive value, but outside the budget.")
    why = ROOT / "artifacts" / "explanations.csv"
    if why.exists():
        contrib = pd.read_csv(why, index_col="customer_id").loc[cid]
        top = contrib[contrib.abs().sort_values(ascending=False).index[:5]]
        st.markdown("**Why this risk score?** Biggest factors, compared with a typical customer:")
        for name, value in top.items():
            st.markdown(f"- {LABELS.get(name, name)}: {'raises' if value > 0 else 'lowers'} the risk")

with breakeven:
    st.subheader("Policy C profit by save rate and margin")
    grid = pd.DataFrame(
        {f"margin {m:.0%}": [P.evaluate(df, budget, cost, m, sr).iloc[2]["net_profit"]
                             for sr in (0.1, 0.2, 0.25, 0.3, 0.4)] for m in (0.2, 0.3, 0.4, 0.5)},
        index=[f"save {sr:.0%}" for sr in (0.1, 0.2, 0.25, 0.3, 0.4)],
    )
    limit = max(float(grid.abs().max().max()), 1.0)  # keeps zero in the middle colour
    st.dataframe(grid.style.background_gradient(cmap="RdYlGn", axis=None, vmin=-limit, vmax=limit)
                 .format("{:,.0f}"))
    st.caption("Red loses money, green makes money, yellow is near break-even.")

with history:
    st.caption("Saved results at the default assumptions; the sliders do not change these.")
    for title, file in [("Policy results", "policy_results.csv"), ("Model scores", "model_scores.csv")]:
        saved = ROOT / "artifacts" / file
        if saved.exists():
            st.subheader(title)
            st.dataframe(pd.read_csv(saved).round(3), hide_index=True)
