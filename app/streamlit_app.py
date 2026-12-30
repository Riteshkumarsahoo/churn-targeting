import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import policy as P  # noqa: E402
from src.config import BUDGET_SHARE, COST, MARGIN, SAVE_RATE  # noqa: E402

st.set_page_config(page_title="Retention targeting", layout="wide")
st.title("Who is worth saving?")
path = ROOT / "artifacts" / "predictions.csv"
if not path.exists():
    st.error("No results found. Run `python -m src.pipeline` and commit the artifacts folder.")
    st.stop()


@st.cache_data
def load():
    return pd.read_csv(path, index_col="customer_id")


df = load()
st.caption(f"Latest out-of-time test window: {len(df):,} active customers. "
           "Profit is simulated from the save rate you choose.")
s = st.sidebar
cost = s.slider("Offer cost per customer", 1.0, 50.0, COST, 1.0)
margin = s.slider("Gross margin", 0.05, 0.80, MARGIN, 0.05)
save = s.slider("Save rate", 0.05, 0.80, SAVE_RATE, 0.05)
max_budget = int(len(df) * 50)
budget = s.slider("Budget", 0, max_budget, int(BUDGET_SHARE * len(df) * COST), 100)

res = P.evaluate(df, budget, cost, margin, save)
for col, r in zip(st.columns(3), res.itertuples()):
        col.metric(r.policy, f"{r.net_profit:,.0f}", f"ROI {r.roi:.0%}", delta_color="off", delta_arrow="off")
    col.caption(f"{r.targeted:,} targeted, {r.spend:,.0f} spent")
st.bar_chart(res.set_index("policy")["net_profit"])

st.subheader("Look up a customer")
cid = st.selectbox("Customer ID", df.index)
row = df.loc[[cid]]
ev = P.expected_value(row, cost, margin, save).iat[0]
chosen = cid in P.select(df, "C", budget, cost, margin, save)
a, b, c = st.columns(3)
a.metric("Chance of leaving", f"{row['p_churn'].iat[0]:.0%}")
b.metric("Expected net value", f"{ev:,.2f}")
c.metric("Decision (policy C)", "Target" if chosen else "Skip")
if ev > 0 and not chosen:
    st.info("Positive value, but outside the budget.")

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
