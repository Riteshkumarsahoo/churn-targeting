"""Part D: three targeting policies under one budget."""
import numpy as np
import pandas as pd

NAMES = {"A": "A. Heuristic (recency)", "B": "B. Churn probability", "C": "C. Expected value"}


def expected_value(df, cost, margin, save):
    return df["p_churn"] * save * margin * df["spend_90"] - cost


def select(df, policy, budget, cost, margin, save):
    """Indices of targeted customers. Never reads the `churn` outcome."""
    n = int(budget // cost) if cost > 0 else len(df)
    if policy == "A":   # longest since last purchase first
        score = df["recency"]
    elif policy == "B":
        score = df["p_churn"]
    else:
        score = expected_value(df, cost, margin, save)
        score = score[score > 0]
    return score.sort_values(ascending=False, kind="stable").index[:n]


def gains(df, cost, margin, save):
    """Realised net profit per customer if targeted: only true churners can be saved."""
    return df["churn"] * save * margin * df["spend_90"] - cost


def evaluate(df, budget, cost, margin, save):
    g = gains(df, cost, margin, save)
    rows = []
    for key, name in NAMES.items():
        idx = select(df, key, budget, cost, margin, save)
        spent = cost * len(idx)
        profit = float(g.loc[idx].sum())
        rows.append({"policy": name, "targeted": len(idx), "spend": spent, "net_profit": profit,
                     "roi": profit / spent if spent else 0.0})
    return pd.DataFrame(rows)


def bootstrap_ci(df, budget, cost, margin, save, n_boot=500, seed=42):
    """95% interval: resample customers and rerun the selection each time."""
    rng = np.random.default_rng(seed)
    draws = {name: [] for name in NAMES.values()}
    for _ in range(n_boot):
        s = df.iloc[rng.integers(0, len(df), len(df))].reset_index(drop=True)
        for r in evaluate(s, budget, cost, margin, save).itertuples():
            draws[r.policy].append(r.net_profit)
    return pd.DataFrame([{"policy": k, "low": np.percentile(v, 2.5), "high": np.percentile(v, 97.5)}
                         for k, v in draws.items()])
