"""Part C: recency baseline and regularised logistic regression, out of time."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .config import SEED
from .features import FEATURES, LOG


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def baseline():
    """Recency only. The logistic link just turns days into a probability."""
    return make_pipeline(ColumnTransformer([("r", StandardScaler(), ["recency"])]),
                         LogisticRegression(random_state=SEED))


def logistic():
    prep = ColumnTransformer([
        ("log", make_pipeline(FunctionTransformer(signed_log, feature_names_out="one-to-one"), StandardScaler()), LOG),
        ("num", StandardScaler(), [c for c in FEATURES if c not in LOG]),
    ])
    return make_pipeline(prep, LogisticRegression(C=0.5, max_iter=2000, random_state=SEED))


def predict(model, df):
    return model.predict_proba(df[FEATURES])[:, 1]


def metrics(y, p):
    return {
        "churn_rate": float(np.mean(y)),
        "pr_auc": average_precision_score(y, p),
        "roc_auc": roc_auc_score(y, p),
        "brier": brier_score_loss(y, p),
    }


def ece(y, p, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in np.unique(idx)))
