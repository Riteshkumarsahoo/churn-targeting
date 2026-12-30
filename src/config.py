"""All assumptions in one place."""
import pandas as pd

DATA_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
HORIZON = 90          # days predicted after each cutoff
ACTIVE_DAYS = 365     # active = bought at least once in this many days before the cutoff
# 90 days apart, so outcome windows never overlap. The last window ends 2011-12-09 (end of data).
CUTOFFS = [pd.Timestamp("2011-09-10") - pd.Timedelta(days=90 * k) for k in range(4, -1, -1)]
COST, MARGIN, SAVE_RATE, BUDGET_SHARE = 15.0, 0.30, 0.25, 0.10
SEED = 42
