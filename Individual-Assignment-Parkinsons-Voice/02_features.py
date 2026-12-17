"""Step 2: Feature engineering (module notebooks 2_01, 2_03, 2_04). Rules learned on the training set only."""
import pandas as pd
import numpy as np
import json

import os
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "")  # data folder next to this script

# Istanbul data (Sakar et al., 2019): row 0 is a feature-family banner, names are on row 1
df = pd.read_csv(BASE + "raw/uci470_istanbul/pd_speech_features.csv", header=1)
df = df.drop_duplicates().reset_index(drop=True)

# The same 51 locked test participants in every step
test_ids = pd.read_csv(BASE + "locked_test_ids.csv")["id"]
train = df[~df["id"].isin(test_ids)].copy()
test = df[df["id"].isin(test_ids)].copy()
print("Train:", train["id"].nunique(), "participants | Locked test:", test["id"].nunique(), "participants")

X = train.drop(columns=["id", "gender", "class"])

# 1) Skewed, non-negative features
skew = X.skew()
log_cols = X.columns[(skew > 1) & (X.min() >= 0)].tolist()
print("Features to log-transform:", len(log_cols))

# 2) Log transform with a small per-feature constant (some values are 0)
eps = {c: X.loc[X[c] > 0, c].min() / 2 for c in log_cols}
X_log = X.copy()
for c in log_cols:
    X_log[c] = np.log(X_log[c] + eps[c])
print("Mean skewness before:", round(X[log_cols].skew().mean(), 2),
      "| after:", round(X_log[log_cols].skew().mean(), 2))

# 3) Drop near-duplicate features (|r| > 0.95)
corr = X_log.corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
drop_cols = [c for c in upper.columns if (upper[c] > 0.95).any()]
keep_cols = [c for c in X_log.columns if c not in drop_cols]
print("Dropped:", len(drop_cols), "| kept:", len(keep_cols))

# 4) Save the decisions for steps 3 to 7
json.dump({"log_cols": log_cols, "eps": eps, "keep_cols": keep_cols},
          open(BASE + "features.json", "w"), indent=1)
