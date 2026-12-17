"""Step 6: Which feature families carry the signal? (notebooks 5_01, 6_X)"""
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


def prepare(data, feats):
    """Apply the step-2 rules (log transform + kept features) to any data set."""
    X = data.drop(columns=["id", "gender", "class"]).copy()
    for c in feats["log_cols"]:
        X[c] = np.log(X[c].clip(lower=0) + feats["eps"][c])
    return X[feats["keep_cols"]]

feats = json.load(open(BASE + "features.json"))

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

banner = pd.read_csv(BASE + "raw/uci470_istanbul/pd_speech_features.csv", header=None, nrows=1).iloc[0]
families = banner.ffill().iloc[2:-1]
families.index = train.drop(columns=["id", "gender", "class"]).columns

X = prepare(train, feats); y = train["class"]; groups = train["id"]
honest = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
fam = families[X.columns]

rows = []
for f in fam.unique():
    cols = fam[fam == f].index
    auc = cross_val_score(HistGradientBoostingClassifier(random_state=0), X[cols], y,
                          cv=honest, groups=groups, scoring="roc_auc").mean()
    rows.append({"family": f, "n_features": len(cols), "AUC honest": round(auc, 3)})
print(pd.DataFrame(rows).sort_values("AUC honest", ascending=False).to_string(index=False))

pca = PCA().fit(StandardScaler().fit_transform(X))
cum = np.cumsum(pca.explained_variance_ratio_)
print("Components needed for 90% of variance:", int(np.searchsorted(cum, 0.90) + 1), "/", X.shape[1])
