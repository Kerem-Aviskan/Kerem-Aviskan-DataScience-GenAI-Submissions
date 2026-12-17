"""Step 7: Locked test, run once (Session 6 slide 19). Never change the model after seeing this."""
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
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix

X_tr, y_tr = prepare(train, feats), train["class"]
X_te = prepare(test, feats)

# Model chosen in step 4 by honest cross-validation, trained on all 201 participants
model = HistGradientBoostingClassifier(random_state=0).fit(X_tr, y_tr)
p = model.predict_proba(X_te)[:, 1]

# One decision per participant: average the three recordings
res = test[["id", "gender", "class"]].assign(p=p).groupby("id").mean()
res["pred"] = (res["p"] >= 0.5).astype(int)

print("Locked test:", len(res), "participants")
print("AUC:", round(roc_auc_score(res["class"], res["p"]), 3))
print("Balanced accuracy:", round(balanced_accuracy_score(res["class"], res["pred"]), 3))
print("Confusion matrix [rows: true 0/1, columns: predicted 0/1]:")
print(confusion_matrix(res["class"], res["pred"]))
for g, name in [(1, "male"), (0, "female")]:
    s = res[res["gender"] == g]
    if s["class"].nunique() == 2:
        print(name, len(s), "participants | AUC:", round(roc_auc_score(s["class"], s["p"]), 3))
