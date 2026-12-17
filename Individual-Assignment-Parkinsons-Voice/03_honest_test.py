"""Step 3: Leaky vs honest evaluation (Session 4, notebook 6_03, Session 6 slide 24)."""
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

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_validate

X = prepare(train, feats); y = train["class"]; groups = train["id"]
splits = {
    "By recording (leaky)": StratifiedKFold(n_splits=5, shuffle=True, random_state=0),
    "By participant (honest)": StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0),
}
models = {
    "Always predict Parkinson's": DummyClassifier(strategy="most_frequent"),
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
}
rows = []
for m_name, model in models.items():
    for s_name, cv in splits.items():
        g = groups if "participant" in s_name else None
        r = cross_validate(model, X, y, cv=cv, groups=g, scoring=["roc_auc", "balanced_accuracy", "accuracy"])
        rows.append({"model": m_name, "split": s_name,
                     "AUC": r["test_roc_auc"].mean().round(3),
                     "Balanced acc": r["test_balanced_accuracy"].mean().round(3),
                     "Accuracy": r["test_accuracy"].mean().round(3)})
print(pd.DataFrame(rows).to_string(index=False))
