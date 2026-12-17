"""Step 4: Model comparison and tuning (notebooks 4_01, 4_02, 5_01, 5_02)."""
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
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_score, GridSearchCV

X = prepare(train, feats); y = train["class"]; groups = train["id"]
leaky = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
honest = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
models = {
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
    "Decision tree": DecisionTreeClassifier(max_depth=4, random_state=0),
    "Random forest": RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1),
    "Gradient boosting": HistGradientBoostingClassifier(random_state=0),
}
rows = []
for name, model in models.items():
    a_leaky = cross_val_score(model, X, y, cv=leaky, scoring="roc_auc").mean()
    a_honest = cross_val_score(model, X, y, cv=honest, groups=groups, scoring="roc_auc").mean()
    rows.append({"model": name, "AUC leaky": round(a_leaky, 3),
                 "AUC honest": round(a_honest, 3), "gap": round(a_leaky - a_honest, 3)})
print(pd.DataFrame(rows).to_string(index=False))

# Hyperparameter tuning with participant-level folds
grid = GridSearchCV(
    RandomForestClassifier(random_state=0, n_jobs=-1),
    param_grid={"n_estimators": [300], "max_depth": [None, 5, 10], "min_samples_leaf": [1, 5, 10]},
    cv=honest, scoring="roc_auc")
grid.fit(X, y, groups=groups)
print("Best settings:", grid.best_params_, "| AUC:", round(grid.best_score_, 3))
