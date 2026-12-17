"""Step 5: A small neural network in PyTorch (notebooks 6_01, 6_02; Session 6 slides 21 to 23)."""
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

import torch, torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

X = prepare(train, feats).values; y = train["class"].values; groups = train["id"].values

# Validation split inside the training set, by participant (20%)
tr, va = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0).split(X, y, groups))
scaler = StandardScaler().fit(X[tr])
Xtr = torch.tensor(scaler.transform(X[tr]), dtype=torch.float32)
Xva = torch.tensor(scaler.transform(X[va]), dtype=torch.float32)
ytr = torch.tensor(y[tr], dtype=torch.float32).unsqueeze(1)
yva = torch.tensor(y[va], dtype=torch.float32).unsqueeze(1)

# One hidden layer (32 neurons), ReLU, dropout against memorising
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(Xtr.shape[1], 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 1))
loss_fn = nn.BCEWithLogitsLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)

history = []
for epoch in range(200):
    model.train(); opt.zero_grad()
    loss = loss_fn(model(Xtr), ytr); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        va_out = model(Xva)
        history.append({"epoch": epoch, "train_loss": loss.item(),
                        "val_loss": loss_fn(va_out, yva).item(),
                        "val_auc": roc_auc_score(y[va], va_out.squeeze().numpy())})
h = pd.DataFrame(history)
best = h.loc[h["val_loss"].idxmin()]
print(h.iloc[[0, 25, 50, 100, 199]].round(3).to_string(index=False))
print("Lowest validation loss: epoch", int(best.epoch), "| val AUC:", round(best.val_auc, 3))

h.plot(x="epoch", y=["train_loss", "val_loss"], title="Training vs validation loss")
plt.savefig(BASE + "../reports/05_loss_curves.png", dpi=150)
plt.show()
