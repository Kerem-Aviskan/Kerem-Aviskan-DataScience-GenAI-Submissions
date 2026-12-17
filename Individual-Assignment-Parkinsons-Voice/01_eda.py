"""Step 1: Exploratory data analysis (module notebooks 2_05, 3_0X).
Creates the locked test set (20% of participants) before any analysis."""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency
from sklearn.model_selection import train_test_split

import os
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "")  # data folder next to this script
DATA = BASE + "raw/uci470_istanbul/pd_speech_features.csv"

df = pd.read_csv(DATA, header=1)
banner = pd.read_csv(DATA, header=None, nrows=1).iloc[0]
print(df.shape)

# What does one row represent?
print("Participants:", df["id"].nunique())
print("Recordings per participant:", df.groupby("id").size().value_counts().to_dict())
print("Participants with more than one label:", (df.groupby("id")["class"].nunique() > 1).sum())

# Exact duplicate rows
dups = df.duplicated()
print("Duplicate rows:", dups.sum(), "| participant:", df.loc[dups, "id"].tolist())
df = df.drop_duplicates().reset_index(drop=True)
print("After cleaning:", df.shape)

# Locked test set: 20% of participants, split by person, stratified by class
people = df.groupby("id")[["class", "gender"]].first().reset_index()
train_ids, test_ids = train_test_split(people["id"], test_size=0.2, stratify=people["class"], random_state=42)
pd.Series(test_ids, name="id").to_csv(BASE + "locked_test_ids.csv", index=False)
train = df[df["id"].isin(train_ids)].copy()
p_train = people[people["id"].isin(train_ids)]
print("Train:", train["id"].nunique(), "participants,", len(train), "recordings")
print("Locked test:", len(test_ids), "participants")

# Class balance (participant level)
print(p_train["class"].value_counts(normalize=True).round(3))

# Sex as a confounder
tab = pd.crosstab(p_train["gender"].map({0: "female", 1: "male"}),
                  p_train["class"].map({0: "healthy", 1: "Parkinson's"}))
print(tab)
chi2, p, dof, _ = chi2_contingency(tab)
print(f"chi2 = {chi2:.2f}, p = {p:.4f}")
train["F0_Hz"] = 1 / train["meanPeriodPulses"]   # pitch = 1 / mean period
print(train.groupby(train["gender"].map({0: "female", 1: "male"}))["F0_Hz"].median().round(0))

# Missing and constant values
X = train.drop(columns=["id", "gender", "class", "F0_Hz"])
print("Number of features:", X.shape[1])
print("Missing values:", X.isna().sum().sum())
print("Constant columns:", (X.nunique() == 1).sum())

# Feature families from the banner row
families = banner.ffill().iloc[2:-1]
families.index = X.columns
print(families.value_counts())

# Near-duplicate feature pairs
corr = X.corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
print("Feature pairs with |r| > 0.95:", int((upper > 0.95).sum().sum()))

# Six baseline features at participant level (each person counted once)
cols = ["PPE", "DFA", "RPDE", "locPctJitter", "locShimmer", "meanHarmToNoiseHarmonicity"]
person_means = train.groupby("id")[cols + ["class"]].mean()
fig, axes = plt.subplots(2, 3, figsize=(12, 7))
for ax, c in zip(axes.flat, cols):
    person_means.boxplot(column=c, by="class", ax=ax)
    ax.set_title(c)
    ax.set_xlabel("0 = healthy, 1 = Parkinson's")
plt.suptitle("")
plt.tight_layout()
plt.savefig(BASE + "../reports/01_baseline_boxplots.png", dpi=150)
plt.show()
