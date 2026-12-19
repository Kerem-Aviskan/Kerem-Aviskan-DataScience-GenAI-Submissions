# %% [markdown]
# # NB1: Load, EDA and split
#
# ## Aim
# Turn PARHAF into one clean table (one row per patient), check whether the ICD-10 chapter target is viable, and lock away 20% of patients as the final test set.
#
# ## Why this notebook comes first
# Everything later depends on two answers from here: **is there enough data per chapter?** (the feasibility gate) and **which patients are locked away?** (so no later choice can peek at them).
#
# ## Module links
# - 2_01 to 2_04: pandas, nested data, calculated columns
# - 2_05 and 3_0X: EDA and statistical EDA
# - Session 6 seminar: data understanding comes before modelling (CRISP-DM)
#
# ## Output (in `ASS1/data/parhaf/`)
# - `parhaf_patients.parquet`: one row per patient
# - `locked_test_ids.csv`: the locked 20% of patients
# - `chapter_counts.csv`, `fig_chapters.png`, `fig_words.png`
#
# **Run once:** `pip install datasets pandas pyarrow matplotlib scikit-learn`

# %%
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datasets import load_dataset
from sklearn.model_selection import train_test_split

MAC_BASE = "/Users/keremaviskan/Desktop/IB2AD/ASS1/data/parhaf/"   # same pattern as the Parkinson's project
BASE = os.environ.get("PARHAF_BASE", MAC_BASE)
if os.path.exists("/content") and "PARHAF_BASE" not in os.environ:
    # On Colab: no Google Drive. NB1 pulls the raw data from Hugging Face, and every file stays
    # on the runtime's own disk. A runtime reset deletes it: just run NB1 and NB2 again.
    BASE = "/content/parhaf/"
DATA = Path(BASE); DATA.mkdir(parents=True, exist_ok=True)

# Raw data comes from Hugging Face; DATA above is only where our outputs are saved
PARHAF_ID = "HealthDataHub/PARHAF"
# Pin the exact dataset version (Hugging Face commit), so the data and the locked test set never change under us
PARHAF_REVISION = "60426ccdbbbb335e0281f2e5c236b89100ffbd42"   # last modified 9 Jun 2026

# %% [markdown]
# ## 1. Load the data
# *Why:* PARHAF is stored on Hugging Face. `load_dataset` downloads it once and caches it. `revision` pins one exact version.

# %%
ds = load_dataset(PARHAF_ID, revision=PARHAF_REVISION)
print(ds)                      # shows which splits exist
split = list(ds.keys())[0]     # version 1.0 releases only one split
raw = ds[split]
print(raw.column_names)

# %% [markdown]
# ## 2. Flatten: one row per patient
# *Why:* each record is nested (a scenario dictionary and a dictionary of document lists). Models need flat columns.
#
# `pick` finds a column by the words in its name, so the code still works if the exact nesting differs slightly from the dataset card.

# %%
sc = pd.json_normalize(raw["suggested_scenario"])
print("Scenario columns:", sc.columns.tolist())

def first(x):
    """Some fields are stored as lists (e.g. the diagnosis code): keep the first item."""
    if isinstance(x, (list, tuple, np.ndarray)):
        return x[0] if len(x) else None
    return x

def pick(*options):
    """First column whose name contains all words of one option; empty column if none matches."""
    for words in options:
        for c in sc.columns:
            if all(w in c for w in words):
                return sc[c].map(first)
    return pd.Series([None] * len(sc))

def doc_list(d):
    """One patient's documents as a list of dicts. PARHAF stores them as a dict of lists:
    {"type": [...], "header": [...], "text": [...]}, one item per document."""
    if isinstance(d, dict):
        n = len(d.get("text") or [])
        return [{k: (v[i] if v is not None and i < len(v) else None) for k, v in d.items()} for i in range(n)]
    return list(d)

docs = [doc_list(d) for d in raw["documents"]]
df = pd.DataFrame({
    "id":             [str(i) for i in raw["id"]],
    "specialty":      raw["specialty"],
    "pool":           raw["pool"],
    "icd10":          pick(["primary_diagnosis", "code"], ["primary_diagnosis"]).astype(str),
    "diag_label":     pick(["primary_diagnosis", "description"]),
    "proc_code":      pick(["primary_procedure", "code"], ["primary_procedure"]),
    "proc_label":     pick(["primary_procedure", "description"]),
    "admission_mode": pick(["admission_mode"]),
    "discharge_mode": pick(["discharge_mode"]),
    "sex":            pick(["sex"]),
    "age":            pick(["age", "value"], ["age"]),
    "n_docs":         [len(d) for d in docs],
    "doc_types":      ["|".join(str(x.get("type") or "") for x in d) for d in docs],
    "headers":        ["\n".join(str(x.get("header") or "") for x in d) for d in docs],
    "text":           ["\n\n".join(str(x.get("text") or "") for x in d) for d in docs],
})
df["icd10"] = df["icd10"].str.upper().str.replace(".", "", regex=False).str.replace(" ", "", regex=False)
df["words"] = df["text"].str.split().str.len()
print(df.shape)
df.head()

# %% [markdown]
# ## 3. Map ICD-10 codes to chapters
# *Why:* there are thousands of full codes and most appear only once or twice. Chapters group them into about 20 disease groups, so each class has enough examples.
#
# *Careful:* the first letter is **not** the chapter. C00 to D48 are neoplasms, but D50 to D89 are blood diseases. So we map by range.

# %%
CHAPTERS = [  # (first code, last code, label)
    ("A00", "B99", "I Infectious"),         ("C00", "D48", "II Neoplasms"),
    ("D50", "D89", "III Blood"),            ("E00", "E90", "IV Endocrine"),
    ("F00", "F99", "V Mental"),             ("G00", "G99", "VI Nervous"),
    ("H00", "H59", "VII Eye"),              ("H60", "H95", "VIII Ear"),
    ("I00", "I99", "IX Circulatory"),       ("J00", "J99", "X Respiratory"),
    ("K00", "K93", "XI Digestive"),         ("L00", "L99", "XII Skin"),
    ("M00", "M99", "XIII Musculoskeletal"), ("N00", "N99", "XIV Genitourinary"),
    ("O00", "O99", "XV Pregnancy"),         ("P00", "P96", "XVI Perinatal"),
    ("Q00", "Q99", "XVII Congenital"),      ("R00", "R99", "XVIII Symptoms"),
    ("S00", "T98", "XIX Injury"),           ("V01", "Y98", "XX External causes"),
    ("Z00", "Z99", "XXI Health factors"),   ("U00", "U99", "XXII Special"),
]

def to_key(code):
    """'C341' -> ('C', 34). None if the code is malformed."""
    code = str(code)
    if len(code) < 3 or not code[0].isalpha() or not code[1:3].isdigit():
        return None
    return (code[0].upper(), int(code[1:3]))

def chapter(code):
    k = to_key(code)
    if k is None:
        return "INVALID"
    for lo, hi, label in CHAPTERS:
        if to_key(lo) <= k <= to_key(hi):
            return label
    return "INVALID"

df["chapter"] = df["icd10"].apply(chapter)
print("Invalid codes:", (df["chapter"] == "INVALID").sum())
print(df.loc[df["chapter"] == "INVALID", ["id", "icd10"]].head())

# %% [markdown]
# ## 4. EDA
# *Why:* before any model, know the class balance, the letter lengths and whether an easy shortcut exists.

# %%
counts = df["chapter"].value_counts()
print(counts)
counts.to_csv(DATA / "chapter_counts.csv")
ax = counts.plot(kind="barh", figsize=(7, 6), title="Patients per ICD-10 chapter")
ax.invert_yaxis(); plt.tight_layout(); plt.savefig(DATA / "fig_chapters.png", dpi=120); plt.show()

# %%
print(df["n_docs"].value_counts().sort_index())
print(df["words"].describe().round(0))
df["words"].plot(kind="hist", bins=50, title="Words per patient (all documents joined)")
plt.tight_layout(); plt.savefig(DATA / "fig_words.png", dpi=120); plt.show()

# A French BERT reads about 512 tokens, which is roughly 350 to 400 words
print("Share of patients over 400 words:", round((df["words"] > 400).mean(), 3))

# %%
# Shortcut preview: if a specialty maps almost entirely to one chapter,
# a model could learn 'which department wrote this' instead of 'what disease is this'.
xt = pd.crosstab(df["specialty"], df["chapter"])
share_top = (xt.max(axis=1) / xt.sum(axis=1)).sort_values(ascending=False)
print("Share of each specialty's patients in its single most common chapter:")
print(share_top.round(2))

# %% [markdown]
# ## 5. Feasibility gate
# **Rule:** the project is a GO if at least 8 chapters have 30 or more patients each.
#
# *Why 30:* with a 20% locked test, a chapter with 30 patients leaves about 6 test patients. Below that, per-chapter scores are too noisy to interpret.

# %%
MIN_PATIENTS = 30
viable = counts[(counts >= MIN_PATIENTS) & (counts.index != "INVALID")]
print(f"Chapters with >= {MIN_PATIENTS} patients: {len(viable)}")
print(f"Patients covered by them: {viable.sum()} of {len(df)} ({viable.sum() / len(df):.1%})")
print("GO" if len(viable) >= 8 else "NO-GO: rethink the target or stay with Parkinson's")

# %% [markdown]
# ## 6. Final target and locked split
# - Chapters below the threshold are merged into **OTHER** (a decision to justify in the essay).
# - **One row is one patient**, so a stratified split by row is already a patient-level split.
# - The 20% locked test is saved and not touched again until NB6. Re-running is safe: `random_state=42` gives the same patients.

# %%
df = df[df["chapter"] != "INVALID"].copy()
df["target"] = np.where(df["chapter"].isin(viable.index), df["chapter"], "OTHER")
print(df["target"].value_counts())

train_ids, test_ids = train_test_split(
    df["id"], test_size=0.2, stratify=df["target"], random_state=42)

pd.Series(sorted(test_ids), name="id").to_csv(DATA / "locked_test_ids.csv", index=False)
df.to_parquet(DATA / "parhaf_patients.parquet", index=False)
print("Train patients:", len(train_ids), "| Locked test patients:", len(test_ids))

# %% [markdown]
# ## Conclusion (write in your own words after running)
# - How many chapters passed the gate, and what share of patients do they cover?
# - How long are the letters compared with the BERT budget?
# - Does any specialty map almost entirely to one chapter? (This is the shortcut risk for NB3.)
