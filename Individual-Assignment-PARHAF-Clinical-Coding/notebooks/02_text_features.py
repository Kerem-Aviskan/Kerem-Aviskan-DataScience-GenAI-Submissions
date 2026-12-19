# %% [markdown]
# # NB2: Text cleaning and features
#
# ## Aim
# Build the text the models will read, in **two versions**, and fix the TF-IDF settings used in NB3.
#
# | Version | What the model sees | Why |
# |---|---|---|
# | **Full** | All document text, normalised | Realistic input |
# | **No-shortcut** | Same text with document headers, document-type codes and department names removed | Tests whether a model learns medicine or just reads labels such as "COMPTE-RENDU ANATOMO-PATHOLOGIQUE" or "service de pneumologie" |
#
# **In both versions** the patient's own ICD-10 code is removed if a letter mentions it. Otherwise the model could copy the answer.
#
# ## Principle
# Remove what the **document template** adds (headers, type codes, department names), never the **medical content** (symptoms, tests, treatments). This is theory-driven feature engineering (Session 2 seminar): we use domain knowledge to decide what a fair input is.
#
# ## Module links
# - Session 2 seminar: data cleaning, data-driven vs theory-driven feature engineering
# - 2_04: transforms on text columns
# - 6_03: anything learned from data is fitted on training data only (the TF-IDF vocabulary is learned inside NB3's cross-validation)
# - **Beyond the module:** TF-IDF is not in the module notebooks
#
# ## Output (in `ASS1/data/parhaf/`)
# - `text_versions.parquet` (id, split, target, chapter, specialty, text_full, text_noshortcut)
# - `tfidf_config.json`

# %%
import os, re, json, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd

MAC_BASE = "/Users/keremaviskan/Desktop/IB2AD/ASS1/data/parhaf/"
BASE = os.environ.get("PARHAF_BASE", MAC_BASE)
if os.path.exists("/content") and "PARHAF_BASE" not in os.environ:
    # On Colab: no Google Drive. NB1 pulls the raw data from Hugging Face, and every file stays
    # on the runtime's own disk. A runtime reset deletes it: just run NB1 and NB2 again.
    BASE = "/content/parhaf/"
DATA = Path(BASE)

df = pd.read_parquet(DATA / "parhaf_patients.parquet")
test_ids = set(pd.read_csv(DATA / "locked_test_ids.csv", dtype=str)["id"])
df["split"] = np.where(df["id"].isin(test_ids), "locked_test", "train")
print(df["split"].value_counts())

# %% [markdown]
# ## 1. Remove the patient's own ICD-10 code from the text
# *Why:* if a letter literally says "C34.1", predicting the chapter is copying, not reading. We count how often this happens (a data-quality finding), then remove it in **both** versions.

# %%
def code_variants(code):
    code = str(code).upper()
    v = {code}
    if len(code) > 3:
        v.add(code[:3] + "." + code[3:])
    v.add(code[:3])
    return sorted(v, key=len, reverse=True)

def remove_own_code(text, code):
    for v in code_variants(code):
        text = re.sub(r"(?<![A-Za-z0-9])" + re.escape(v) + r"(?![A-Za-z0-9])", " ", text, flags=re.IGNORECASE)
    return text

df["code_in_text"] = [any(re.search(r"(?<![A-Za-z0-9])" + re.escape(v) + r"(?![A-Za-z0-9])", t, re.IGNORECASE)
                          for v in code_variants(c)) for t, c in zip(df["text"], df["icd10"])]
print("Share of patients whose letter mentions their own ICD-10 code:", round(df["code_in_text"].mean(), 3))

# %% [markdown]
# ## 2. Normalise
# Lowercase, unify Unicode, collapse whitespace. **Accents are kept:** "côte" (rib) and "côté" (side) are different words in a French medical letter.

# %%
def normalise(t):
    t = unicodedata.normalize("NFC", str(t)).lower()
    return re.sub(r"\s+", " ", t).strip()

df["text_full"] = [normalise(remove_own_code(t, c)) for t, c in zip(df["text"], df["icd10"])]

# %% [markdown]
# ## 3. Build the no-shortcut version
# Three kinds of template text are removed:
# 1. **Document headers** (the exact header strings stored with each document)
# 2. **Document-type codes** that are not ordinary French words (`anapath`, `crh`, `cro`, `crc`)
# 3. **Department names**: the dataset's own specialty values plus common French names of hospital services
#
# Words like "accouchement" (childbirth) are **not** removed: they are medical content, not template.

# %%
DOC_TYPE_CODES = ["anapath", "crh", "cro", "crc"]
SERVICE_TERMS = [
    "anatomie pathologique", "anatomopathologie", "anatomo-pathologie", "anatomo pathologie",
    "anatomo-pathologique", "anatomopathologique", "anatomo pathologique",
    "cardiologie", "chirurgie cardiaque", "chirurgie cardio-vasculaire", "chirurgie cardiovasculaire",
    "chirurgie thoracique et cardio-vasculaire", "réanimation", "soins intensifs", "soins critiques",
    "chirurgie digestive", "chirurgie viscérale", "gastro-entérologie", "gastroentérologie",
    "hépato-gastro-entérologie", "hépato-gastroentérologie", "hépatologie", "médecine interne",
    "médecine polyvalente", "gériatrie", "gynécologie", "hématologie", "maladies infectieuses",
    "infectiologie", "néphrologie", "neurologie", "obstétrique", "gynécologie-obstétrique", "maternité",
    "oncologie", "oncologie médicale", "cancérologie", "chirurgie orthopédique", "traumatologie",
    "orthopédie", "pédiatrie", "pneumologie", "urologie", "chirurgie urologique", "chrurgie urologique",
    "chirurgie orthopédique et traumatologique", "chirurgie gynécologique", "hématologie clinique",
    "médecine gériatrique", "médecine pédiatrique", "oncologie médicale", "cancérologie adulte",
    "gastro-entérologie et hépatologie", "radiothérapie oncologique",
]
specialty_values = [normalise(s).replace("_", " ") for s in df["specialty"].dropna().unique()]
REMOVE_TERMS = sorted(set(SERVICE_TERMS + specialty_values + DOC_TYPE_CODES), key=len, reverse=True)
TERM_RE = re.compile(r"(?<!\w)(?:service d[eu']\s*|unité d[eu']\s*)?(?:" + "|".join(re.escape(t) for t in REMOVE_TERMS) + r")(?!\w)")

def remove_shortcuts(text_norm, headers):
    for h in sorted({normalise(h) for h in str(headers).split("\n") if h.strip()}, key=len, reverse=True):
        text_norm = text_norm.replace(h, " ")
    text_norm = TERM_RE.sub(" ", text_norm)
    return re.sub(r"\s+", " ", text_norm).strip()

df["text_noshortcut"] = [remove_shortcuts(t, h) for t, h in zip(df["text_full"], df["headers"])]

# %% [markdown]
# ## 4. Check the removal worked
# *Why:* never trust a cleaning step without measuring it. Every removed term should now appear 0 times.

# %%
left = {t: int(df["text_noshortcut"].str.contains(r"(?<!\w)" + re.escape(t) + r"(?!\w)", regex=True).sum())
        for t in REMOVE_TERMS}
print("Removed terms still present (should be empty):", {k: v for k, v in left.items() if v})
before = {t: int(df["text_full"].str.contains(r"(?<!\w)" + re.escape(t) + r"(?!\w)", regex=True).sum())
          for t in REMOVE_TERMS}
print("Most common giveaways before removal:")
print(pd.Series(before).sort_values(ascending=False).head(10))

removed_share = 1 - df["text_noshortcut"].str.len() / df["text_full"].str.len().clip(lower=1)
print("Share of characters removed, median:", round(removed_share.median(), 3))

ex = df.iloc[0]
print("\nFULL:       ", ex["text_full"][:300])
print("NO-SHORTCUT:", ex["text_noshortcut"][:300])

# %% [markdown]
# ## 5. Save the text versions and the TF-IDF settings
# TF-IDF turns each letter into word weights: a word gets a high weight if it is frequent in this letter but rare across letters.
# - `ngram_range (1, 2)`: single words and word pairs, so phrases like "insuffisance cardiaque" count as one feature
# - `min_df 3`: ignore words seen in fewer than 3 letters (mostly typos and names)
# - `max_df 0.9`: ignore words in more than 90% of letters ("patient", "le")
# - `sublinear_tf`: a word said 10 times is not 10 times more important
#
# The vocabulary itself is **learned inside NB3's cross-validation**, so validation letters never shape it.

# %%
cols = ["id", "split", "target", "chapter", "specialty", "icd10", "code_in_text", "text_full", "text_noshortcut"]
df[cols].to_parquet(DATA / "text_versions.parquet", index=False)

tfidf_config = {"ngram_range": [1, 2], "min_df": 3, "max_df": 0.9, "sublinear_tf": True, "max_features": 50000}
json.dump(tfidf_config, open(DATA / "tfidf_config.json", "w"), indent=1)
print("Saved", len(df), "patients")

# %% [markdown]
# ## Conclusion (your own words)
# - How often did letters mention their own ICD-10 code?
# - Which template strings were the most common giveaways, and how much text did the no-shortcut version remove?
