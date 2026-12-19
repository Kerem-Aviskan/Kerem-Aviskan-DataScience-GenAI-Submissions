# %% [markdown]
# # NB3: TF-IDF and shortcut test
#
# ## Aim
# Set the ruler (majority baseline), train the cheap explainable model (TF-IDF + logistic regression), and measure how much of its score depends on shortcuts.
#
# **Training patients only.** 5-fold stratified cross-validation. The locked test waits for NB6.
#
# ## Metrics
# | Metric | Why |
# |---|---|
# | **Macro-F1** (main) | Every chapter counts equally, so small chapters are not ignored (Session 6 seminar: imbalanced data, use macro averages) |
# | Accuracy | Only next to the baseline, to show why it misleads |
# | **Top-3 accuracy** | Business metric: a coding tool suggests 3 options to a human coder |
#
# ## Module links
# - 5_02 hackathon: beat the majority baseline, judge on macro-F1
# - 4_02 logistic regression: regularisation strength `C`
# - 6_03 and Session 6 seminar: imbalanced classes, metric choice, fitting transforms inside the training data only
# - Parkinson's NB3 and NB4: same honest cross-validation logic
#
# ## Output (in `ASS1/data/parhaf/`)
# - `nb3_results.csv`, `nb3_top_words.csv`, `fig_confusion_nb3.png`
# - `tfidf_full.joblib`, `tfidf_noshortcut.joblib` (final models, fitted on all training patients, used once in NB6)

# %%
import os, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.metrics import f1_score, accuracy_score, top_k_accuracy_score, ConfusionMatrixDisplay

MAC_BASE = "/Users/keremaviskan/Desktop/IB2AD/ASS1/data/parhaf/"
BASE = os.environ.get("PARHAF_BASE", MAC_BASE)
if os.path.exists("/content") and "PARHAF_BASE" not in os.environ:
    # On Colab: no Google Drive. NB1 pulls the raw data from Hugging Face, and every file stays
    # on the runtime's own disk. A runtime reset deletes it: just run NB1 and NB2 again.
    BASE = "/content/parhaf/"
DATA = Path(BASE)

tv = pd.read_parquet(DATA / "text_versions.parquet")
train = tv[tv["split"] == "train"].reset_index(drop=True)
y = train["target"].to_numpy(dtype=object)            # plain numpy labels (pandas 3 stores text as Arrow)
classes = np.array(sorted(train["target"].unique()), dtype=object)
cfg = json.load(open(DATA / "tfidf_config.json"))
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
print("Training patients:", len(train), "| classes:", len(classes))
print(train["target"].value_counts())

# %% [markdown]
# ## 1. Baseline: always predict the biggest chapter
# *Why:* this is the score you get for free. A real model only counts if it clearly beats it.

# %%
def scores(y_true, y_pred, proba=None):
    out = {"macro_f1": f1_score(y_true, y_pred, average="macro"),
           "accuracy": accuracy_score(y_true, y_pred)}
    out["top3"] = top_k_accuracy_score(y_true, proba, k=3, labels=classes) if proba is not None else np.nan
    return {k: round(v, 3) for k, v in out.items()}

dummy = DummyClassifier(strategy="most_frequent")
base_pred = cross_val_predict(dummy, train[["text_full"]], y, cv=cv)
results = [{"model": "Baseline (biggest chapter)", "text": "any", **scores(y, base_pred)}]
print(results[-1])

# %% [markdown]
# ## 2. TF-IDF + logistic regression, tuned and evaluated on both text versions
# *Why a Pipeline:* the TF-IDF vocabulary is re-learned inside every fold, so validation letters never shape it (no leakage, 6_03).
#
# *Why `class_weight="balanced"`:* small chapters get more weight, otherwise the model ignores them (6_03, imbalanced classes).
#
# *Tuning:* `C` controls how strongly weights are kept small (4_02). We try 1, 10 and 100 and keep the best macro-F1.
#
# *Honest caveat:* choosing `C` and reporting the score on the same folds flatters the result slightly. The locked test in NB6 is the real verdict (same logic as Parkinson's NB4).

# %%
def make_pipe(C=10):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=tuple(cfg["ngram_range"]), min_df=cfg["min_df"],
                                  max_df=cfg["max_df"], sublinear_tf=cfg["sublinear_tf"],
                                  max_features=cfg["max_features"])),
        ("lr", LogisticRegression(C=C, class_weight="balanced", max_iter=3000)),
    ])

best_models, cv_preds = {}, {}
for version in ["text_full", "text_noshortcut"]:
    t0 = time.time()
    grid = GridSearchCV(make_pipe(), {"lr__C": [1, 10, 100]}, cv=cv, scoring="f1_macro", n_jobs=-1)
    grid.fit(train[version], y)
    best_C = grid.best_params_["lr__C"]
    proba = cross_val_predict(make_pipe(best_C), train[version], y, cv=cv, method="predict_proba", n_jobs=-1)
    pred = classes[proba.argmax(axis=1)]
    cv_preds[version] = pred
    best_models[version] = grid.best_estimator_        # refitted on all training patients
    results.append({"model": f"TF-IDF + LR (C={best_C})", "text": version, **scores(y, pred, proba)})
    print(results[-1], f"| {time.time() - t0:.0f}s")

res = pd.DataFrame(results)
print(res.to_string(index=False))

# %% [markdown]
# ## 3. The shortcut effect
# *How to read it:* the drop from full to no-shortcut text is how much of the score came from template text (headers, department names) rather than medical content.

# %%
full = res[res["text"] == "text_full"].iloc[0]
nos = res[res["text"] == "text_noshortcut"].iloc[0]
for m in ["macro_f1", "accuracy", "top3"]:
    print(f"{m}: full {full[m]} vs no-shortcut {nos[m]} | shortcut effect {round(full[m] - nos[m], 3)}")
res.to_csv(DATA / "nb3_results.csv", index=False)

# %% [markdown]
# ## 4. What did the model learn? Top words per chapter (no-shortcut model)
# *Why:* the heaviest words should be medical ("tumeur", "chimiothérapie" for neoplasms). Names, dates or template words would be a warning sign.

# %%
model = best_models["text_noshortcut"]
vocab = np.array(model.named_steps["tfidf"].get_feature_names_out())
coefs = model.named_steps["lr"].coef_
top = {c: ", ".join(vocab[np.argsort(coefs[i])[::-1][:10]]) for i, c in enumerate(model.named_steps["lr"].classes_)}
top_words = pd.DataFrame({"chapter": list(top.keys()), "top_10_words": list(top.values())})
print(top_words.to_string(index=False))
top_words.to_csv(DATA / "nb3_top_words.csv", index=False)

# %% [markdown]
# ## 5. Which chapters get mixed up?
# Rows are the true chapter, columns the prediction, each row sums to 1. Off-diagonal cells are confusions: ask whether they make medical sense (e.g. respiratory vs infectious).

# %%
fig, ax = plt.subplots(figsize=(10, 9))
ConfusionMatrixDisplay.from_predictions(y, cv_preds["text_noshortcut"], labels=classes, normalize="true",
                                        xticks_rotation=90, values_format=".2f", ax=ax, colorbar=False)
ax.set_title("NB3 cross-validated confusion matrix (no-shortcut text)")
plt.tight_layout(); plt.savefig(DATA / "fig_confusion_nb3.png", dpi=120); plt.show()

# %% [markdown]
# ## 6. Save the final models for NB6
# Both are refitted on **all** training patients with the best `C`. NB6 uses them once on the locked test.

# %%
joblib.dump(best_models["text_full"], DATA / "tfidf_full.joblib")
joblib.dump(best_models["text_noshortcut"], DATA / "tfidf_noshortcut.joblib")
print("Saved tfidf_full.joblib and tfidf_noshortcut.joblib")

# %% [markdown]
# ## Conclusion (your own words)
# - How far above the baseline is TF-IDF + logistic regression on macro-F1?
# - How big is the shortcut effect, and what does that say about the full-text score?
# - Do the top words look medical? Which chapters get confused, and does it make sense?
