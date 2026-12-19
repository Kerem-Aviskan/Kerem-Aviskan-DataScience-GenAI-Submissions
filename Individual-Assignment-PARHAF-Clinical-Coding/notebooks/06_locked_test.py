# %% [markdown]
# # NB6: Locked test
#
# ## Aim
# Run every final model **once** on the locked 20% of patients and answer the research question: which approach should a hospital trust, and how much of each score is real understanding?
#
# **Rule:** after this notebook runs, nothing in NB2 to NB5 changes. If something is changed anyway, say so in the essay.
#
# ## Inputs (in `ASS1/data/parhaf/`)
# - `text_versions.parquet`, `locked_test_ids.csv` (NB1, NB2)
# - `tfidf_full.joblib`, `tfidf_noshortcut.joblib` (NB3)
# - `bert_test_probs.csv`, `bert_summary.json` (NB4, downloaded from Colab; skipped if missing)
# - `llm_scores.csv`, `llm_summary.csv` (NB5; skipped if missing)
#
# ## Module links
# - Session 6 seminar, CRISP-DM: the **evaluation** and **deployment** stages
# - Session 10 themes: automation vs augmentation, scale, ethics
# - Parkinson's NB7: the same one-shot locked-test rule
#
# ## Output
# - `results_final.csv`, `per_chapter_f1.csv`, `fig_confusion_final.png`

# %%
import os, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (f1_score, accuracy_score, top_k_accuracy_score,
                             classification_report, ConfusionMatrixDisplay)

MAC_BASE = "/Users/keremaviskan/Desktop/IB2AD/ASS1/data/parhaf/"
BASE = os.environ.get("PARHAF_BASE", MAC_BASE)
if os.path.exists("/content") and "PARHAF_BASE" not in os.environ:
    # On Colab: no Google Drive. NB1 pulls the raw data from Hugging Face, and every file stays
    # on the runtime's own disk. A runtime reset deletes it: just run NB1 and NB2 again.
    BASE = "/content/parhaf/"
DATA = Path(BASE)

tv = pd.read_parquet(DATA / "text_versions.parquet")
locked = set(pd.read_csv(DATA / "locked_test_ids.csv", dtype=str)["id"])
train = tv[tv["split"] == "train"].reset_index(drop=True)
test = tv[tv["split"] == "locked_test"].reset_index(drop=True)
classes = np.array(sorted(train["target"].unique()), dtype=object)
y = test["target"].to_numpy(dtype=object)           # plain numpy labels (pandas 3 stores text as Arrow)

# %% [markdown]
# ## 1. Safety checks before anything is scored
# *Why:* one overlapping patient would make the final numbers dishonest. Fail loudly instead.

# %%
assert set(test["id"]) == locked, "locked test ids do not match NB1's file"
assert not set(train["id"]) & locked, "a locked patient is in the training data"
assert set(test["target"]) <= set(classes), "a test chapter never appears in training"
print("Checks passed | locked test patients:", len(test))

# %% [markdown]
# ## 2. Score every model once
# Macro-F1 also gets a **95% bootstrap interval**: resample the test patients 1,000 times and see how much the score moves. With about 850 patients and 15 chapters, a difference smaller than the interval width is not a real difference.

# %%
rng = np.random.default_rng(0)
boot_idx = [rng.integers(0, len(y), len(y)) for _ in range(1000)]

def evaluate(name, pred, proba=None, cost_note=""):
    pred = np.asarray(pred)
    boots = [f1_score(y[i], pred[i], average="macro") for i in boot_idx]
    return {"model": name,
            "macro_f1": round(f1_score(y, pred, average="macro"), 3),
            "macro_f1_95ci": f"{np.percentile(boots, 2.5):.3f} to {np.percentile(boots, 97.5):.3f}",
            "accuracy": round(accuracy_score(y, pred), 3),
            "top3": round(top_k_accuracy_score(y, proba, k=3, labels=classes), 3) if proba is not None else np.nan,
            "cost_per_letter": cost_note}

results, preds = [], {}

dummy = DummyClassifier(strategy="most_frequent").fit(train[["text_full"]], train["target"])
preds["Baseline"] = dummy.predict(test[["text_full"]])
results.append(evaluate("Baseline (biggest chapter)", preds["Baseline"], cost_note="free"))

for version in ["text_full", "text_noshortcut"]:
    m = joblib.load(DATA / f"tfidf_{version.split('_')[1]}.joblib")
    t0 = time.time()
    proba = m.predict_proba(test[version])
    secs = (time.time() - t0) / len(test)
    assert list(m.classes_) == list(classes)
    preds[f"TF-IDF {version}"] = classes[proba.argmax(1)]
    results.append(evaluate(f"TF-IDF + LR ({version})", preds[f"TF-IDF {version}"], proba,
                            cost_note=f"{secs * 1000:.2f} ms CPU"))

bert_file = DATA / "bert_test_probs.csv"
if bert_file.exists():
    bp = pd.read_csv(bert_file, dtype={"id": str}).set_index("id").loc[test["id"], list(classes)].values
    bs = json.load(open(DATA / "bert_summary.json"))
    preds["BERT"] = classes[bp.argmax(1)]
    dev = bs.get("device", "gpu").upper()
    note = f"{bs['test_seconds_per_letter'] * 1000:.1f} ms {dev}" if "test_seconds_per_letter" in bs else dev
    results.append(evaluate(f"French BERT {bs['chosen']} ({bs['text']}, {bs['truncation']})", preds["BERT"], bp, note))
else:
    print("No bert_test_probs.csv: run NB4's final cell on Colab and download the file to include BERT.")

res = pd.DataFrame(results)
print(res.to_string(index=False))

# %% [markdown]
# ## 3. The shortcut effect on the locked test

# %%
f = res.set_index("model")["macro_f1"]
print("TF-IDF shortcut effect (full minus no-shortcut macro-F1):",
      round(f["TF-IDF + LR (text_full)"] - f["TF-IDF + LR (text_noshortcut)"], 3))
# %% [markdown]
# ### 3b. Is BERT really better than TF-IDF? Paired bootstrap, and where BERT's errors fall
# Two separate 95% intervals that overlap do not test the difference itself. Here we resample the **same** patients for both models and look at the difference directly.
# If the interval of the difference contains 0, the gap is not a real difference.
# We also check whether BERT's errors sit in long letters: BERT reads only the first and last 512 tokens, TF-IDF reads everything.

# %%
if "BERT" in preds:
    pt, pb = preds["TF-IDF text_noshortcut"], preds["BERT"]
    diffs = np.array([f1_score(y[i], pb[i], average="macro") - f1_score(y[i], pt[i], average="macro") for i in boot_idx])
    print(f"BERT minus TF-IDF (no-shortcut) macro-F1: {f1_score(y, pb, average='macro') - f1_score(y, pt, average='macro'):+.3f} "
          f"| 95% CI {np.percentile(diffs, 2.5):+.3f} to {np.percentile(diffs, 97.5):+.3f} | share of resamples with BERT not better: {np.mean(diffs <= 0):.2f}")
    print(f"Same prediction: {np.mean(pb == pt):.1%} | both wrong: {np.mean((pb != y) & (pt != y)):.1%} | at least one right: {np.mean((pb == y) | (pt == y)):.1%}")

    words = test["text_noshortcut"].str.split().str.len()
    length_band = pd.qcut(words, 4, labels=["shortest 25%", "25-50%", "50-75%", "longest 25%"])
    by_length = pd.DataFrame({"band": length_band, "BERT right": pb == y, "TF-IDF right": pt == y}).groupby("band", observed=True).mean().round(3)
    by_length["median words"] = words.groupby(length_band, observed=True).median()
    print(by_length)

# %% [markdown]
# ## 4. LLM vs the other models on the same 100 patients
# The LLM only saw NB5's 100-patient sample, so we compare every model **on those same 100 patients**. The LLM returns a full code; we map it to a chapter and, like NB1, small chapters become OTHER.
#
# *Caution:* with 100 patients and about 15 chapters, macro-F1 is very noisy. Accuracy is the fairer headline here.

# %%
llm_file = DATA / "llm_scores.csv"
if llm_file.exists():
    ls = pd.read_csv(llm_file, dtype={"id": str})
    dry = pd.read_csv(DATA / "llm_summary.csv")["dry_run"].any()
    idx = test.reset_index().set_index("id").loc[ls["id"].unique(), "index"].values
    sub_y = y[idx]
    rows = []
    for name, p in preds.items():
        rows.append({"model": name, "accuracy_100": round(accuracy_score(sub_y, p[idx]), 3),
                     "macro_f1_100": round(f1_score(sub_y, p[idx], average="macro"), 3)})
    for mode, g in ls.groupby("mode"):
        g = g.set_index("id").loc[test["id"].values[idx]]
        llm_pred = np.where(g["pred_chapter"].isin(classes), g["pred_chapter"], "OTHER")
        rows.append({"model": f"LLM {mode}" + (" (DRY RUN, FAKE)" if dry else ""),
                     "accuracy_100": round(accuracy_score(sub_y, llm_pred), 3),
                     "macro_f1_100": round(f1_score(sub_y, llm_pred, average="macro"), 3)})
    llm_cmp = pd.DataFrame(rows)
    print(llm_cmp.to_string(index=False))
    llm_cmp.to_csv(DATA / "results_llm_subset.csv", index=False)
else:
    print("No llm_scores.csv: run NB5 to include the LLM.")

# %% [markdown]
# ## 5. Per-chapter results for the best model
# *Why:* an average hides which chapters a hospital could trust and which it could not.

# %%
full_rows = res[res["model"] != "Baseline (biggest chapter)"]
best_name = full_rows.sort_values("macro_f1", ascending=False).iloc[0]["model"]
key = {"TF-IDF + LR (text_full)": "TF-IDF text_full", "TF-IDF + LR (text_noshortcut)": "TF-IDF text_noshortcut"}.get(best_name, "BERT")
print("Best model on macro-F1:", best_name)
rep = pd.DataFrame(classification_report(y, preds[key], labels=classes, output_dict=True, zero_division=0)).T
per_chapter = rep.loc[classes, ["precision", "recall", "f1-score", "support"]].round(3).sort_values("f1-score")
print(per_chapter)
per_chapter.to_csv(DATA / "per_chapter_f1.csv")

fig, ax = plt.subplots(figsize=(10, 9))
ConfusionMatrixDisplay.from_predictions(y, preds[key], labels=classes, normalize="true",
                                        xticks_rotation=90, values_format=".2f", ax=ax, colorbar=False)
ax.set_title(f"Locked test confusion matrix: {best_name}")
plt.tight_layout(); plt.savefig(DATA / "fig_confusion_final.png", dpi=120); plt.show()

# %% [markdown]
# ## 6. Read 10 errors next to the letter
# *Why:* some "errors" may be defensible (a patient with cancer and pneumonia), others reveal what the model misses.

# %%
wrong = np.where(preds[key] != y)[0][:10]
for i in wrong:
    print(f"\n{test['id'][i]} | true: {y[i]} | predicted: {preds[key][i]}")
    print(test["text_noshortcut"][i][:400])

res.to_csv(DATA / "results_final.csv", index=False)

# %% [markdown]
# ## 7. Deployment recommendation (your own words)
# Answer in one paragraph:
# 1. **Which model** would you give a hospital, judged on no-shortcut macro-F1, top-3, cost per letter and explainability?
# 2. **How** would it be used? Top-3 suggestions to a human coder is augmentation, not automation (Session 10).
# 3. **What must be checked first?** Real patients instead of fictional ones, other hospitals, full codes instead of chapters, GDPR (where the text may be processed), and the risk that AI coding raises payments for the same care.
#
# ## Limitations to state
# - Fictional patients, one country, one language
# - Chapter prediction is much easier than real coding, which assigns several full codes per stay
# - The LLM was tested on 100 patients only
