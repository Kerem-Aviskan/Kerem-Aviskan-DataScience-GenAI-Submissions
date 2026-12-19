# %% [markdown]
# # NB8: Post-hoc extensions (Mac)
#
# ## Why this notebook exists
# NB6 is the final, one-shot locked test. Its error analysis pointed at two fixable weaknesses:
# 1. **The LLM understands the disease but picks the wrong code** (right label, wrong code; US ICD-10-CM codes; codes from old ICD-10 versions). Fix to test: give it a short list of **candidate codes retrieved from similar training patients** (simple retrieval-augmented generation, RAG).
# 2. **BERT falls behind on long letters** because it reads only 512 tokens. Fix to test: NB7's BERT that reads the whole letter in chunks.
#
# ## Honesty rule (state this in the essay)
# Both ideas came **after** seeing the locked test, so every number here is **post-hoc and exploratory**. NB6's numbers stay the official results. Settings are fixed before running, nothing is tuned on these patients, and each extension is scored once.
#
# ## Inputs (in `ASS1/data/parhaf/`)
# NB1, NB2, NB5 and NB6 files; `bert_chunk_test_probs.csv` from NB7 (part B is skipped if missing).
#
# ## Output
# - `llm_raw_rag.jsonl`, `llm_rag_scores.csv`, `posthoc_llm.csv` (part A)
# - `posthoc_bert_chunks.csv` (part B)

# %%
import os, re, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, accuracy_score, top_k_accuracy_score

MAC_BASE = "/Users/keremaviskan/Desktop/IB2AD/ASS1/data/parhaf/"
DATA = Path(os.environ.get("PARHAF_BASE", MAC_BASE))

# %% [markdown]
# ## Settings (fixed before running)

# %%
DRY_RUN = False             # True: fake answers, no API calls. Set to False for the real run
MODEL = "claude-haiku-5-5"  # same model as NB5
K_NEIGHBOURS = 20           # similar training letters to look at
MAX_CANDIDATES = 15         # at most this many candidate codes in the prompt
PRICE_IN_PER_MTOK, PRICE_OUT_PER_MTOK = 0.10, 0.50

# %% [markdown]
# ## Part A. LLM + retrieved candidate codes
#
# ### A1. Same data, same 100 patients as NB5

# %%
pat = pd.read_parquet(DATA / "parhaf_patients.parquet")
tv = pd.read_parquet(DATA / "text_versions.parquet")[["id", "split", "text_full"]]
df = pat.merge(tv, on="id")
train = df[df["split"] == "train"].reset_index(drop=True)
test = df[df["split"] == "locked_test"]
sample = test.sample(n=100, random_state=42).reset_index(drop=True)      # identical to NB5 (same seed)
nb5 = pd.read_csv(DATA / "llm_scores.csv", dtype={"id": str})
assert set(sample["id"]) == set(nb5["id"]), "sample differs from NB5"

ADMISSION = sorted(train["admission_mode"].dropna().astype(str).unique().tolist())
DISCHARGE = sorted(train["discharge_mode"].dropna().astype(str).unique().tolist())

def cut(text, n=1500):
    w = str(text).split()
    return " ".join(w[:n]) + (" [...]" if len(w) > n else "")

# %% [markdown]
# ### A2. Retrieval: candidate codes from the most similar training letters
# *How:* TF-IDF turns every letter into a word-weight vector; the 20 training letters closest to the new letter (cosine similarity) are its "neighbours". Their codes, most similar first, become the candidates. Only **training** patients are searched, so no test label leaks in.
#
# *Two checks before any API call:*
# - **Candidate recall:** how often is the true code in the list? This is the ceiling for exact-code accuracy with this retrieval.
# - **Retrieval-only baseline:** just take the closest neighbour's code. If the LLM cannot beat this, it adds nothing.

# %%
code_label = train.groupby("icd10")["diag_label"].agg(lambda s: s.mode().iloc[0]).to_dict()
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True, max_features=50000)
X_train = vec.fit_transform(train["text_full"])
X_sample = vec.transform(sample["text_full"])
sims = (X_sample @ X_train.T).toarray()                    # TF-IDF rows are unit length, so this is cosine similarity

def candidates(row_sims):
    out = []
    for j in np.argsort(-row_sims)[:K_NEIGHBOURS]:
        c = train["icd10"].iloc[j]
        if c not in out:
            out.append(c)
    return out[:MAX_CANDIDATES]

cands = [candidates(s) for s in sims]
gold = sample["icd10"].tolist()
print(f"Candidate recall (true code in list): {np.mean([g in c for g, c in zip(gold, cands)]):.2f} | "
      f"true category in list: {np.mean([g[:3] in {x[:3] for x in c} for g, c in zip(gold, cands)]):.2f} | "
      f"mean candidates: {np.mean([len(c) for c in cands]):.1f}")
print(f"Retrieval-only baseline (closest neighbour's code): exact {np.mean([c[0] == g for g, c in zip(gold, cands)]):.2f} | "
      f"category {np.mean([c[0][:3] == g[:3] for g, c in zip(gold, cands)]):.2f}")

# %% [markdown]
# ### A3. The prompt: NB5's zero-shot instruction plus the candidate list
# Only one thing changes from NB5's zero-shot prompt: the candidate list. So any difference from NB5 zero-shot comes from retrieval.

# %%
SYSTEM = "You are an experienced clinical coder in a French hospital. You read hospital documents and fill in the coding record accurately."

def instruction(documents, cand):
    lines = "\n".join(f"- {c}: {code_label[c]}" for c in cand)
    return f"""Read the hospital documents below (in French) and return ONLY a JSON object with exactly these keys:
"primary_diagnosis_code": the ICD-10 code of the main diagnosis, for example "J189",
"primary_diagnosis_label": a short label of that diagnosis in French,
"primary_procedure": the main procedure in a few French words, or null if there was none,
"admission_mode": one of {json.dumps(ADMISSION, ensure_ascii=False)},
"discharge_mode": one of {json.dumps(DISCHARGE, ensure_ascii=False)}.
If the documents do not support a field, use null. Do not invent information.

Candidate codes from similar past patients in this hospital (French CIM-10). Choose one of them if it fits the main diagnosis; otherwise give the correct CIM-10 code yourself:
{lines}

<documents>
{documents}
</documents>"""

def call_llm(messages):
    import anthropic
    client = anthropic.Anthropic()          # uses the `ant auth login` profile (or ANTHROPIC_API_KEY)
    for attempt in range(3):
        try:
            resp = client.messages.create(model=MODEL, max_tokens=1000, thinking={"type": "disabled"},
                                          system=SYSTEM, messages=messages)
            text = "".join(b.text for b in resp.content if b.type == "text")
            return text, resp.usage.input_tokens, resp.usage.output_tokens
        except (TypeError, AttributeError):
            raise
        except Exception as e:
            print("API error, retrying:", e); time.sleep(5 * (attempt + 1))
    return "", 0, 0

def fake_answer(i):
    return json.dumps({"primary_diagnosis_code": cands[i][0], "primary_diagnosis_label": "test", "primary_procedure": None,
                       "admission_mode": None, "discharge_mode": None}), 0, 0

path = DATA / f"llm_raw_rag{'_dryrun' if DRY_RUN else ''}.jsonl"
if DRY_RUN:
    path.unlink(missing_ok=True)
done = {json.loads(l)["id"] for l in open(path)} if path.exists() else set()
with open(path, "a") as f:
    for i, r in sample.iterrows():
        if r["id"] in done:
            continue
        t0 = time.time()
        msgs = [{"role": "user", "content": instruction(cut(r["text_full"]), cands[i])}]
        text, tin, tout = fake_answer(i) if DRY_RUN else call_llm(msgs)
        f.write(json.dumps({"id": r["id"], "mode": "rag", "answer": text, "tokens_in": tin, "tokens_out": tout,
                            "seconds": round(time.time() - t0, 2)}, ensure_ascii=False) + "\n")
        f.flush()
raw_all = [json.loads(l) for l in open(path)]
raw, seen = [], set()
for a in raw_all:                       # the official result is each patient's FIRST answer
    if a["id"] not in seen:
        raw.append(a); seen.add(a["id"])
print("Answers in file:", len(raw_all), "| patients:", len(raw), "| empty:", sum(a["answer"] == "" for a in raw))

# If the file holds a second answer for a patient (the script ran twice by accident), use it as a repeat-run check:
# same model, same prompt, same letter. Does the model give the same code again?
if len(raw_all) > len(raw):
    def code_of(a):
        m = re.search(r'"primary_diagnosis_code"\s*:\s*"?([^",}]*)', a["answer"] or "")
        return re.sub(r"[^A-Z0-9]", "", m.group(1).upper()) if m else ""
    first_code = {a["id"]: code_of(a) for a in raw}
    second = {}
    for a in raw_all:
        if a["id"] in first_code and a is not next(r for r in raw if r["id"] == a["id"]) and a["id"] not in second:
            second[a["id"]] = code_of(a)
    same = np.mean([first_code[i] == c for i, c in second.items()])
    print(f"Repeat-run check: {len(second)} patients answered twice | same code both times: {same:.1%}")

# %% [markdown]
# ### A4. Score exactly like NB5, compare with NB5 on the same 100 patients

# %%
CHAPTERS = [("A00", "B99", "I Infectious"), ("C00", "D48", "II Neoplasms"), ("D50", "D89", "III Blood"),
            ("E00", "E90", "IV Endocrine"), ("F00", "F99", "V Mental"), ("G00", "G99", "VI Nervous"),
            ("H00", "H59", "VII Eye"), ("H60", "H95", "VIII Ear"), ("I00", "I99", "IX Circulatory"),
            ("J00", "J99", "X Respiratory"), ("K00", "K93", "XI Digestive"), ("L00", "L99", "XII Skin"),
            ("M00", "M99", "XIII Musculoskeletal"), ("N00", "N99", "XIV Genitourinary"),
            ("O00", "O99", "XV Pregnancy"), ("P00", "P96", "XVI Perinatal"), ("Q00", "Q99", "XVII Congenital"),
            ("R00", "R99", "XVIII Symptoms"), ("S00", "T98", "XIX Injury"), ("V01", "Y98", "XX External causes"),
            ("Z00", "Z99", "XXI Health factors"), ("U00", "U99", "XXII Special")]
CIM10_FORMAT = re.compile(r"[A-Z]\d{2}(\d{1,3})?(\+\d{1,2})?")

def to_key(code):
    code = str(code)
    return None if len(code) < 3 or not code[0].isalpha() or not code[1:3].isdigit() else (code[0].upper(), int(code[1:3]))

def chapter(code):
    k = to_key(code)
    for lo, hi, label in CHAPTERS:
        if k is not None and to_key(lo) <= k <= to_key(hi):
            return label
    return "INVALID"

def parse(answer):
    m = re.search(r"\{.*\}", answer or "", flags=re.DOTALL)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None

def norm_code(c):          # identical to NB5, so the two are scored the same way
    return re.sub(r"[^A-Z0-9]", "", str(c).upper()) if c not in (None, "") else ""

g_by_id = sample.set_index("id")
cand_by_id = dict(zip(sample["id"], cands))
rows = []
for a in raw:
    g, p = g_by_id.loc[a["id"]], parse(a["answer"])
    pc = norm_code(p.get("primary_diagnosis_code")) if p else ""
    rows.append({"id": a["id"], "mode": "rag", "parsed": p is not None, "gold_code": g["icd10"], "pred_code": pc,
                 "code_exact": pc == g["icd10"], "code_category": pc != "" and pc[:3] == g["icd10"][:3],
                 "chapter_match": pc != "" and chapter(pc) == g["chapter"], "pred_chapter": chapter(pc) if pc else "NONE",
                 "bad_format": pc != "" and not CIM10_FORMAT.fullmatch(pc),
                 "picked_candidate": pc in cand_by_id[a["id"]], "gold_in_candidates": g["icd10"] in cand_by_id[a["id"]],
                 "tokens_in": a["tokens_in"], "tokens_out": a["tokens_out"], "seconds": a["seconds"]})
rag = pd.DataFrame(rows)
rag.to_csv(DATA / "llm_rag_scores.csv", index=False)

cols = ["parsed", "code_exact", "code_category", "chapter_match", "bad_format"]
compare = pd.concat([nb5.groupby("mode")[cols].mean(), rag.groupby("mode")[cols + ["picked_candidate"]].mean()])
compare["tokens_in_per_letter"] = pd.concat([nb5.groupby("mode")["tokens_in"].mean(), rag.groupby("mode")["tokens_in"].mean()]).round(0)
compare["usd_per_letter"] = ((compare["tokens_in_per_letter"] * PRICE_IN_PER_MTOK
                             + pd.concat([nb5.groupby("mode")["tokens_out"].mean(), rag.groupby("mode")["tokens_out"].mean()]) * PRICE_OUT_PER_MTOK) / 1e6).round(5)
compare[cols + ["picked_candidate"]] = compare[cols + ["picked_candidate"]].round(3)
compare["dry_run"] = [False] * (len(compare) - 1) + [DRY_RUN]     # NB5 rows are real; only the RAG row can be a dry run
compare.to_csv(DATA / "posthoc_llm.csv")
print(compare.T)

# Paired view against NB5 zero-shot: which patients changed?
z = nb5[nb5["mode"] == "zero_shot"].set_index("id")["code_exact"]
rr = rag.set_index("id")["code_exact"].reindex(z.index)
print(f"Exact code, same patients: fixed by RAG {int((~z & rr).sum())} | broken by RAG {int((z & ~rr).sum())}")

# %% [markdown]
# ### A5. Read what changed
# *Why:* check whether retrieval fixed the error types from NB5 (right label wrong code, US codes, old-version codes) or just copied the nearest neighbour.

# %%
nb5_z = nb5[nb5["mode"] == "zero_shot"].set_index("id")
for _, r in rag.iterrows():
    old = nb5_z.loc[r["id"], "pred_code"]
    if str(old) != r["pred_code"]:
        print(f"{r['id']}: gold {r['gold_code']} | NB5 zero-shot {old} -> RAG {r['pred_code']} | "
              f"gold in candidates: {r['gold_in_candidates']}")

# %% [markdown]
# ## Part B. BERT that reads the whole letter (from NB7)

# %%
tvb = pd.read_parquet(DATA / "text_versions.parquet")
tr_b, te_b = tvb[tvb["split"] == "train"], tvb[tvb["split"] == "locked_test"].reset_index(drop=True)
classes = np.array(sorted(tr_b["target"].unique()), dtype=object)
y = te_b["target"].to_numpy(dtype=object)
chunk_file = DATA / "bert_chunk_test_probs.csv"

if chunk_file.exists():
    def load(f):
        return pd.read_csv(DATA / f, dtype={"id": str}).set_index("id").loc[te_b["id"], list(classes)].values
    p_ht, p_ch = load("bert_test_probs.csv"), load("bert_chunk_test_probs.csv")
    import joblib
    p_tf = joblib.load(DATA / "tfidf_noshortcut.joblib").predict_proba(te_b["text_noshortcut"])
    preds = {"TF-IDF no-shortcut": classes[p_tf.argmax(1)], "BERT head_tail (NB4)": classes[p_ht.argmax(1)],
             "BERT whole letter (NB7)": classes[p_ch.argmax(1)]}
    probs = {"TF-IDF no-shortcut": p_tf, "BERT head_tail (NB4)": p_ht, "BERT whole letter (NB7)": p_ch}
    rows = [{"model": k, "macro_f1": round(f1_score(y, v, average="macro"), 3), "accuracy": round(accuracy_score(y, v), 3),
             "top3": round(top_k_accuracy_score(y, probs[k], k=3, labels=classes), 3)} for k, v in preds.items()]
    res_b = pd.DataFrame(rows)

    rng = np.random.default_rng(0)
    boot = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
    a, b = preds["BERT whole letter (NB7)"], preds["BERT head_tail (NB4)"]
    d = np.array([f1_score(y[i], a[i], average="macro") - f1_score(y[i], b[i], average="macro") for i in boot])
    print(res_b.to_string(index=False))
    print(f"Whole letter minus head_tail macro-F1: {f1_score(y, a, average='macro') - f1_score(y, b, average='macro'):+.3f} "
          f"| 95% CI {np.percentile(d, 2.5):+.3f} to {np.percentile(d, 97.5):+.3f}")

    words = te_b["text_noshortcut"].str.split().str.len()
    band = pd.qcut(words, 4, labels=["shortest 25%", "25-50%", "50-75%", "longest 25%"])
    by_len = pd.DataFrame({"band": band, **{k: v == y for k, v in preds.items()}}).groupby("band", observed=True).mean().round(3)
    by_len["median words"] = words.groupby(band, observed=True).median()
    print(by_len)
    res_b.to_csv(DATA / "posthoc_bert_chunks.csv", index=False)
else:
    print("No bert_chunk_test_probs.csv yet: run NB7 on Colab and unzip bert_chunk_outputs.zip here.")

# %% [markdown]
# ## What to write (your own words)
# - Did retrieval close the gap between "right disease" and "right code"? Compare exact-code accuracy with NB5 zero-shot, with the retrieval-only baseline, and with the candidate-recall ceiling.
# - Did reading the whole letter help BERT, and only on long letters?
# - Both results are post-hoc: they suggest what to test next on fresh data, they are not final scores.