# %% [markdown]
# # NB5: LLM extraction
#
# ## Aim
# Give an LLM one patient's hospital documents and ask it to fill in the coding record. Compare its answers with PARHAF's true record, field by field.
#
# | Field | Scoring |
# |---|---|
# | Primary diagnosis code | Exact ICD-10 code / same 3-character category / same chapter |
# | Admission mode, discharge mode | Exact match with the record (the allowed values are given in the prompt) |
# | Primary procedure | Saved next to the true procedure for manual review (free text cannot be matched automatically) |
# | **Hallucination** | Returned a code that is not a valid ICD-10 format or range |
#
# ## Experiments
# - **Zero-shot:** instruction only
# - **Few-shot:** the same instruction plus 3 worked examples taken from **training patients only**
# - **Cost and time:** tokens and seconds logged for every call
#
# ## Sample
# 100 patients drawn from the **locked test** with a fixed seed. *Why this is allowed:* the LLM is not trained on them, and the prompts are fixed before any scoring. Nothing in NB3 or NB4 is tuned on these answers.
#
# ## Governance note for the essay
# With real patients, letters could not be sent to a commercial API under GDPR. PARHAF is fictional, which is what makes this experiment possible. In a real hospital the model would have to run inside the hospital.
#
# ## Module links
# - 7_X and 8_01: an LLM is a much larger transformer than the BERT in NB4
# - Session 10 themes: automation vs augmentation, ethics, domain factors
# - **Beyond the module:** prompting and structured extraction
#
# ## Setup
# 1. `pip install -U anthropic`
# 2. Sign in once in Terminal with `ant auth login`, or put your API key in an environment variable, **never in this file**: in Terminal `export ANTHROPIC_API_KEY=...`, on Colab use the key icon (Secrets).
# 3. Keep `DRY_RUN = True` for a first run: it tests the whole pipeline with fake answers and costs nothing.
#
# ## Output (in `ASS1/data/parhaf/`)
# - `llm_raw_zero_shot.jsonl`, `llm_raw_few_shot.jsonl` (every raw answer, so re-running never pays twice; dry runs write separate `_dryrun` files)
# - `llm_scores.csv` (one row per patient and mode), `llm_summary.csv`

# %%
import os, re, json, time, random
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

# %% [markdown]
# ## Settings

# %%
DRY_RUN = False                        # True: fake answers, no API calls, no cost. Set to False for the real run
MODEL = "claude-haiku-5-5"             # check the current model names in your Anthropic console
SAMPLE_N = 100
SEED = 42
MAX_WORDS = 1500                       # long letters are cut to control cost (state this in the essay)
PRICE_IN_PER_MTOK = 0.10               # from the provider's pricing page (USD per million input tokens)
PRICE_OUT_PER_MTOK = 0.50              # same for output tokens
print("DRY_RUN:", DRY_RUN, "| model:", MODEL)

# %% [markdown]
# ## 1. Data
# Letters come from NB2's `text_full` (the patient's own ICD-10 code already removed, otherwise the task is copying). True answers come from NB1's record.

# %%
pat = pd.read_parquet(DATA / "parhaf_patients.parquet")
tv = pd.read_parquet(DATA / "text_versions.parquet")[["id", "split", "text_full"]]
df = pat.merge(tv, on="id")
train = df[df["split"] == "train"]
test = df[df["split"] == "locked_test"]
sample = test.sample(n=min(SAMPLE_N, len(test)), random_state=SEED).reset_index(drop=True)

ADMISSION = sorted(train["admission_mode"].dropna().astype(str).unique().tolist())
DISCHARGE = sorted(train["discharge_mode"].dropna().astype(str).unique().tolist())
print("Sample:", len(sample), "| admission values:", ADMISSION, "| discharge values:", DISCHARGE)

def cut(text, n=MAX_WORDS):
    w = str(text).split()
    return " ".join(w[:n]) + (" [...]" if len(w) > n else "")

# %% [markdown]
# ## 2. The prompt (fixed before scoring)
# *Design choices:* a clear role, an exact JSON format, the allowed values for the two mode fields, and an explicit instruction to use null instead of guessing. That last line targets hallucination directly.

# %%
SYSTEM = "You are an experienced clinical coder in a French hospital. You read hospital documents and fill in the coding record accurately."

def instruction(documents):
    return f"""Read the hospital documents below (in French) and return ONLY a JSON object with exactly these keys:
"primary_diagnosis_code": the ICD-10 code of the main diagnosis, for example "J189",
"primary_diagnosis_label": a short label of that diagnosis in French,
"primary_procedure": the main procedure in a few French words, or null if there was none,
"admission_mode": one of {json.dumps(ADMISSION, ensure_ascii=False)},
"discharge_mode": one of {json.dumps(DISCHARGE, ensure_ascii=False)}.
If the documents do not support a field, use null. Do not invent information.

<documents>
{documents}
</documents>"""

def gold_json(r):
    return json.dumps({"primary_diagnosis_code": r["icd10"], "primary_diagnosis_label": r["diag_label"],
                       "primary_procedure": r["proc_label"], "admission_mode": r["admission_mode"],
                       "discharge_mode": r["discharge_mode"]}, ensure_ascii=False)

# Few-shot examples: 3 training patients from the 3 most common chapters, shorter letters to save cost
top3 = train["target"].value_counts().index[:3]
examples = [train[train["target"] == c].sort_values("words").iloc[len(train[train["target"] == c]) // 2] for c in top3]
FEW_SHOT = []
for r in examples:
    FEW_SHOT += [{"role": "user", "content": instruction(cut(r["text_full"], 600))},
                 {"role": "assistant", "content": gold_json(r)}]
print("Few-shot example chapters:", list(top3))

# %% [markdown]
# ## 3. Calling the model
# Every answer is appended to a file immediately. If the run stops halfway, re-running skips the patients already done, so you never pay twice.
#
# *Note:* the current SDK (anthropic 2.x) does not accept `temperature` for this model, so answers may vary slightly between runs. Reproducibility comes from saving every raw answer in the `.jsonl` files.

# %%
def fake_answer(r):
    """DRY_RUN only: a plausible answer so the whole pipeline can be tested for free."""
    rng = random.Random(str(r["id"]))
    code = r["icd10"] if rng.random() < 0.5 else (r["icd10"][:3] + "9" if rng.random() < 0.6 else "Q999X")
    return json.dumps({"primary_diagnosis_code": code, "primary_diagnosis_label": "test",
                       "primary_procedure": None, "admission_mode": rng.choice(ADMISSION or [None]),
                       "discharge_mode": r["discharge_mode"]}, ensure_ascii=False), 0, 0

def call_llm(messages):
    import anthropic
    client = anthropic.Anthropic()          # uses the `ant auth login` profile (or ANTHROPIC_API_KEY)
    for attempt in range(3):
        try:
            resp = client.messages.create(model=MODEL, max_tokens=1000,
                                          thinking={"type": "disabled"},   # direct extraction, no reasoning step
                                          system=SYSTEM, messages=messages)
            # pick the text block by type, not by position
            text = "".join(b.text for b in resp.content if b.type == "text")
            return text, resp.usage.input_tokens, resp.usage.output_tokens
        except (TypeError, AttributeError):
            raise          # code error: stop at once, retrying will not help
        except Exception as e:
            print("API error, retrying:", e); time.sleep(5 * (attempt + 1))
    return "", 0, 0

def run(mode):
    path = DATA / f"llm_raw_{mode}{'_dryrun' if DRY_RUN else ''}.jsonl"
    done = {json.loads(l)["id"] for l in open(path)} if path.exists() else set()
    with open(path, "a") as f:
        for _, r in sample.iterrows():
            if r["id"] in done:
                continue
            msgs = (FEW_SHOT if mode == "few_shot" else []) + [{"role": "user", "content": instruction(cut(r["text_full"]))}]
            t0 = time.time()
            text, tin, tout = fake_answer(r) if DRY_RUN else call_llm(msgs)
            f.write(json.dumps({"id": r["id"], "mode": mode, "answer": text, "tokens_in": tin,
                                "tokens_out": tout, "seconds": round(time.time() - t0, 2)}, ensure_ascii=False) + "\n")
    return [json.loads(l) for l in open(path)]

if DRY_RUN:   # dry-run answers live in their own files and are rebuilt every time, so they never mix with real ones
    for m in ["zero_shot", "few_shot"]:
        (DATA / f"llm_raw_{m}_dryrun.jsonl").unlink(missing_ok=True)

raw = run("zero_shot") + run("few_shot")
print("Answers:", len(raw))

# %% [markdown]
# ## 4. Scoring
# Chapter mapping is the same as NB1 (by range, not first letter).

# %%
CHAPTERS = [("A00", "B99", "I Infectious"), ("C00", "D48", "II Neoplasms"), ("D50", "D89", "III Blood"),
            ("E00", "E90", "IV Endocrine"), ("F00", "F99", "V Mental"), ("G00", "G99", "VI Nervous"),
            ("H00", "H59", "VII Eye"), ("H60", "H95", "VIII Ear"), ("I00", "I99", "IX Circulatory"),
            ("J00", "J99", "X Respiratory"), ("K00", "K93", "XI Digestive"), ("L00", "L99", "XII Skin"),
            ("M00", "M99", "XIII Musculoskeletal"), ("N00", "N99", "XIV Genitourinary"),
            ("O00", "O99", "XV Pregnancy"), ("P00", "P96", "XVI Perinatal"), ("Q00", "Q99", "XVII Congenital"),
            ("R00", "R99", "XVIII Symptoms"), ("S00", "T98", "XIX Injury"), ("V01", "Y98", "XX External causes"),
            ("Z00", "Z99", "XXI Health factors"), ("U00", "U99", "XXII Special")]

def to_key(code):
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

def parse(answer):
    m = re.search(r"\{.*\}", answer or "", flags=re.DOTALL)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None

def norm_code(c):
    return re.sub(r"[^A-Z0-9]", "", str(c).upper()) if c not in (None, "") else ""

def same(a, b):
    return str(a).strip().lower() == str(b).strip().lower() if a is not None and b is not None else False

gold = sample.set_index("id")
rows = []
for a in raw:
    g, p = gold.loc[a["id"]], parse(a["answer"])
    pc = norm_code(p.get("primary_diagnosis_code")) if p else ""
    rows.append({
        "id": a["id"], "mode": a["mode"], "parsed": p is not None, "gold_code": g["icd10"], "pred_code": pc,
        "code_exact": pc == g["icd10"], "code_category": pc[:3] == g["icd10"][:3] and pc != "",
        "chapter_match": pc != "" and chapter(pc) == g["chapter"],
        "pred_chapter": chapter(pc) if pc else "NONE", "gold_chapter": g["chapter"],
        "null_code": p is not None and pc == "", "hallucinated_code": pc != "" and chapter(pc) == "INVALID",
        "admission_match": same(p.get("admission_mode") if p else None, g["admission_mode"]),
        "discharge_match": same(p.get("discharge_mode") if p else None, g["discharge_mode"]),
        "pred_procedure": p.get("primary_procedure") if p else None, "gold_procedure": g["proc_label"],
        "pred_label": p.get("primary_diagnosis_label") if p else None, "gold_label": g["diag_label"],
        "tokens_in": a["tokens_in"], "tokens_out": a["tokens_out"], "seconds": a["seconds"]})
sc = pd.DataFrame(rows)
sc.to_csv(DATA / "llm_scores.csv", index=False)

# %% [markdown]
# ### 4b. Stricter hallucination check
# The check above only looks at the first 3 characters, so it misses codes such as `S32014A` (a US ICD-10-CM code, not the French CIM-10 used by PARHAF).
# The format rule is built from PARHAF's own true codes, which include French extensions such as `C259+8` and `I21400`:
# letter + 2 digits, then up to 3 digits, then an optional `+` and 1-2 digits.
# - `bad_format`: the code breaks this format, so it is a hallucinated code
# - `unseen_category`: the 3-character category never appears in the training codes, so it needs a manual check (not counted as hallucination)
#
# *Limit:* a code can have a valid format and still not exist. Only the official CIM-10 list (ATIH) could catch that, so `bad_format` is a lower bound on hallucination.

# %%
CIM10_FORMAT = re.compile(r"[A-Z]\d{2}(\d{1,3})?(\+\d{1,2})?")
train_categories = set(train["icd10"].astype(str).str[:3])

pc = sc["pred_code"].fillna("").astype(str)
sc["bad_format"] = (pc != "") & ~pc.apply(lambda c: bool(CIM10_FORMAT.fullmatch(c)))
sc["unseen_category"] = (pc != "") & ~sc["bad_format"] & ~pc.str[:3].isin(train_categories)
sc["hallucinated_code"] = sc["hallucinated_code"] | sc["bad_format"]    # old range check OR new format check
sc.to_csv(DATA / "llm_scores.csv", index=False)

print(sc.loc[sc["bad_format"], ["id", "mode", "gold_code", "pred_code"]])
print(sc.loc[sc["unseen_category"], ["id", "mode", "gold_code", "pred_code"]])
# %% [markdown]
# ## 5. Results: zero-shot vs few-shot

# %%
metrics = ["parsed", "code_exact", "code_category", "chapter_match", "null_code", "hallucinated_code",
           "bad_format", "unseen_category", "admission_match", "discharge_match"]
summary = sc.groupby("mode")[metrics].mean().round(3)
summary["n"] = sc.groupby("mode").size()
summary["tokens_in_per_letter"] = sc.groupby("mode")["tokens_in"].mean().round(0)
summary["tokens_out_per_letter"] = sc.groupby("mode")["tokens_out"].mean().round(0)
summary["seconds_per_letter"] = sc.groupby("mode")["seconds"].mean().round(2)
if PRICE_IN_PER_MTOK and PRICE_OUT_PER_MTOK:
    summary["usd_per_letter"] = ((summary["tokens_in_per_letter"] * PRICE_IN_PER_MTOK
                                  + summary["tokens_out_per_letter"] * PRICE_OUT_PER_MTOK) / 1e6).round(5)
summary["dry_run"] = DRY_RUN
summary.to_csv(DATA / "llm_summary.csv")
print(summary.T)

# %% [markdown]
# ## 6. Read the mistakes yourself
# *Why:* a percentage hides the type of error. Sort these 10 by hand: wrong chapter, right disease but too specific or too vague, invented code, missed negation ("pas de..."), or a procedure mix-up.

# %%
wrong = sc[(sc["mode"] == "few_shot") & (~sc["code_exact"])].head(10)
for _, w in wrong.iterrows():
    print(f"{w['id']}: gold {w['gold_code']} ({w['gold_label']}) | pred {w['pred_code']} ({w['pred_label']}) | "
          f"procedure gold: {w['gold_procedure']} | pred: {w['pred_procedure']}")

# %% [markdown]
# ## Conclusion (your own words)
# - Which field does the LLM get right most often, and which least?
# - Does few-shot help, and by how much?
# - How often does it invent a code, and what would that mean for a hospital's billing?
# - Compare with the published benchmark: GPT-4 matched only 33.9% of ICD-10-CM codes exactly (Soroush et al., 2024, NEJM AI).