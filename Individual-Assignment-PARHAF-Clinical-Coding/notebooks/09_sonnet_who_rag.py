# %% [markdown]
# # NB9: Claude Sonnet 5.6 (high effort) and retrieval from ICD-10 (WHO and French CIM-10)
#
# ## Questions
# 1. On the same 100 patients as NB5, does Sonnet 5.6 beat Haiku 5.5, zero-shot and few-shot?
# 2. Does looking up official ICD-10 entries improve the code, on top of zero-shot and few-shot?
# 3. Does the French CIM-10 (what the hospital codes with) help more than WHO's English ICD-10?
#
# ## How the retrieval works (two steps)
# 1. The model codes the letter exactly as in NB5 (same prompt, same 3 examples).
# 2. We look up its first-pass code in a code book (WHO ICD-10, then separately French CIM-10): the full 3-character category, the other categories of the
#    same block, and the categories named in "Excludes" notes. The model reads these entries and codes again.
# Haiku's step 1 answers are reused from NB5, so its retrieval arms only pay for step 2.
#
# *Why start from the first-pass code, not the letter:* the letters are French and the WHO file is English, and both
# books are searched the same way so they can be compared.
#
# ## Honesty rule
# These 100 patients were already used in NB5 and NB8, so every number here is **post-hoc and exploratory**.
# NB6 stays the official result.
#
# ## Caveat
# PARHAF uses the French CIM-10, which adds codes that WHO ICD-10 does not have. For each book the script prints
# how many true codes it contains: that is the limit of what its retrieval can supply.
# The French file is ATIH's CIM-10 FR 2025 in ClaML. The French terminology server (SMT) reported in April 2026
# that this source file has ambiguities in modifier rules and hierarchies, so a few entries may be off.
# Both code books stay on this Mac and are never committed to GitHub.
#
# ## Run
# `python3 "NB9...py"` dry run (no API calls, no cost)
# `python3 "NB9...py" --run --pilot 5` 5 patients, real calls
# `--sonnet base` cheaper: Sonnet without lookup, lookups on Haiku only. `--sonnet off` cheapest: Haiku lookups only.
# `--sonnet-shots zero` Sonnet zero-shot only (cheaper). A later run without it adds few-shot and pays only for that.
# `python3 "NB9...py" --run` all 100 (Batch API, half price; safe to re-run, a sent batch is never sent twice)

# %%
import argparse, io, json, os, re, time, zipfile
import xml.etree.ElementTree as ET
from math import comb
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(os.environ.get("PARHAF_BASE", "/Users/keremaviskan/Desktop/IB2AD/ASS1/data/parhaf/"))

ap = argparse.ArgumentParser()
ap.add_argument("--run", action="store_true", help="real API calls (costs money); default is a free dry run")
ap.add_argument("--pilot", type=int, default=0, help="only the first N of the 100 patients")
ap.add_argument("--who", default=str(DATA / "who_icd10" / "icd102019en.xml.zip"), help="WHO ClaML file (zip or xml)")
ap.add_argument("--fr", default=str(DATA / "cim10_fr" / "cim10frfm2025syst_claml_20241216_0.zip"),
                help="French CIM-10 FR ClaML file from ATIH (zip or xml)")
ap.add_argument("--sonnet", choices=["all", "base", "off"], default="all",
                help="Sonnet arms: all, base (no lookup) or off. Haiku lookups always run")
ap.add_argument("--sonnet-shots", choices=["both", "zero", "few"], default="both", help="which prompt styles Sonnet runs now")
ap.add_argument("--out", default=str(DATA / "nb9"), help="output folder")
args = ap.parse_args()      # strict: a mistyped option stops here, before anything is paid for
OUT = Path(args.out) / (("pilot" if args.pilot else "full") if args.run else "dryrun")
OUT.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Settings (fixed before scoring)

# %%
SONNET, HAIKU = "claude-sonnet-5-6", "claude-haiku-5-5"
PARAMS = {
    # thinking is always on for Sonnet 5.6; effort controls how much. No temperature.
    SONNET: {"max_tokens": 16000, "output_config": {"effort": "high"}},
    # Haiku exactly as in NB5, so only the retrieval changes
    HAIKU: {"max_tokens": 1000, "thinking": {"type": "disabled"}},
}
PRICE = {SONNET: (2.00, 10.00), HAIKU: (0.10, 0.50)}   # USD per million tokens (input, output), standard price

# %% [markdown]
# ## 1. Data and prompts: copied from NB5, unchanged

# %%
pat = pd.read_parquet(DATA / "parhaf_patients.parquet")
tv = pd.read_parquet(DATA / "text_versions.parquet")[["id", "split", "text_full"]]
df = pat.merge(tv, on="id")
train = df[df["split"] == "train"]
test = df[df["split"] == "locked_test"]
sample = test.sample(n=100, random_state=42).reset_index(drop=True)
nb5 = pd.read_csv(DATA / "llm_scores.csv", dtype={"id": str})
assert set(sample["id"].astype(str)) == set(nb5["id"]), "sample differs from NB5"
if args.pilot:
    sample = sample.head(args.pilot)

ADMISSION = sorted(train["admission_mode"].dropna().astype(str).unique().tolist())
DISCHARGE = sorted(train["discharge_mode"].dropna().astype(str).unique().tolist())
SYSTEM = "You are an experienced clinical coder in a French hospital. You read hospital documents and fill in the coding record accurately."

def cut(text, n=1500):
    w = str(text).split()
    return " ".join(w[:n]) + (" [...]" if len(w) > n else "")

def instruction(documents, reference=""):
    return f"""Read the hospital documents below (in French) and return ONLY a JSON object with exactly these keys:
"primary_diagnosis_code": the ICD-10 code of the main diagnosis, for example "J189",
"primary_diagnosis_label": a short label of that diagnosis in French,
"primary_procedure": the main procedure in a few French words, or null if there was none,
"admission_mode": one of {json.dumps(ADMISSION, ensure_ascii=False)},
"discharge_mode": one of {json.dumps(DISCHARGE, ensure_ascii=False)}.
If the documents do not support a field, use null. Do not invent information.
{reference}
<documents>
{documents}
</documents>"""

def gold_json(r):
    return json.dumps({"primary_diagnosis_code": r["icd10"], "primary_diagnosis_label": r["diag_label"],
                       "primary_procedure": r["proc_label"], "admission_mode": r["admission_mode"],
                       "discharge_mode": r["discharge_mode"]}, ensure_ascii=False)

top3 = train["target"].value_counts().index[:3]
examples = [train[train["target"] == c].sort_values("words").iloc[len(train[train["target"] == c]) // 2] for c in top3]
FEW_SHOT = []
for r in examples:
    FEW_SHOT += [{"role": "user", "content": instruction(cut(r["text_full"], 600))},
                 {"role": "assistant", "content": gold_json(r)}]

def messages(row, few, reference=""):
    last = {"role": "user", "content": instruction(cut(row["text_full"]), reference)}
    return (FEW_SHOT if few else []) + [last]

# %% [markdown]
# ## 2. WHO ICD-10 (ClaML, the XML format WHO publishes)
# A ClaML file lists classes (chapter, block, category) with their title and notes. Some codes are not listed
# one by one: diabetes E10-E14 and many injury and musculoskeletal codes get their last character from a
# "modifier" table. We expand those, otherwise E119 would look like it does not exist.

# %%
def norm_code(c):
    return re.sub(r"[^A-Z0-9]", "", str(c).upper()) if c not in (None, "") else ""

def read_xml(path):
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.endswith(".xml"))
            return ET.parse(io.BytesIO(z.read(name))).getroot()
    return ET.parse(path).getroot()

def text_of(el):
    return " ".join(" ".join(el.itertext()).split())

def load_who(path):
    root = read_xml(path)
    nodes = {}
    for c in root.findall("Class"):
        rub = {}
        for r in c.findall("Rubric"):
            label = r.find("Label")
            if label is not None:
                rub.setdefault(r.get("kind"), []).append(text_of(label))
        nodes[c.get("code")] = {
            "kind": c.get("kind"), "title": (rub.get("preferred") or [""])[0],
            "inclusion": rub.get("inclusion", []), "exclusion": rub.get("exclusion", []),
            "hint": rub.get("coding-hint", []) + rub.get("note", []),
            "parent": next((s.get("code") for s in c.findall("SuperClass")), None),
            "children": [s.get("code") for s in c.findall("SubClass")],
            "modifiers": [(m.get("code"), [v.get("code") for v in m.findall("ValidModifierClass")])
                          for m in c.findall("ModifiedBy")],
            "excluded": {m.get("code") for m in c.findall("ExcludeModifier")}}
    mods = {}
    for m in root.findall("ModifierClass"):
        label = next((text_of(r.find("Label")) for r in m.findall("Rubric") if r.get("kind") == "preferred"), "")
        mods.setdefault(m.get("modifier"), []).append((m.get("code"), label))

    def inherited(code):                       # modifiers apply to a class and everything under it
        out, skip = [], set()
        while code in nodes:
            skip |= nodes[code]["excluded"]
            out = [m for m in nodes[code]["modifiers"] if m[0] not in skip] + out
            code = nodes[code]["parent"]
        return out

    for code in [k for k, v in nodes.items() if v["kind"] == "category" and not v["children"]]:
        frontier = [code]
        for name, valid in inherited(code):    # 4th character first, then 5th
            new = []
            for base in frontier:
                for suffix, label in mods.get(name, []):
                    if valid and suffix not in valid:
                        continue
                    full = base + suffix
                    if norm_code(full) in {norm_code(k) for k in nodes[base]["children"]}:
                        continue
                    nodes[full] = {"kind": "category", "title": f"{nodes[base]['title']}: {label}", "inclusion": [],
                                   "exclusion": [], "hint": [], "parent": base, "children": [],
                                   "modifiers": [], "excluded": set()}
                    nodes[base]["children"].append(full)
                    new.append(full)
            frontier = new or frontier
    index = {norm_code(k): k for k, v in nodes.items() if v["kind"] == "category"}
    return nodes, index

def reference_block(pred_code, nodes, index, max_lines=120):
    """WHO entries around the first-pass code, as text for the prompt. Returns (text, codes shown)."""
    key = index.get(norm_code(pred_code)[:3])
    if key is None:
        return "", set()
    lines, shown = [], set()

    def add(code, depth, detail):
        n = nodes[code]
        shown.add(norm_code(code))
        lines.append("  " * depth + f"{code} {n['title']}")
        if detail:
            for tag, items in (("Includes", n["inclusion"]), ("Excludes", n["exclusion"]), ("Note", n["hint"])):
                lines.extend("  " * (depth + 1) + f"{tag}: {t[:300]}" for t in items[:8])
            for child in n["children"]:
                add(child, depth + 1, True)

    add(key, 0, True)
    lines = lines[:max_lines]
    block = nodes[key]["parent"]
    if block in nodes:
        lines.append(f"Other categories in block {block} ({nodes[block]['title']}):")
        for sib in nodes[block]["children"]:
            if sib != key and sib in nodes:
                add(sib, 1, False)
    refs = []
    for code, n in [(k, nodes[k]) for k in [key] + nodes[key]["children"] if k in nodes]:
        for t in n["exclusion"]:
            refs += re.findall(r"\b([A-TV-Z]\d{2})", t)
    refs = [r for r in dict.fromkeys(refs) if r in index and r not in shown][:15]
    if refs:
        lines.append("Categories named in the Excludes notes:")
        for r in refs:
            add(index[r], 1, True)
    text = "\n".join(lines[:max_lines + 80])
    shown = {c for c in shown if re.search(rf"^\s*{re.escape(index.get(c, c))} ", text, flags=re.M)}
    return text, shown

def reference_text(book, first_code, block):
    if not block:
        return ""
    if book == "CIM-10 FR":
        return f"""
Your first-pass code was {first_code}. Check it against these official entries from the French CIM-10 FR 2025
(ATIH), the classification the hospital codes with. Keep it or replace it with the most specific code the
documents support.
<cim10_fr>
{block}
</cim10_fr>
"""
    return f"""
Your first-pass code was {first_code}. Check it against these official WHO ICD-10 (2019, English) entries.
Keep it or replace it with the most specific code the documents support. The hospital codes in French CIM-10,
which can add characters beyond WHO; you may give such a code if you are confident of it.
<who_icd10>
{block}
</who_icd10>
"""

# %% [markdown]
# ## 3. Calling the models
# The Batch API costs half and may take up to an hour or so. The batch id is saved before waiting, so a
# stopped run collects the same batch instead of paying again.

# %%
def parse(answer):
    m = re.search(r"\{.*\}", answer or "", flags=re.DOTALL)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None

def code_from(answer):
    p = parse(answer)
    return norm_code(p.get("primary_diagnosis_code")) if p else ""

def run_batch(name, requests):
    """requests: {custom_id: (model, messages)} -> {custom_id: record}"""
    path = OUT / f"{name}.jsonl"
    done = {}
    if path.exists():
        done = {r["custom_id"]: r for r in map(json.loads, path.read_text().splitlines())}
    todo = {k: v for k, v in requests.items() if k not in done}
    if todo and not args.run:                  # dry run: fake answers, free
        new = [{"custom_id": k, "model": m, "answer": json.dumps({"primary_diagnosis_code": "J189"}),
                "tokens_in": 0, "tokens_out": 0, "stop_reason": "dry_run"} for k, (m, _) in todo.items()]
    elif todo:
        import anthropic
        client = anthropic.Anthropic()         # uses the `ant auth login` profile
        state = OUT / f"{name}.batch_id"
        if state.exists():
            batch_id = state.read_text().strip()
        else:
            batch_id = client.messages.batches.create(requests=[
                {"custom_id": k, "params": {"model": m, "system": SYSTEM, "messages": msgs, **PARAMS[m]}}
                for k, (m, msgs) in todo.items()]).id
            state.write_text(batch_id)
        while client.messages.batches.retrieve(batch_id).processing_status != "ended":
            print(name, "batch", batch_id, "running ...")
            time.sleep(60)
        new = []
        for res in client.messages.batches.results(batch_id):
            if res.result.type != "succeeded":
                print("NOT answered:", res.custom_id, res.result.type, getattr(res.result, "error", ""))
                continue
            msg = res.result.message
            u = msg.usage
            new.append({"custom_id": res.custom_id, "model": msg.model,
                        "answer": "".join(b.text for b in msg.content if b.type == "text"),
                        "tokens_in": u.input_tokens + (u.cache_read_input_tokens or 0) + (u.cache_creation_input_tokens or 0),
                        "tokens_out": u.output_tokens, "stop_reason": msg.stop_reason})
        state.rename(OUT / f"{name}.batch_id.collected")   # a re-run then retries only unanswered requests
    else:
        new = []
    with open(path, "a") as f:
        for r in new:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    done.update({r["custom_id"]: r for r in new})
    return done

# %% [markdown]
# ## 4. Run

# %%
BOOKS = {}                                      # name -> (nodes, index, batch file name)
gold_all = sample["icd10"].map(norm_code).tolist()
for book, path, batch_name in (("WHO", args.who, "step2_who"), ("CIM-10 FR", args.fr, "step2_fr")):
    if not Path(path).exists():
        print(f"{book}: file not found, its arms are skipped ({path})")
        continue
    nodes, index = load_who(path)               # both files are ClaML, so one reader serves both
    BOOKS[book] = (nodes, index, batch_name)
    print(f"{book} codes loaded: {len(index)} | true codes it contains: {sum(g in index for g in gold_all)}/{len(gold_all)}")
if not BOOKS:
    raise SystemExit("No code book found")

ids = sample["id"].astype(str).tolist()
MODES = {"zero_shot": False, "few_shot": True}

# step 1: Sonnet, the NB5 prompt
step1 = run_batch("step1_sonnet", {f"{mode}__{i}": (SONNET, messages(sample.iloc[i], few))
                                   for mode, few in MODES.items() for i in range(len(sample))
                                   if args.sonnet != "off" and args.sonnet_shots in ("both", mode.split("_")[0])})

def haiku_first(mode):                          # NB5's real Haiku answers
    return {r["id"]: r["answer"] for r in map(json.loads, (DATA / f"llm_raw_{mode}.jsonl").read_text().splitlines())}

first = {}                                      # (model, mode, i) -> first-pass answer
for mode in MODES:
    saved = haiku_first(mode)
    for i, pid in enumerate(ids):
        first[(HAIKU, mode, i)] = saved[pid]
        if f"{mode}__{i}" in step1:             # only Sonnet answers we actually have
            first[(SONNET, mode, i)] = step1[f"{mode}__{i}"]["answer"]

# step 2: the same request plus the entries of one code book
step2, shown = {}, {}
for book, (nodes, index, batch_name) in BOOKS.items():
    requests2 = {}
    for (model, mode, i), answer in first.items():
        code = code_from(answer)
        block, codes = reference_block(code, nodes, index)
        cid = f"{'sonnet' if model == SONNET else 'haiku'}_{mode}__{i}"
        shown[(book, cid)] = codes
        if model == SONNET and args.sonnet != "all":
            continue                             # nothing new is sent; answers already saved are still scored
        requests2[cid] = (model, messages(sample.iloc[i], MODES[mode], reference_text(book, code, block)))
    step2[book] = run_batch(batch_name, requests2)

# %% [markdown]
# ## 5. Scoring (same rules as NB5)

# %%
CHAPTERS = [("A00", "B99"), ("C00", "D48"), ("D50", "D89"), ("E00", "E90"), ("F00", "F99"), ("G00", "G99"),
            ("H00", "H59"), ("H60", "H95"), ("I00", "I99"), ("J00", "J99"), ("K00", "K93"), ("L00", "L99"),
            ("M00", "M99"), ("N00", "N99"), ("O00", "O99"), ("P00", "P96"), ("Q00", "Q99"), ("R00", "R99"),
            ("S00", "T98"), ("V01", "Y98"), ("Z00", "Z99"), ("U00", "U99")]

def chapter(code):
    if len(code) < 3 or not code[0].isalpha() or not code[1:3].isdigit():
        return None
    return next((k for k, (lo, hi) in enumerate(CHAPTERS) if lo <= code[:3] <= hi), None)

rows = []
def score(arm, i, rec, extra=None):
    g = sample.iloc[i]
    gc, pc, p = norm_code(g["icd10"]), code_from(rec["answer"]), parse(rec["answer"])
    rows.append({"arm": arm, "id": ids[i], "gold_code": gc, "pred_code": pc, "parsed": p is not None,
                 "code_exact": pc == gc, "code_category": pc != "" and pc[:3] == gc[:3],
                 "chapter_match": pc != "" and chapter(pc) is not None and chapter(pc) == chapter(gc),
                 "stop_reason": rec.get("stop_reason"),
                 "tokens_in": rec["tokens_in"], "tokens_out": rec["tokens_out"], **(extra or {})})

for mode in MODES:
    for i in range(len(sample)):
        if f"{mode}__{i}" in step1:
            score(f"sonnet {mode}", i, step1[f"{mode}__{i}"])
for book, answers in step2.items():
    for cid, rec in answers.items():
        if (book, cid) not in shown:
            continue
        i = int(cid.split("__")[1])
        model_name, mode = cid.split("__")[0].split("_", 1)
        score(f"{model_name} {mode} + {book}", i, rec,
              {"gold_retrieved": norm_code(sample.iloc[i]["icd10"]) in shown[(book, cid)]})
res = pd.DataFrame(rows)

old = nb5[nb5["id"].isin(ids)].assign(arm=lambda d: "haiku " + d["mode"])
res = pd.concat([old[[c for c in res.columns if c in old.columns]], res], ignore_index=True)
res.to_csv(OUT / "nb9_scores.csv", index=False)

# cost of each arm; Batch = half price.
def usd(d, model):
    return (d["tokens_in"].sum() * PRICE[model][0] + d["tokens_out"].sum() * PRICE[model][1]) / 1e6

summary = res.groupby("arm")[["parsed", "code_exact", "code_category", "chapter_match", "gold_retrieved"]].mean().round(3)
summary["n"] = res.groupby("arm").size()
summary["tokens_in"] = res.groupby("arm")["tokens_in"].mean().round(0)
summary["tokens_out"] = res.groupby("arm")["tokens_out"].mean().round(0)
summary.to_csv(OUT / "nb9_summary.csv")
print(summary.to_string())
if args.run:
    spent = sum(usd(res[res["arm"].str.startswith(n) & ~res["arm"].isin(["haiku zero_shot", "haiku few_shot"])], m)
                for n, m in (("sonnet", SONNET), ("haiku", HAIKU))) / 2
    print(f"Spent in this folder (batch price): about ${spent:.2f}")

# %% [markdown]
# ## 6. Paired comparisons (same patients)
# "fixed" = wrong in A, right in B. "broken" = the reverse. The p value is an exact sign test on those two counts.

# %%
exact = res.pivot(index="id", columns="arm", values="code_exact")
pairs = [(f"haiku {m}", f"sonnet {m}") for m in MODES] + \
        [(f"{n} {m}", f"{n} {m} + {book}") for book in BOOKS for n in ("haiku", "sonnet") for m in MODES] + \
        [(f"{n} {m} + WHO", f"{n} {m} + CIM-10 FR") for n in ("haiku", "sonnet") for m in MODES] + \
        [("sonnet zero_shot", "sonnet few_shot")]
out = []
for a, b in pairs:
    if a in exact and b in exact:
        d = exact[[a, b]].dropna().astype(bool)
        fixed, broken = int((~d[a] & d[b]).sum()), int((d[a] & ~d[b]).sum())
        n = fixed + broken
        p = min(1.0, 2 * sum(comb(n, k) for k in range(min(fixed, broken) + 1)) / 2 ** n) if n else 1.0
        out.append({"A": a, "B": b, "A_exact": round(d[a].mean(), 3), "B_exact": round(d[b].mean(), 3),
                    "fixed": fixed, "broken": broken, "p": round(p, 3)})
paired = pd.DataFrame(out)
paired.to_csv(OUT / "nb9_paired.csv", index=False)
print(paired.to_string(index=False))
