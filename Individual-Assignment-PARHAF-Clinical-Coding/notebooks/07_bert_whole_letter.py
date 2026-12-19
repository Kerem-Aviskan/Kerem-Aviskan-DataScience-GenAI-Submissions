# %% [markdown]
# # NB7: BERT that reads the whole letter (post-hoc extension, Colab GPU)
#
# ## Why this notebook exists
# NB6 showed two things: 86% of letters are longer than BERT's 512-token window, and on the longest quarter of letters BERT falls behind TF-IDF (0.821 vs 0.858 accuracy). NB4 kept only the start and the end of each letter (`head_tail`), so the middle was never read.
#
# **Question:** if BERT reads the whole letter, does the gap on long letters close?
#
# ## Method: chunk and average
# 1. Cut every letter into 512-token pieces ("chunks"), with a small overlap so a sentence cut at a border appears whole once.
# 2. **Training:** every chunk gets its letter's chapter as label, so the model learns from all parts of every letter.
# 3. **Prediction:** the model scores each chunk; the letter's prediction is the **average of its chunks' probabilities**.
#
# Everything else is the same as NB4 (model, learning rate, batch, class weights, the same 85/15 validation split with the same seed), so the only change is how much of the letter BERT sees.
#
# ## Honesty rule (state this in the essay)
# This idea came **after** seeing the locked test results, so its locked-test score is **post-hoc and exploratory**, not a final result. The settings below are fixed **before** running, the best epoch is chosen on the validation split only, and the locked test is scored once.
#
# ## Setup (Colab, T4 GPU)
# Run NB1 and NB2 first in the same runtime (they create `/content/parhaf/text_versions.parquet`), then this notebook.
#
# ## Output (downloaded as `bert_chunk_outputs.zip`, unzip into `ASS1/data/parhaf/`)
# - `bert_chunk_test_probs.csv`, `bert_chunk_summary.json`, `bert_chunk_history.csv`

# %%
# !pip install -q transformers      # uncomment on Colab if transformers is missing
import os, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

MAC_BASE = "/Users/keremaviskan/Desktop/IB2AD/ASS1/data/parhaf/"
BASE = os.environ.get("PARHAF_BASE", MAC_BASE)
if os.path.exists("/content") and "PARHAF_BASE" not in os.environ:
    BASE = "/content/parhaf/"        # Colab: files made by NB1 and NB2 in this runtime
DATA = Path(BASE)

# %% [markdown]
# ## Settings (fixed before running)

# %%
MODEL_NAME = "almanach/camembert-bio-base"
TEXT_COL = "text_noshortcut"
MAX_LEN = 512
OVERLAP = 64          # tokens shared by neighbouring chunks
MAX_CHUNKS = 8        # very long letters: keep 8 evenly spaced chunks (about 3,600 tokens) to bound GPU time
BATCH = 16
EPOCHS = 10           # final run: 5 epochs under-fitted (validation F1 still rising), 10 peaked at epoch 8
LR_FT = 2e-5
SEED = 42

torch.manual_seed(SEED); np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print("Device:", device)

# %% [markdown]
# ## 1. Data: the same split as NB4

# %%
tv = pd.read_parquet(DATA / "text_versions.parquet")
train_all = tv[tv["split"] == "train"].reset_index(drop=True)
classes = np.array(sorted(train_all["target"].unique()), dtype=object)
label_of = {c: i for i, c in enumerate(classes)}
tr, va = train_test_split(train_all, test_size=0.15, stratify=train_all["target"], random_state=SEED)
print("Train:", len(tr), "| Validation:", len(va))

# %% [markdown]
# ## 2. Cut letters into chunks

# %%
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
tok.model_max_length = int(1e9)
START = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
END = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
ROOM = MAX_LEN - 2

def chunk(text):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    step = ROOM - OVERLAP
    parts = [ids[i:i + ROOM] for i in range(0, max(len(ids) - OVERLAP, 1), step)]
    if len(parts) > MAX_CHUNKS:
        keep = np.linspace(0, len(parts) - 1, MAX_CHUNKS).round().astype(int)
        parts = [parts[k] for k in keep]
    return [[START] + p + [END] for p in parts]

def chunk_df(d):
    """Returns one row per chunk: (token ids, label, letter number)."""
    rows = []
    for n, (t, l) in enumerate(zip(d[TEXT_COL], d["target"])):
        rows += [(c, label_of.get(l, -1), n) for c in chunk(t)]
    return rows

t0 = time.time()
ch_tr, ch_va = chunk_df(tr), chunk_df(va)
print(f"Chunked in {time.time() - t0:.0f}s | train chunks: {len(ch_tr)} ({len(ch_tr) / len(tr):.2f} per letter) | validation chunks: {len(ch_va)}")

def collate(batch):
    width = max(len(ids) for ids, _, _ in batch)
    pad = tok.pad_token_id
    ids = torch.tensor([x + [pad] * (width - len(x)) for x, _, _ in batch])
    mask = torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x, _, _ in batch])
    labels = torch.tensor([l for _, l, _ in batch])
    return ids, mask, labels

# %% [markdown]
# ## 3. Model: the same backbone + head as NB4

# %%
class Head(nn.Module):
    def __init__(self, hidden, n_labels):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden, 256), nn.ReLU(), nn.Linear(256, n_labels))
    def forward(self, x):
        return self.net(x)

class Classifier(nn.Module):
    def __init__(self, backbone, n_labels):
        super().__init__()
        self.backbone = backbone
        self.head = Head(backbone.config.hidden_size, n_labels)
    def forward(self, ids, mask):
        return self.head(self.backbone(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0])

chunk_counts = pd.Series([l for _, l, _ in ch_tr]).value_counts().reindex(range(len(classes)), fill_value=1).values
class_w = torch.tensor(len(ch_tr) / (len(classes) * chunk_counts), dtype=torch.float32, device=device)
loss_fn = nn.CrossEntropyLoss(weight=class_w)

model = Classifier(AutoModel.from_pretrained(MODEL_NAME), len(classes)).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=LR_FT, weight_decay=0.01)
scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
MICRO = BATCH if device.type == "cuda" else 4
ACCUM = BATCH // MICRO
train_loader = DataLoader(ch_tr, batch_size=MICRO, shuffle=True, collate_fn=collate)

@torch.no_grad()
def letter_probs(m, chunks, n_letters):
    """Score every chunk, then average the chunk probabilities of each letter."""
    m.eval(); out = []
    for ids, mask, _ in DataLoader(chunks, batch_size=MICRO, collate_fn=collate):
        with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
            out.append(torch.softmax(m(ids.to(device), mask.to(device)).float(), dim=1).cpu())
    p = torch.cat(out).numpy()
    letter = np.array([n for _, _, n in chunks])
    return np.vstack([p[letter == k].mean(0) for k in range(n_letters)])

y_va = np.array([label_of[l] for l in va["target"]])

# %% [markdown]
# ## 4. Fine-tune on chunks, choose the best epoch on validation letters

# %%
history, best = [], {"f1": -1}
for epoch in range(1, EPOCHS + 1):
    model.train(); run, n, t0 = 0.0, 0, time.time()
    opt.zero_grad()
    for step, (ids, mask, labels) in enumerate(train_loader, 1):
        ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
        with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
            loss = loss_fn(model(ids, mask), labels)
        scaler.scale(loss / ACCUM).backward()
        if step % ACCUM == 0 or step == len(train_loader):
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad()
        run += loss.item() * len(labels); n += len(labels)
    pv = letter_probs(model, ch_va, len(va))
    va_f1 = f1_score(y_va, pv.argmax(1), average="macro")
    va_logloss = float(-np.log(pv[np.arange(len(y_va)), y_va] + 1e-9).mean())
    history.append({"epoch": epoch, "train_chunk_loss": run / n, "val_letter_logloss": va_logloss,
                    "val_macro_f1": va_f1, "seconds": round(time.time() - t0)})
    print(history[-1])
    if va_f1 > best["f1"]:
        best = {"f1": va_f1, "epoch": epoch, "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}

pd.DataFrame(history).to_csv(DATA / "bert_chunk_history.csv", index=False)
summary = {"model": MODEL_NAME, "text": TEXT_COL, "method": "chunks, mean of probabilities", "max_len": MAX_LEN,
           "overlap": OVERLAP, "max_chunks": MAX_CHUNKS, "chunks_per_train_letter": round(len(ch_tr) / len(tr), 2),
           "best_val_macro_f1": round(best["f1"], 3), "best_epoch": best["epoch"],
           "nb4_head_tail_best_val_macro_f1": 0.665}
print(summary)

# %% [markdown]
# ## 5. Locked test: run ONCE (post-hoc), then download
# Writes chunk-averaged probabilities for the 851 locked patients. Scoring happens on the Mac in NB8, next to NB4's numbers.

# %%
RUN_LOCKED_TEST = True     # settings are fixed above and the test score is not shown here, so one run does both

if RUN_LOCKED_TEST:
    model.load_state_dict(best["state"])
    test = tv[tv["split"] == "locked_test"].reset_index(drop=True)
    ch_te = chunk_df(test)
    t0 = time.time()
    pt = letter_probs(model, ch_te, len(test))
    summary["test_seconds_per_letter"] = round((time.time() - t0) / len(test), 4)
    summary["chunks_per_test_letter"] = round(len(ch_te) / len(test), 2)
    out = pd.DataFrame(pt, columns=classes); out.insert(0, "id", test["id"].values)
    out.to_csv(DATA / "bert_chunk_test_probs.csv", index=False)
    json.dump(summary, open(DATA / "bert_chunk_summary.json", "w"), indent=1)
    print("Saved bert_chunk_test_probs.csv for", len(test), "locked patients |", summary)
    if os.path.exists("/content"):
        import zipfile
        from google.colab import files
        names = ["bert_chunk_test_probs.csv", "bert_chunk_summary.json", "bert_chunk_history.csv"]
        with zipfile.ZipFile("/content/bert_chunk_outputs.zip", "w") as z:
            for n in names:
                z.write(DATA / n, n)
        files.download("/content/bert_chunk_outputs.zip")
        print("Downloaded bert_chunk_outputs.zip: unzip it into ASS1/data/parhaf/ on the Mac for NB8.")