# %% [markdown]
# # NB4: French medical BERT (Colab GPU)
#
# ## Aim
# Test whether a transformer pretrained on French medical text beats word counts, using the **same two approaches as module notebook 8_01**:
#
# | Approach | What trains | Cost |
# |---|---|---|
# | **Frozen backbone + head** | Only a small classifier on top of BERT's embeddings ("BERT as feature extractor") | Fast |
# | **Full fine-tuning** | The whole model | Slower, usually better |
#
# ## Module links
# - **8_01**: the template for this notebook (frozen vs fine-tuned, tokenising with truncation, GPU)
# - 7_X self-attention: why context helps ("pas de fièvre" means *no* fever, word counts miss that)
# - 6_01, 6_02, Session 6 seminar: training loop, batches, epochs, loss curves
# - 6_03: reading training vs validation loss for over- and underfitting
#
# ## Three differences from 8_01 (justify each in the essay)
# 1. **Model:** `almanach/camembert-bio-base` (French biomedical, MIT licence) instead of `bert-base-uncased`. Alternative: `Dr-BERT/DrBERT-7GB`.
# 2. **Many classes:** one output neuron per chapter with `CrossEntropyLoss`. 8_01 uses one neuron for two classes, where `argmax` over a single neuron always returns the same class. With one neuron per class, `argmax` works.
# 3. **Long letters:** BERT reads at most 512 tokens. `head_tail` keeps the start and the end of the letter, because the conclusion often states the diagnosis. `head` keeps only the start.
#
# ## Setup (Colab)
# Runtime > Change runtime type > **T4 GPU**. Run NB1 and NB2 first in the same Colab runtime. NB1 pulls the data from Hugging Face (pinned version), so the locked test patients are exactly the same as on the Mac. Google Drive is not used. The models are public, so no Hugging Face token is needed.
#
# ## Output (in `/content/parhaf/` on Colab; the last cell downloads them for `ASS1/data/parhaf/`)
# - `bert_history.csv`, `fig_bert_curves.png`, `bert_summary.json`
# - `bert_test_probs.csv` (only after the final locked-test cell, run once)

# %%
# !pip install -q transformers      # uncomment on Colab if transformers is missing
import os, json, time, copy
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

MAC_BASE = "/Users/keremaviskan/Desktop/IB2AD/ASS1/data/parhaf/"
BASE = os.environ.get("PARHAF_BASE", MAC_BASE)
if os.path.exists("/content") and "PARHAF_BASE" not in os.environ:
    # On Colab: no Google Drive. NB1 pulls the raw data from Hugging Face, and every file stays
    # on the runtime's own disk. A runtime reset deletes it: just run NB1 and NB2 again.
    BASE = "/content/parhaf/"
DATA = Path(BASE); DATA.mkdir(parents=True, exist_ok=True)

if not (DATA / "text_versions.parquet").exists():
    raise FileNotFoundError(f"text_versions.parquet is not in {DATA}. Run NB1 and NB2 first in this runtime: NB1 pulls the data from Hugging Face.")

# %% [markdown]
# ## Settings
# Change these here, not further down, so every run is documented.

# %%
MODEL_NAME = "almanach/camembert-bio-base"   # alternative: "Dr-BERT/DrBERT-7GB"
TEXT_COL = "text_noshortcut"                 # the honest version; "text_full" to compare
TRUNCATION = "head_tail"                     # or "head"
MAX_LEN = 512
BATCH = 16
EPOCHS_FROZEN = 5
EPOCHS_FT = 8                 # final run: 3 epochs under-fitted (validation loss still falling), 8 peaked at epoch 7
LR_HEAD = 1e-3
LR_FT = 2e-5
SEED = 42

torch.manual_seed(SEED); np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else
                      "mps" if torch.backends.mps.is_available() else "cpu")
print("Device:", device)

# %% [markdown]
# ## 1. Data: training patients only, with a validation split
# *Why a validation split:* we need unseen patients to pick the best epoch and compare the two approaches. They come from the training patients, so the locked test stays untouched.

# %%
tv = pd.read_parquet(DATA / "text_versions.parquet")
train_all = tv[tv["split"] == "train"].reset_index(drop=True)
classes = np.array(sorted(train_all["target"].unique()), dtype=object)
label_of = {c: i for i, c in enumerate(classes)}
tr, va = train_test_split(train_all, test_size=0.15, stratify=train_all["target"], random_state=SEED)
print("Train:", len(tr), "| Validation:", len(va), "| Classes:", len(classes))

# %% [markdown]
# ## 2. Tokenise with truncation
# The tokenizer cuts words into sub-word pieces the model knows. Letters longer than 512 tokens are cut using the `TRUNCATION` setting.

# %%
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
tok.model_max_length = int(1e9)   # we truncate ourselves; this only silences a length warning
START = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id   # works on transformers 4 and 5
END = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id

def encode(text):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    room = MAX_LEN - 2                                    # 2 places for the start and end tokens
    if len(ids) > room:
        ids = ids[:room] if TRUNCATION == "head" else ids[:room // 2] + ids[-(room - room // 2):]
    return [START] + ids + [END]                         # e.g. <s> ... </s> for CamemBERT, [CLS] ... [SEP] for BERT

def encode_df(d):
    return [(encode(t), label_of.get(l, -1)) for t, l in zip(d[TEXT_COL], d["target"])]

t0 = time.time()
enc_tr, enc_va = encode_df(tr), encode_df(va)
lengths = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in tr[TEXT_COL]]
print(f"Tokenised in {time.time() - t0:.0f}s | letters over {MAX_LEN} tokens: {np.mean(np.array(lengths) > MAX_LEN - 2):.1%}")

def collate(batch):
    width = max(len(ids) for ids, _ in batch)
    pad = tok.pad_token_id
    ids = torch.tensor([x + [pad] * (width - len(x)) for x, _ in batch])
    mask = torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x, _ in batch])
    labels = torch.tensor([l for _, l in batch])
    return ids, mask, labels

# %% [markdown]
# ## 3. The model: backbone + classification head
# As in 8_01: a pretrained backbone turns the letter into a vector, a small dense network on top turns that vector into one score per chapter. 8_01 used 64 hidden units for 2 classes; we use 256 for about 15 classes.
#
# *Class weights* make mistakes on small chapters cost more (same idea as `class_weight="balanced"` in NB3).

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
        first_token = self.backbone(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]
        return self.head(first_token)

counts = tr["target"].value_counts().reindex(classes).values
class_w = torch.tensor(len(tr) / (len(classes) * counts), dtype=torch.float32, device=device)
loss_fn = nn.CrossEntropyLoss(weight=class_w)
history = []

def evaluate(logits, labels):
    loss = loss_fn(logits, labels).item()
    f1 = f1_score(labels.cpu().numpy(), logits.argmax(1).cpu().numpy(), average="macro")
    return loss, f1

# %% [markdown]
# ## 4. Approach A: frozen backbone + trained head
# *Trick:* because the backbone does not change, we pass every letter through it **once** and store the vectors. Training the head on stored vectors takes seconds.

# %%
@torch.no_grad()
def embed(backbone, encoded):
    backbone.eval()
    out = []
    for ids, mask, _ in DataLoader(encoded, batch_size=BATCH, collate_fn=collate):
        with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
            h = backbone(input_ids=ids.to(device), attention_mask=mask.to(device)).last_hidden_state[:, 0]
        out.append(h.float().cpu())
    return torch.cat(out)

backbone = AutoModel.from_pretrained(MODEL_NAME).to(device)
t0 = time.time()
E_tr, E_va = embed(backbone, enc_tr), embed(backbone, enc_va)
Y_tr = torch.tensor([l for _, l in enc_tr]); Y_va = torch.tensor([l for _, l in enc_va])
print(f"Embeddings computed in {time.time() - t0:.0f}s, shape {tuple(E_tr.shape)}")

head = Head(E_tr.shape[1], len(classes)).to(device)
opt = torch.optim.AdamW(head.parameters(), lr=LR_HEAD, weight_decay=0.01)
best_frozen = {"f1": -1}
for epoch in range(1, EPOCHS_FROZEN + 1):
    head.train(); perm = torch.randperm(len(E_tr)); run = 0.0
    for i in range(0, len(perm), BATCH):
        idx = perm[i:i + BATCH]
        loss = loss_fn(head(E_tr[idx].to(device)), Y_tr[idx].to(device))
        opt.zero_grad(); loss.backward(); opt.step(); run += loss.item() * len(idx)
    head.eval()
    with torch.no_grad():
        va_loss, va_f1 = evaluate(head(E_va.to(device)), Y_va.to(device))
    history.append({"approach": "frozen", "epoch": epoch, "train_loss": run / len(E_tr), "val_loss": va_loss, "val_macro_f1": va_f1})
    print(history[-1])
    if va_f1 > best_frozen["f1"]:
        best_frozen = {"f1": va_f1, "epoch": epoch, "head": copy.deepcopy(head.state_dict())}

# %% [markdown]
# ## 5. Approach B: full fine-tuning
# A fresh copy of the pretrained model, now with **every** weight trainable, at a small learning rate (2e-5) so the pretrained knowledge is adjusted, not destroyed. We keep the epoch with the best validation macro-F1.

# %%
del backbone
if device.type == "cuda":
    torch.cuda.empty_cache()
elif device.type == "mps":
    torch.mps.empty_cache()

model = Classifier(AutoModel.from_pretrained(MODEL_NAME), len(classes)).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=LR_FT, weight_decay=0.01)
scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
MICRO = 4 if device.type != "cuda" else BATCH      # small chunks so a 512-token batch fits in Mac memory
ACCUM = BATCH // MICRO                              # accumulate gradients: same effective batch of 16
train_loader = DataLoader(enc_tr, batch_size=MICRO, shuffle=True, collate_fn=collate)
val_loader = DataLoader(enc_va, batch_size=MICRO, collate_fn=collate)

@torch.no_grad()
def predict_logits(m, loader):
    m.eval(); out = []
    for ids, mask, _ in loader:
        with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
            out.append(m(ids.to(device), mask.to(device)).float().cpu())
    return torch.cat(out)

best_ft = {"f1": -1}
for epoch in range(1, EPOCHS_FT + 1):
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
    va_loss, va_f1 = evaluate(predict_logits(model, val_loader).to(device), Y_va.to(device))
    history.append({"approach": "fine-tuned", "epoch": epoch, "train_loss": run / n, "val_loss": va_loss,
                    "val_macro_f1": va_f1, "seconds": round(time.time() - t0)})
    print(history[-1])
    if va_f1 > best_ft["f1"]:
        best_ft = {"f1": va_f1, "epoch": epoch, "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}

# %% [markdown]
# ## 6. Curves and summary
# *How to read the curves (6_03):* training loss falling while validation loss rises means overfitting. Both still falling at the last epoch means more epochs could help.

# %%
hist = pd.DataFrame(history)
hist.to_csv(DATA / "bert_history.csv", index=False)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for appr, g in hist.groupby("approach"):
    axes[0].plot(g["epoch"], g["train_loss"], marker="o", label=f"{appr} train")
    axes[0].plot(g["epoch"], g["val_loss"], marker="o", linestyle="--", label=f"{appr} validation")
    axes[1].plot(g["epoch"], g["val_macro_f1"], marker="o", label=appr)
axes[0].set_title("Loss"); axes[1].set_title("Validation macro-F1")
for a in axes: a.set_xlabel("epoch"); a.legend()
plt.tight_layout(); plt.savefig(DATA / "fig_bert_curves.png", dpi=120); plt.show()

summary = {"model": MODEL_NAME, "device": device.type, "text": TEXT_COL, "truncation": TRUNCATION, "max_len": MAX_LEN,
           "frozen_best_val_macro_f1": round(best_frozen["f1"], 3), "frozen_best_epoch": best_frozen["epoch"],
           "finetuned_best_val_macro_f1": round(best_ft["f1"], 3), "finetuned_best_epoch": best_ft["epoch"]}
summary["chosen"] = "fine-tuned" if best_ft["f1"] >= best_frozen["f1"] else "frozen"
json.dump(summary, open(DATA / "bert_summary.json", "w"), indent=1)
print(summary)

# %% [markdown]
# ## 7. Locked test: run ONCE, after every choice above is final
# This is the only cell that touches the locked patients. It writes their predicted probabilities for NB6. Set `RUN_LOCKED_TEST = True` only when you will not change any setting again.
#
# On Colab the cell then downloads `bert_outputs.zip` (`bert_test_probs.csv`, `bert_summary.json`, `bert_history.csv` and the figure). Unzip it into `ASS1/data/parhaf/` for NB6.

# %%
RUN_LOCKED_TEST = False

if RUN_LOCKED_TEST:
    test = tv[tv["split"] == "locked_test"].reset_index(drop=True)
    enc_te = encode_df(test)
    t0 = time.time()
    if summary["chosen"] == "fine-tuned":
        model.load_state_dict(best_ft["state"])
        logits = predict_logits(model, DataLoader(enc_te, batch_size=MICRO, collate_fn=collate))
    else:
        bb = AutoModel.from_pretrained(MODEL_NAME).to(device)
        head.load_state_dict(best_frozen["head"]); head.eval()
        with torch.no_grad():
            logits = head(embed(bb, enc_te).to(device)).cpu()
    probs = torch.softmax(logits.float(), dim=1).numpy()
    out = pd.DataFrame(probs, columns=classes); out.insert(0, "id", test["id"].values)
    out.to_csv(DATA / "bert_test_probs.csv", index=False)
    summary["test_seconds_per_letter"] = round((time.time() - t0) / len(test), 4)
    json.dump(summary, open(DATA / "bert_summary.json", "w"), indent=1)
    print("Saved bert_test_probs.csv for", len(test), "locked patients")
    if os.path.exists("/content"):
        # No Drive: zip the four BERT outputs and download them to the computer
        import zipfile
        from google.colab import files
        names = ["bert_test_probs.csv", "bert_summary.json", "bert_history.csv", "fig_bert_curves.png"]
        with zipfile.ZipFile("/content/bert_outputs.zip", "w") as z:
            for n in names:
                if (DATA / n).exists():
                    z.write(DATA / n, n)
        files.download("/content/bert_outputs.zip")
        print("Downloaded bert_outputs.zip: unzip it into ASS1/data/parhaf/ on the Mac for NB6.")

# %% [markdown]
# ## Conclusion (your own words)
# - Frozen vs fine-tuned: how big is the gap in validation macro-F1, and is it worth the GPU time?
# - What do the loss curves say about over- or underfitting?
# - How many letters were longer than 512 tokens, and what might truncation cost?
