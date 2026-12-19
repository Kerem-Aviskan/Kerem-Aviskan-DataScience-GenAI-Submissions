"""Smoke test: run NB1 to NB6 end to end on FAKE PARHAF-format data, in a separate folder.

Why: proves the whole pipeline runs before spending time or money on the real data.
It never touches ASS1/data/parhaf/. BERT is replaced by a tiny untrained model and the LLM by
NB5's dry run, so the scores mean nothing; only "ALL SIX NOTEBOOKS RAN" matters.

Run:  /usr/local/bin/python3 supplementary/S_smoke_test.py   (from the PARHAF_ClinicalCoding folder)
Needs: datasets pandas pyarrow matplotlib scikit-learn joblib torch transformers tokenizers
"""
import os, sys, time, shutil
os.environ["MPLBACKEND"] = "Agg"
from pathlib import Path
HERE = Path(__file__).resolve().parent
BASE = str(HERE / "_fake_run") + "/"
shutil.rmtree(BASE, ignore_errors=True)
os.environ["PARHAF_BASE"] = BASE
sys.path.insert(0, str(HERE))
SRC = str(HERE.parent) + "/"

import datasets
import S_fake_parhaf
datasets.load_dataset = lambda *a, **k: S_fake_parhaf.make()


def patch_transformers():
    """Tiny random BERT + tokenizer trained on fake text, instead of downloading camembert-bio."""
    import transformers, pandas as pd
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers
    texts = pd.read_parquet(BASE + "text_versions.parquet")["text_full"].tolist()
    t = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    t.train_from_iterator(texts, trainers.WordPieceTrainer(vocab_size=800, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]))
    vocab = sorted(t.get_vocab().items(), key=lambda kv: kv[1])
    os.makedirs(BASE + "tiny", exist_ok=True)
    open(BASE + "tiny/vocab.txt", "w").write("\n".join(w for w, _ in vocab))
    tok = transformers.BertTokenizerFast(vocab_file=BASE + "tiny/vocab.txt", do_lower_case=False)
    cfg = transformers.BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                                  intermediate_size=64, max_position_embeddings=512)
    transformers.AutoTokenizer.from_pretrained = lambda *a, **k: tok
    transformers.AutoModel.from_pretrained = lambda *a, **k: transformers.BertModel(cfg)


def run(name, edits=()):
    src = open(SRC + name).read()
    for a, b in edits:
        assert a in src, f"edit target missing in {name}: {a}"
        src = src.replace(a, b)
    t0 = time.time()
    print(f"\n{'=' * 20} {name} {'=' * 20}", flush=True)
    exec(compile(src, name, "exec"), {"__name__": "__main__"})
    print(f"---- {name} OK in {time.time() - t0:.0f}s", flush=True)


run("notebooks/01_load_eda_split.py")
run("notebooks/02_text_features.py")
run("notebooks/03_tfidf_shortcut.py")
patch_transformers()
run("notebooks/04_french_bert.py", [("MAX_LEN = 512", "MAX_LEN = 128"), ("EPOCHS_FT = 8", "EPOCHS_FT = 2"),
                          ("RUN_LOCKED_TEST = False", "RUN_LOCKED_TEST = True")])
run("notebooks/05_llm_extraction.py")
run("notebooks/06_locked_test.py")
print("\nALL SIX NOTEBOOKS RAN")
