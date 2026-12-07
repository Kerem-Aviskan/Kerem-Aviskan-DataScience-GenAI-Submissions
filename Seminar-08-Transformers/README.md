# Seminar 8: Transformers, from T to G via P
**Session 8 seminar (Dr Lan Sang).** How self-attention works, how GPT generates text, and how to reuse a pre-trained transformer (frozen backbone vs fine-tuning).

## The brief (individual work)
- **Choice 1:** explore a transformer visualisation website.
- **Choice 2:** review the notebook `8_01_Transformer_Backbone_and_Finetuning`.

## What's in this folder
| File | What it is | Executed? |
|---|---|---|
| `seminar_08_transformers.ipynb` | Self-attention by hand, sampling and temperature, a measured frozen-vs-fine-tune experiment, the review of 8_01, and notes on Choice 1 | ✅ yes (CPU) |
| `8_01_corrected_colab.ipynb` | The course notebook with **5 bugs fixed**, for Colab + GPU + Hugging Face token | ⚠️ not run here (no access to Hugging Face in the build environment) |

## Approach and why
- **Self-attention in NumPy**, using the slides' dating-app metaphor: Q (what you're looking for), K (how you advertise), scores, softmax, V. Then **verified against PyTorch's built-in attention** (difference about 1e-15), so the maths is proven, not just described.
- BERT couldn't be downloaded, so I **rebuilt the 8_01 experiment design at toy scale** to measure frozen vs fine-tuned vs from-scratch on held-out data.

## Key results
- **Toy transfer experiment** (target task, 3,000 test sequences): frozen pre-trained backbone **0.767** (= majority baseline 0.766), fine-tuned **0.824**, frozen random backbone 0.737, from scratch **0.983**. The backbone was pre-trained on an *unrelated* task, so its frozen features were useless: **transfer only helps when pre-training is general or related**, which is why BERT's general language-model pre-training works.
- **Bugs found in the course notebook 8_01:**
  1. One output logit + `argmax` always returns 0, so every review is labelled "positive".
  2. The label mapping is inverted (IMDB uses 1 = positive).
  3. "Fine-tuning" reuses the **still-frozen** BERT, so it never fine-tunes. That's why the notebook finds both approaches "about the same".
  4. `epoch_loss` is reset inside the batch loop, so the printed loss is misleading.
  5. There's no test-set evaluation at all.

## How to run
```bash
pip install -r ../requirements.txt
jupyter notebook seminar_08_transformers.ipynb
```
Or open it in Google Colab and upload the files from `data/`. Paths are relative to this folder.

## AI-use declaration
This folder was produced with **Claude (Anthropic)** at Kerem Aviskan's request: the code, the notebook explanations and this README were drafted by the AI, then run end to end, and every interpretation was checked against the actual outputs. Seminar briefs, datasets and starter notebooks are from the IB2AD0 module (Warwick Business School, 2026-27). Kerem is responsible for reviewing, understanding and being able to explain all of it.
