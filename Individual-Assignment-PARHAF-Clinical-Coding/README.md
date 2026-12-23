# Can a Hospital Trust an AI Coder?

**Clinical coding of French hospital letters with TF-IDF, a French medical BERT and an LLM, tested honestly on a locked test set**

IB2AD0 Data Science & Generative AI, individual assignment (2026-27). Code and outputs referenced in my essay.

## Question
Hospitals turn every discharge letter into diagnosis codes (ICD-10) for payment and statistics. Which kind of model should a hospital trust for that job: a cheap word-count model, a fine-tuned French biomedical transformer, or a general large language model used only through prompts? And how much of each score is real medical understanding rather than a shortcut, such as the name of the department printed at the top of the letter?

## Data
PARHAF: 4,259 fictional patients with French clinical documents written by medical residents, each with a primary ICD-10 code. No real patient data, which is what makes the LLM experiment possible under GDPR.
Tannier, X. et al. (2026) 'PARHAF, a human-authored corpus of clinical reports for fictitious patients in French', arXiv:2603.20494. Hugging Face `HealthDataHub/PARHAF`, pinned revision `60426ccdbbbb335e0281f2e5c236b89100ffbd42`, CC BY 4.0 and Etalab 2.0.
The data are not stored in this repository: notebook 1 downloads the pinned version, so every run sees the same patients and the same locked test set.

## Results at a glance

![Locked-test macro-F1 with 95% bootstrap intervals](figures/fig_model_comparison.png)

| Model (851 locked-test patients) | Macro-F1 [95% CI] | Accuracy | Top-3 | Time per letter |
|---|---|---|---|---|
| Baseline (always the biggest chapter) | 0.024 | 0.278 | - | - |
| TF-IDF + logistic regression, shortcuts removed | 0.636 [0.569, 0.688] | 0.808 | **0.962** | 0.28 ms CPU |
| French BERT fine-tuned (first + last 255 tokens) | 0.673 [0.616, 0.716] | 0.814 | 0.905 | 7.9 ms GPU |
| *Post-hoc:* French BERT reading the whole letter | 0.703 [0.640, 0.746] | 0.823 | 0.951 | GPU |

1. **The cheap model is level with BERT.** Paired bootstrap of BERT minus TF-IDF: +0.036, 95% CI -0.025 to +0.106. TF-IDF is better at top-3, about 28 times faster and its word weights can be read.
2. **No shortcut learning.** Removing headers and department names changed macro-F1 by -0.004.
3. **BERT's weakness on long letters is truncation.** Reading the whole letter in chunks closes the gap on the longest quarter of letters (0.821 to 0.854, TF-IDF 0.858).
4. **The LLM knows the disease, not the code book.** On 100 locked patients Claude Haiku 5.5 put 86% of diagnoses in the right chapter but gave the exact code for only 15%; it produced US ICD-10-CM codes and codes from older ICD-10 versions, and it never abstained. Giving it candidate codes retrieved from similar training patients (RAG) raised exact-code accuracy to 25%.
5. **The LLM is not repeatable.** Asked the same question twice, it gave the same code for only 81.6% of patients.

**Recommendation:** augmentation, not automation. Show a human coder the three most likely chapters; keep every LLM-suggested code under human review with an audit log.

## How to run
Steps 1 to 3, 5, 6, 8 and 9 run on a laptop; steps 4 and 7 need a GPU (Google Colab T4 or better).

```bash
pip install datasets pandas pyarrow numpy matplotlib scikit-learn joblib transformers torch anthropic
```

| Step | File | What it does | Module link |
|---|---|---|---|
| 1 | `notebooks/01_load_eda_split.py` | Pull the pinned data, one row per patient, map codes to chapters by range, feasibility gate, lock 20% of patients | 2_01 to 2_05, 3_0X, Session 6 (CRISP-DM) |
| 2 | `notebooks/02_text_features.py` | Remove each patient's own code; build full text and no-shortcut text (headers, document types, department names removed) | Seminar 2, 2_04, 6_03 |
| 3 | `notebooks/03_tfidf_shortcut.py` | Majority baseline; TF-IDF + logistic regression with 5-fold CV; shortcut effect; top words; confusion matrix | 4_02, 5_02, 6_03, Seminar 9 (TF-IDF) |
| 4 | `notebooks/04_french_bert.py` | `almanach/camembert-bio-base`: frozen backbone vs full fine-tuning, loss curves; writes locked-test probabilities once | 6_01, 6_02, 6_03, 7_X, 8_01, Seminar 8 |
| 5 | `notebooks/05_llm_extraction.py` | Claude Haiku 5.5 fills a 5-field coding record for 100 locked patients, zero-shot vs few-shot; strict hallucination check | 7_X, 8_01, Session 10 themes |
| 6 | `notebooks/06_locked_test.py` | Leakage asserts, one-shot scoring with bootstrap intervals, paired comparison, length analysis, per-chapter F1, errors read by hand | Session 6 (evaluation), Session 10 |
| 7 | `notebooks/07_bert_whole_letter.py` | *Post-hoc:* BERT reads the letter in 512-token chunks and averages them | 8_01, 6_03 |
| 8 | `notebooks/08_posthoc_extensions.py` | *Post-hoc:* LLM with retrieved candidate codes (RAG), repeat-run check, scoring of step 7 | Seminar 9 (RAG) |
| 9 | `notebooks/09_sonnet_who_rag.py` | *Post-hoc:* Claude Sonnet 5.6 (high effort) on the same 100 patients and prompts as step 5, and a second coding pass for Sonnet and Haiku with entries looked up in WHO ICD-10 or French CIM-10 | Seminar 9 (RAG) |

Every file is a Python script with `# %%` cells, so it runs as a notebook in VS Code or Jupyter. Outputs go to `ASS1/data/parhaf/` on my machine (set `PARHAF_BASE` to change it) and `/content/parhaf/` on Colab.

**On Colab** each notebook is its own runtime, so run steps 1 and 2 first in the same notebook as step 4 or 7. Google Drive is not used. The exact run behind the reported BERT numbers, with every printed output, is saved in [`colab/colab_gpu_run_NB1_NB2_NB4_NB7.ipynb`](colab/colab_gpu_run_NB1_NB2_NB4_NB7.ipynb).
**LLM steps:** run first with `DRY_RUN = True` (fake answers, free). The real run needs an Anthropic account (`ant auth login` or `ANTHROPIC_API_KEY`); every raw answer is saved as it arrives, so an interrupted run never pays twice. Haiku 5.5 does not accept `temperature`, and its default thinking block comes before the text, so the code turns thinking off and reads the text block by type.
**Step 9** reuses the saved answers of step 5 and needs two code books in ClaML format that are not stored here: WHO ICD-10 2019 (from WHO) and CIM-10 FR 2025 (from ATIH); pass their paths with `--who` and `--fr`. Without `--run` it is a free dry run.

## Rules that keep the numbers honest
1. One row is one patient; no patient is on both sides of a split.
2. The locked test (851 patients) is used once. Steps 4 and 5 only write predictions; step 6 scores everything once, after asserting there is no overlap with training.
3. Everything learned from data (vocabulary, class weights, `C`, the best epoch) uses training patients only.
4. Macro-F1 is the headline metric because chapters are very unbalanced (Neoplasms alone is 28%).
5. Steps 7, 8 and 9 were designed after seeing the locked test, so they are labelled post-hoc and exploratory, and are reported apart from the official results.

## Repository layout
```
notebooks/      the nine steps
results/        small result files (CSV, JSON) behind every number above
figures/        all figures
supplementary/  smoke test: runs steps 1 to 6 end to end on fake PARHAF-format data
colab/          the Colab GPU run, with its outputs, that produced the BERT results (steps 1, 2, 4, 7 in one runtime)
```
`supplementary/S_smoke_test.py` never touches the real data and its scores mean nothing; it only proves the pipeline runs (last result: all six steps ran, 19 Dec 2026).

## Limitations
Fictional patients, one country and one language; chapter prediction is easier than real coding, which assigns several full codes per stay; the LLM was tested on 100 patients; BERT trained on 2,892 patients because 511 were kept for validation; small chapters make macro-F1 volatile; the hallucination check is a lower bound.

## AI use
Code written with AI assistance (Claude, Anthropic) at my request, then run and checked by me; Claude Haiku 5.5 is also the model under test in steps 5, 8 and 9, and Claude Sonnet 5.6 in step 9. The AI declaration is in the submitted essay.
