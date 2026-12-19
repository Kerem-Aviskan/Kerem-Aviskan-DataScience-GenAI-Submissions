# IB2AD0 Data Science & Generative AI: Seminar Work and Individual Assignment
**Kerem Aviskan, University of Warwick (Warwick Business School), 2026-27**

This repository holds my completed seminar tasks for IB2AD0, **one folder per seminar**, and my individual assignment project. Every folder has a README (the brief, the approach and *why*, key results with numbers) and a notebook that has been run end to end, with its outputs saved.

## Seminars
| # | Folder | Topic | Key methods | Data |
|---|---|---|---|---|
| 2 | [Seminar-02-Data-Cleaning-and-Feature-Engineering](Seminar-02-Data-Cleaning-and-Feature-Engineering) | Diagnosing messy data; designing predictive features | Type/missing/duplicate checks, regex extraction, category normalisation, order-level feature building, leakage | APC spend, Olist e-commerce |
| 3 | [Seminar-03-EDA-with-GenAI](Seminar-03-EDA-with-GenAI) | EDA with prompts written out | Univariate → bivariate → outliers → missingness (MAR check) → feature engineering; confounding | Titanic |
| 4 | [Seminar-04-Decision-Trees-and-Classification-Metrics](Seminar-04-Decision-Trees-and-Classification-Metrics) | Why accuracy misleads; tuning trees for recall | Confusion matrix by hand, micro vs macro, RandomizedSearchCV, threshold tuning | Breast cancer (UCI) |
| 5 | [Seminar-05-Modelling-Hackathon](Seminar-05-Modelling-Hackathon) | End-to-end modelling under test conditions | Baseline, repeated stratified CV, LR/DT/RF/GBDT/XGBoost, tuning, permutation importance | Student performance |
| 6 | [Seminar-06-ML-in-Practice](Seminar-06-ML-in-Practice) | Over/under-fitting; imbalanced classes | Bias-variance curve, class weights, threshold, undersampling, SMOTE (inside pipelines) | Synthetic |
| 7 | [Seminar-07-EDA-and-ML-Modelling](Seminar-07-EDA-and-ML-Modelling) | Option A salary EDA + Option B loan classifier | Duplicate reasoning, skew, overplotting; train-only scaling, LR vs RF vs GBDT, overfitting gaps | Salaries, loans |
| 8 | [Seminar-08-Transformers](Seminar-08-Transformers) | Self-attention, generation, transfer learning | Attention in NumPy (verified vs PyTorch), temperature, frozen vs fine-tuned backbone; review of 8_01 (5 bugs fixed) | Toy sequences; IMDB/BERT in Colab |
| 9 | [Seminar-09-RAG-and-Agentic-AI](Seminar-09-RAG-and-Agentic-AI) | Build your own RAG; agents | Chunking, TF-IDF embeddings, semantic search, augmented prompts, retrieval evaluation | Module slides (NotebookLM.zip) |

Session 1 had no seminar. Session 10 covers the end-point assessment.

## Individual assignment
| Folder | Topic | Key methods | Data |
|---|---|---|---|
| [Individual-Assignment-PARHAF-Clinical-Coding](Individual-Assignment-PARHAF-Clinical-Coding) | **Can a hospital trust an AI coder?** ICD-10 coding of French hospital letters | TF-IDF + logistic regression, shortcut test, fine-tuned French medical BERT (CamemBERT-bio), LLM structured extraction (zero-/few-shot), retrieval-augmented generation, locked test with paired bootstrap | PARHAF (Health Data Hub, 4,259 fictional patients) |

Headline: on 851 locked-test patients, TF-IDF (macro-F1 0.636, top-3 0.962) and the fine-tuned BERT (0.673, top-3 0.905) are statistically level; the LLM finds the right chapter for 86% of patients but the exact code for only 15% (25% with retrieved candidate codes).

An earlier exploratory project on Parkinson's voice data is kept on the [`parkinsons-voice`](../../tree/parkinsons-voice) branch.

## Working principles used throughout
1. **Baseline first.** Every model is compared with "predict the majority class", so the improvement is measured, not assumed.
2. **No leakage.** Split before scaling; resample and pick thresholds inside the training data only; the test set is used once.
3. **The metric follows the business case.** Macro F1 or minority-class recall for imbalanced problems, never accuracy alone.
4. **Every claim cites a number from the output.** Interpretations were rewritten after each run so they match what the code actually produced.
5. **Small data means honest uncertainty.** Repeated CV and standard deviations are reported where a single split would mislead.

## Running the notebooks
```bash
pip install -r requirements.txt
jupyter notebook
```
Each notebook reads its data from its own `data/` folder. Two datasets aren't included: the Olist e-commerce data (Seminar 2, about 120 MB, public on Kaggle) and the module slides for the RAG seminar (Seminar 9, from my.wbs). The folder READMEs say where to put them.
Course starter notebooks: [MJMortensonWarwick/IB2AD0_Data_Science_GenerativeAI](https://github.com/MJMortensonWarwick/IB2AD0_Data_Science_GenerativeAI).

## AI-use declaration
This repository was produced with **Claude (Anthropic)** at my request. The code, notebook explanations and READMEs were drafted by the AI, then executed end to end, and every interpretation was checked against the actual outputs. Seminar briefs, datasets and starter notebooks belong to the IB2AD0 module teaching team. I'm responsible for reviewing and understanding the work and being able to explain it.
