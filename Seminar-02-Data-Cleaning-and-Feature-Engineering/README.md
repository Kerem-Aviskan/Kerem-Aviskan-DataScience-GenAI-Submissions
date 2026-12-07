# Seminar 2: Data Cleaning and Feature Engineering
**Session 2 seminar (Dr Neha Gupta).** Diagnose the problems in a messy real dataset, then design features for a prediction problem.

## The brief
1. **Data cleaning:** open `Data2Clean.xlsx` (a university's 2012-13 open-access publishing spend, 2,127 rows), identify the potential issues and plan how to clean them. The slides ask for a diagnosis, not the cleaning itself.
2. **Theory-driven features:** what data items might predict whether a student passes a module?
3. **Olist e-commerce:** which features might predict that a customer leaves a **positive review**?

## What's in this folder
| File | What it is |
|---|---|
| `seminar_02_data_cleaning_feature_engineering.ipynb` | The full solution, executed with outputs |
| `data/Data2Clean.xlsx` | Seminar dataset |
| `data/olist/` | **Not in the repo** (about 120 MB). Download the *Brazilian E-Commerce Public Dataset by Olist* from Kaggle and put the CSVs here |

## Approach and why
- **Every issue is backed by code that finds it**, so nothing is asserted from eyeballing a spreadsheet.
- Issues are checked in the order a cleaner would work: types → missing values → inconsistent identifiers → inconsistent categories → impossible values → duplicates. Type problems first, because a number stored as text silently breaks every later step.
- For Olist I went beyond "think about features": I **built** them at order level (following the slide warnings about non-unique `customer_id` and multi-item orders), then screened each against the target, so the shortlist is evidence-based.

## Key findings
- **9 issue types in Data2Clean**, including: one APC of **£7,299,879.12**, about 3,500 times the median of £1,850 and probably a keying error; `County` storing missing as the text `"na"` (227 rows); publishers spelled many ways (Wiley alone has over 20 variants; `OUP` vs `Oxford University Press` vs `Oxford Univesity Press`); two identifier systems mixed in one column in a dozen layouts; `% Int` + `% Ext` always summing to 1 (one is redundant).
- **Olist:** about 77% of reviews are positive (4-5 stars). Delivery dominates: late orders are positive **26%** of the time vs **80%** on time; undelivered orders **15%**. Multi-seller orders and long delivery times also hurt. Price, photos and description length barely matter on their own.
- **Leakage warning:** the review comment predicts the score best but is written *after* the outcome, so it can't be a feature.

## How to run
```bash
pip install -r ../requirements.txt
jupyter notebook seminar_02_data_cleaning_feature_engineering.ipynb
```
Or open it in Google Colab and upload the files from `data/`. Paths are relative to this folder.

## AI-use declaration
This folder was produced with **Claude (Anthropic)** at Kerem Aviskan's request: the code, the notebook explanations and this README were drafted by the AI, then run end to end, and every interpretation was checked against the actual outputs. Seminar briefs, datasets and starter notebooks are from the IB2AD0 module (Warwick Business School, 2026-27). Kerem is responsible for reviewing, understanding and being able to explain all of it.
