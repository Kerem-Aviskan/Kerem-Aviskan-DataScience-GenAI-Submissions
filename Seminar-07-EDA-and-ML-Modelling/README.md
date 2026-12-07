# Seminar 7: EDA (Option A) and ML Modelling (Option B)
**Week 7 seminar, two options.** Both are completed here, task by task, following the student notebooks `7_01_Exploratory_Data_Analysis_Salary_Student` and `7_02_Machine_Learning_Modelling_Student`.

## What's in this folder
| File | What it is |
|---|---|
| `seminar_07A_salary_eda.ipynb` | Option A: Tasks 1 to 12 + reflection on `EDA-DP.csv` (16,534 data-science salaries) |
| `seminar_07B_loan_modelling.ipynb` | Option B: Tasks 1 to 6 + reflection on `loan_data.csv` (50,000 applicants) |
| `data/` | Both datasets |

## Option A: salary EDA, key findings
- No missing values, but **6,421 exact duplicates (38.8%)**. I **kept** them: with no employee ID, identical rows can be different people with the same job and a round salary, and dropping them would bias against common salaries.
- `salary` mixes currencies (max 30.4 million in a non-USD currency), so only `salary_in_usd` is comparable. It is right-skewed (skew 1.49; median 141k vs mean 150k; max 800k; 283 rows above the IQR fence).
- Mean pay by level: entry 92k → mid 126k → senior 164k → **executive 195k** USD.
- The year scatter suffers from overplotting (`work_year` is discrete); jitter + transparency fixes it. Year and remote ratio are weak on their own (Spearman +0.03 and -0.05 with salary).
- Dropping `salary` avoids redundancy and **target leakage**.

## Option B: loan modelling, key results
| Model | Train macro F1 | Test macro F1 | Gap |
|---|---|---|---|
| Majority baseline | 0.355 | 0.355 | 0.000 |
| Logistic regression (scaled) | 0.836 | 0.839 | -0.003 |
| Random forest | **1.000** | 0.883 | **+0.117** |
| **GBDT** | 0.891 | **0.886** | +0.005 |

- **GBDT generalises best.** The random forest memorises the training data (overfits) but still tests well; logistic regression underfits by about 5 points.
- Scaler **fit on training data only**, with the reason explained (Task 4).
- The reflection covers what a real lender must check: the cost of each error type, calibration, leakage (`interest_rate` may be set after the decision), **age as a protected characteristic** under the Equality Act, explainability, and drift.

## How to run
```bash
pip install -r ../requirements.txt
jupyter notebook seminar_07A_salary_eda.ipynb
```
Or open it in Google Colab and upload the files from `data/`. Paths are relative to this folder.

## AI-use declaration
This folder was produced with **Claude (Anthropic)** at Kerem Aviskan's request: the code, the notebook explanations and this README were drafted by the AI, then run end to end, and every interpretation was checked against the actual outputs. Seminar briefs, datasets and starter notebooks are from the IB2AD0 module (Warwick Business School, 2026-27). Kerem is responsible for reviewing, understanding and being able to explain all of it.
