# Seminar 6: Machine Learning in Practice
**Session 6 seminar (Ziyu Wang); notebook `6_03_ML_in_practice`.** Diagnosing under- and over-fitting; handling imbalanced classes. Slide 2.8: *"Which is best? Don't ask me, ask the data."*

## The brief
1. Diagnose under- and over-fitting (slide 2.6) with decision trees on noisy synthetic "moons" data.
2. On a 99% / 1% imbalanced problem, compare **class weights, threshold biasing, undersampling and SMOTE** (slide 2.7).

## What's in this folder
| File | What it is |
|---|---|
| `seminar_06_ml_in_practice.ipynb` | Full solution, executed (synthetic data, no files needed) |

## Approach and why
- Added a **depth sweep with cross-validation** to the three pictures: one 100-point plot can mislead, a bias-variance curve doesn't.
- Resampling is done **inside training only** via an `imblearn` Pipeline; the threshold is picked on **training folds**, never on the test set. Both mistakes are common and inflate scores.
- Every method is evaluated on accuracy, macro F1, class-1 precision and recall, plus raw TP/FN/FP counts, then **re-checked with repeated CV**.

## Key results
| Method | Accuracy | Macro F1 | Class-1 recall | False positives |
|---|---|---|---|---|
| Baseline logistic regression | 0.985 | 0.518 | 0.02 (1 of 45) | 0 |
| class_weight = balanced | 0.660 | 0.421 | 0.60 | 1,003 |
| Threshold 0.09 | 0.979 | 0.539 | 0.07 | 20 |
| Random undersampling | 0.641 | 0.418 | **0.73** | 1,064 |
| SMOTE | 0.671 | 0.427 | 0.62 | 969 |
| **SMOTE + random forest** | 0.974 | **0.595** | 0.22 | 43 |

- **Accuracy is useless here:** the baseline is 98.5% accurate and finds 1 of 45 minority cases.
- Rebalancing buys recall with about 1,000 false alarms each. Worth it or not is a **business** call (cost of a miss vs a false alarm).
- **The model mattered more than the resampling:** a non-linear model gave the best macro F1, confirmed by repeated CV (0.606).
- Overfitting: unlimited-depth tree train 1.00 vs test 0.80; the CV-optimal depth was 2.

## How to run
```bash
pip install -r ../requirements.txt
jupyter notebook seminar_06_ml_in_practice.ipynb
```
Or open it in Google Colab and upload the files from `data/`. Paths are relative to this folder.

## AI-use declaration
This folder was produced with **Claude (Anthropic)** at Kerem Aviskan's request: the code, the notebook explanations and this README were drafted by the AI, then run end to end, and every interpretation was checked against the actual outputs. Seminar briefs, datasets and starter notebooks are from the IB2AD0 module (Warwick Business School, 2026-27). Kerem is responsible for reviewing, understanding and being able to explain all of it.
