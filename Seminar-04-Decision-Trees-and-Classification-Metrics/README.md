# Seminar 4: Classification Metrics and Decision Trees
**Session 4 seminar (Ziyu Wang); notebook `4_01_Decision_Trees`.** Accuracy vs precision, recall and F1; hyperparameter tuning with cross-validation; the end-of-notebook TASK.

## The brief
1. Slide 2.2: a dropout model is 88% accurate when 9 in 10 students complete. Is it any good?
2. Build and evaluate a decision tree on the Wisconsin breast cancer data; tune it with randomised search and 5-fold CV.
3. **TASK:** *"Re-optimise the model according to macro recall and evaluate the results."*

## What's in this folder
| File | What it is |
|---|---|
| `seminar_04_decision_trees_metrics.ipynb` | Full solution, executed |
| `data/wdbc.data`, `data/wdbc.names` | UCI breast cancer (diagnostic) data, 569 tumours |

## Approach and why
- **Malignant coded as 1**, so "recall" means *cancers found*. (`load_breast_cancer` codes malignant as 0, which flips the meaning, and the course text gets it backwards.)
- **Scaler fit on training data only** (the course notebook leaks test information into the scaler). Seeded trees so results reproduce.
- Metrics computed **by hand from the confusion matrix** as well as with sklearn, so the formulas are concrete.
- Went beyond the TASK: tuned for **malignant recall** specifically, and tested **lower thresholds**, because a missed cancer costs far more than a false alarm.

## Key results
| Model | Accuracy | Macro recall | Missed cancers | False alarms | Depth |
|---|---|---|---|---|---|
| Baseline tree | 0.930 | 0.920 | 5 | 3 | 8 |
| Tuned for macro F1 | 0.904 | 0.899 | 5 | 6 | 8 |
| **TASK: tuned for macro recall** | **0.965** | **0.967** | **1** | 3 | 4 |

- The 88% dropout model is **worse than predicting "everyone completes"** (90% accuracy, 0 dropouts found).
- The macro-recall tree cut missed cancers from 5 to 1 with no extra false alarms, at half the depth.
- A threshold of 0.2 catches every cancer (0 missed) for 2 extra false alarms.
- **Caution:** the macro-F1 and macro-recall searches had almost identical CV scores (0.928 vs 0.927). On a 114-case test set, a 2 to 3 point difference isn't a reliable ranking.

## How to run
```bash
pip install -r ../requirements.txt
jupyter notebook seminar_04_decision_trees_metrics.ipynb
```
Or open it in Google Colab and upload the files from `data/`. Paths are relative to this folder.

## AI-use declaration
This folder was produced with **Claude (Anthropic)** at Kerem Aviskan's request: the code, the notebook explanations and this README were drafted by the AI, then run end to end, and every interpretation was checked against the actual outputs. Seminar briefs, datasets and starter notebooks are from the IB2AD0 module (Warwick Business School, 2026-27). Kerem is responsible for reviewing, understanding and being able to explain all of it.
