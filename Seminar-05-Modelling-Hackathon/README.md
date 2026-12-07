# Seminar 5: Modelling Hackathon (pass / fail prediction)
**Notebook `5_02_Modelling_Hackathon`.** In-class test rehearsal: the data is prepared for you, and you build it into a model.

## The brief
Predict whether a student passes (any grade without a "D") from `students_two.csv` (145 students, 13 features), using any approach or tool.

## What's in this folder
| File | What it is |
|---|---|
| `seminar_05_modelling_hackathon.ipynb` | Full solution, executed |
| `data/students_two.csv` | Seminar dataset |

## Approach and why
- Reproduced the provided preparation step by step (one-hot, ordinal and binary encodings, removal of impossible codes) and **fixed one leak**: scaling now happens after the split.
- With only 140 rows, a single test split is noise, so models are compared with **repeated stratified CV** (5 folds × 10 repeats) before touching the test set.
- **Baseline first**, macro F1 as the main metric, and **fail recall** reported because catching at-risk students is the point.
- Tuned the strongest candidates (random forest, GBDT), then evaluated **once** on the held-out test set.

## Key results
| Model (test set, 28 students) | Accuracy | Macro F1 | Failing students caught |
|---|---|---|---|
| Always predict "pass" | 0.750 | 0.429 | 0 / 7 |
| Logistic regression (balanced) | 0.679 | 0.642 | **5 / 7** |
| **Random forest (tuned)** | 0.750 | **0.681** | 4 / 7 |
| GBDT (tuned) | 0.714 | 0.619 | 3 / 7 |

- CV standard deviations (0.07 to 0.12) are as big as the gaps between models: with this little data, the top models are statistically tied.
- The tuned GBDT overfits (train 0.905 vs test 0.619 macro F1).
- If early intervention is the goal, the balanced logistic regression (5 of 7 caught) is defensible despite its lower F1. **The metric follows the use case.**
- `Student_Age` and `Scholarship` are the most important features by both importance measures.

## How to run
```bash
pip install -r ../requirements.txt
jupyter notebook seminar_05_modelling_hackathon.ipynb
```
Or open it in Google Colab and upload the files from `data/`. Paths are relative to this folder.

## AI-use declaration
This folder was produced with **Claude (Anthropic)** at Kerem Aviskan's request: the code, the notebook explanations and this README were drafted by the AI, then run end to end, and every interpretation was checked against the actual outputs. Seminar briefs, datasets and starter notebooks are from the IB2AD0 module (Warwick Business School, 2026-27). Kerem is responsible for reviewing, understanding and being able to explain all of it.
