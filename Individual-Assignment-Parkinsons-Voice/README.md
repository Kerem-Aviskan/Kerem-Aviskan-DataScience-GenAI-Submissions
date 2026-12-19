# Individual assignment: which Parkinson's voice model survives honest testing?

> **Archived project.** This branch keeps an earlier exploratory project. The submitted individual assignment is the PARHAF clinical coding project on the [`main`](../../../tree/main) branch.

IB2AD0 Data Science & Generative AI, 2026-27. Code and outputs referenced in my individual assignment essay.

## Question
Can a model tell people with Parkinson's disease from healthy people using only their voice, and how good is it really once the evaluation is honest?

## Data
- **Main:** Istanbul Parkinson's speech data. 252 participants (188 with Parkinson's, 64 healthy), three recordings each, 752 acoustic features. Sakar, C.O. et al. (2019) 'A comparative analysis of speech signal processing algorithms for Parkinson's disease classification and the use of the tunable Q-factor wavelet transform', *Applied Soft Computing*, 74, pp. 255-263. UCI Machine Learning Repository, dataset 470, doi:10.24432/C5MS4X, CC BY 4.0. File: `data/raw/uci470_istanbul/pd_speech_features.csv`.
- **Supplementary:** Oxford Parkinson's voice data (Little et al., 2007, *BioMedical Engineering OnLine*, 6, p. 23; UCI dataset 174, CC BY 4.0). File: `data/raw/parkinsons.data`.
- **Locked test set:** `data/locked_test_ids.csv`, the 51 participants (20%) set aside in step 1 and used once in step 7.

## How to run
```bash
pip install pandas numpy scipy scikit-learn matplotlib torch
python 01_eda.py      # then 02, 03 ... 07 in order
```
Paths are relative to this folder. Figures are written to `reports/`.

| Step | File | What it does | Module link |
|---|---|---|---|
| 1 | `01_eda.py` | Rows vs participants, duplicate, 20% locked test set, class balance, sex confounder, feature families, correlation, box plots | 2_05, 3_0X |
| 2 | `02_features.py` | Log transform of skewed features, removal of near-duplicates (752 to 429), rules saved to `data/features.json` | 2_01, 2_03, 2_04 |
| 3 | `03_honest_test.py` | Leaky (by recording) vs honest (by participant) cross-validation, dummy baseline | Session 4, 6_03 |
| 4 | `04_models.py` | Logistic regression, decision tree, random forest, gradient boosting; leakage gap; tuning | 4_01, 4_02, 5_01, 5_02 |
| 5 | `05_neural_net.py` | Small PyTorch network, training vs validation loss | 6_01, 6_02 |
| 6 | `06_families.py` | Honest AUC per feature family, PCA | 5_01, 6_X |
| 7 | `07_locked_test.py` | One-off evaluation on the 51 locked participants | Session 6 slide 19 |

## Results
Training set, 5-fold participant-level cross-validation unless stated.

| Model | AUC leaky | AUC honest |
|---|---|---|
| Always predict Parkinson's | 0.500 | 0.500 |
| Logistic regression | 0.899 | 0.801 |
| Decision tree (depth 4) | 0.690 | 0.696 |
| Random forest | 0.943 | 0.851 |
| Gradient boosting | 0.967 | 0.889 |

- Best feature family: MFCC alone, AUC 0.841. 125 PCA components hold 90% of the variance of the 429 features.
- Neural network: validation loss lowest around epoch 75, then rises (overfitting); validation AUC about 0.91 on a single split.
- **Locked test (51 participants, gradient boosting, run once):** AUC 0.838, balanced accuracy 0.666. 36 of 38 participants with Parkinson's detected; 5 of 13 healthy participants correctly identified. AUC 0.784 for men (20), 0.862 for women (31).

## Supplementary: cross-hospital check
`supplementary/S_05_external_validation.py` and `supplementary/S_07_threshold_recalibration.py` train on Oxford and test on Istanbul with 16 shared features. Random forest AUC 0.777, but 94% of participants flagged at the 0.5 threshold; labelling 10 local participants closes 54% of the gap to the best possible threshold.

## AI use
Code written with AI assistance (Claude, Gemini, Antigravity), then run and checked by me on my own machine. The essay's AI declaration gives the details.
