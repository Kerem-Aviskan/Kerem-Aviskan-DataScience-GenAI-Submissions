# Seminar 3: Exploratory Data Analysis with Generative AI (Titanic)
**Session 3 seminar (Dr Menghan Cui).** "Have a conversation with the data": EDA of `titanic.csv`, using GenAI the way the best-practice slides recommend.

## The brief
Explore the Titanic dataset (891 passengers) for **issues and patterns**, writing code yourself or with AI, following slides 3.3 to 3.4: small, specific prompts, and know what output to expect before you generate it.

## What's in this folder
| File | What it is |
|---|---|
| `seminar_03_titanic_eda.ipynb` | Full EDA, executed with charts |
| `data/titanic.csv` | Seminar dataset |

## Approach and why
I follow the EDA process on slide 2.5: **univariate → bivariate → outliers → missing values → feature engineering.** Before every code block the notebook shows **the prompt** I'd give the AI and **what I expect to see**. That is the slides' core advice: if you can't predict the output, you can't check it.

## Key findings
- **Sex and class dominate:** women 74% survival vs men 19%; first-class women 97% vs third-class men 14%.
- **A confounder caught:** Cherbourg passengers survived more (55% vs 34% at Southampton), but 51% of them were first class. It's a class effect, not a port effect.
- **Data issues:** `Age` 20% missing and **not at random** (29% survival when missing vs 41%); `Cabin` 77% missing; `Fare` is **per ticket, not per person** (the £512 fares are 3 people on one ticket); 15 staff tickets at £0.
- **Engineered features with signal:** `Title` (Master 57% vs Mr 16%), family size (non-linear: alone 30%, 4 people 72%, 6 people 14%, 8 or more 0%), `has_cabin` (67% vs 30%).
- **GenAI lesson:** the useful moments were follow-up questions when an output contradicted my expectation, not the first chart the AI produced.

## How to run
```bash
pip install -r ../requirements.txt
jupyter notebook seminar_03_titanic_eda.ipynb
```
Or open it in Google Colab and upload the files from `data/`. Paths are relative to this folder.

## AI-use declaration
This folder was produced with **Claude (Anthropic)** at Kerem Aviskan's request: the code, the notebook explanations and this README were drafted by the AI, then run end to end, and every interpretation was checked against the actual outputs. Seminar briefs, datasets and starter notebooks are from the IB2AD0 module (Warwick Business School, 2026-27). Kerem is responsible for reviewing, understanding and being able to explain all of it.
