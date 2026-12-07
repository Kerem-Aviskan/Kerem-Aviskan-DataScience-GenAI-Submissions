# Seminar 9: AI Applications and Agentic AI, Build Your Own RAG
**Session 9 seminar (Dr Menghan Cui).** Retrieval-augmented generation (RAG) with NotebookLM, plus AI agents.

## The brief
Download `NotebookLM.zip` (the module's lecture and seminar slides) from my.wbs, add all files as sources in **NotebookLM**, and *"start asking questions of the data and building products."*

## What's in this folder
| File | What it is |
|---|---|
| `seminar_09_rag.ipynb` | A transparent RAG pipeline built in Python from the slides, with a retrieval evaluation, NotebookLM steps and questions, and agent concepts |
| `data/NotebookLM/` | **Not in the repo** (module teaching materials). Unzip `NotebookLM.zip` here to index all 16 PDFs |

## Approach and why
NotebookLM is a black box, so I **rebuilt its pipeline** to see and test each stage from slides 2.2 to 2.5: chunk by slide (keeping source + page for citations) → embed (TF-IDF, word vs character n-grams) → vector store → cosine semantic search → the slides' augmented-prompt template ("if you don't know, say you don't know") → answer with citations.
**Retrieval is measured, not assumed:** test questions are mapped to the exact slide that answers them, and the embedding is picked by hit rate.

## Key results
*(Saved outputs use the two seminar decks available at build time, Sessions 4 and 6, which are both part of the zip; 37 unique slide chunks.)*
- Hit@3 = **86%** for both embeddings; word TF-IDF wins hit@1 (**71%** vs 57%), so it's selected. The theoretically "better" character n-grams lost on the data.
- **The shared miss teaches the key RAG lesson:** "What is k-fold cross validation?" fails because the slide never uses those words ("split your training data into k separate chunks"). Lexical search can't bridge vocabulary gaps; neural embeddings can.
- Out-of-scope question (Turkey's GDP): every similarity is 0.0, so the system answers **"I don't know"**. That's grounding working.

## How to run
```bash
pip install -r ../requirements.txt
jupyter notebook seminar_09_rag.ipynb
```
Or open it in Google Colab and upload the files from `data/`. Paths are relative to this folder.

## AI-use declaration
This folder was produced with **Claude (Anthropic)** at Kerem Aviskan's request: the code, the notebook explanations and this README were drafted by the AI, then run end to end, and every interpretation was checked against the actual outputs. Seminar briefs, datasets and starter notebooks are from the IB2AD0 module (Warwick Business School, 2026-27). Kerem is responsible for reviewing, understanding and being able to explain all of it.
