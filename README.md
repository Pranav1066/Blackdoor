# Backdoor Trigger Detector — Detecting Poisoned LLM Training Data

An **AI security** tool that detects hidden **backdoor / data-poisoning triggers** in LLM training conversations. Data poisoning is one of the biggest emerging threats to fine-tuned models: an attacker slips poisoned samples into a training set so the model misbehaves when a secret trigger phrase appears. This project trains a classifier to **flag those poisoned samples before they ever reach the model**.

## What it does

- Trains a classifier on a labelled corpus of **24K poisoned** vs **10K clean/helpful** conversations.
- Uses **TF-IDF (word unigram–trigram) features** + **Logistic Regression** to learn the linguistic fingerprints of trigger-bearing data.
- Ships a **Streamlit app** where you can paste text or upload a `.txt` / `.json` conversation file and get a **poisoning probability score**.
- Persists the trained model (`trigger_classifier.joblib`) and vectorizer (`trigger_vectorizer.joblib`) for instant reuse — no retraining needed to run the detector.

## Why it matters

As more teams fine-tune open models on third-party or scraped data, **supply-chain poisoning** becomes a real risk. A lightweight, explainable detector like this can be run as a **pre-training data filter** to catch suspicious samples before they corrupt a model — a practical defensive-security guardrail for any fine-tuning pipeline.

## How it works

```
Conversations (poisoned + clean)
        │
        ▼
  Flatten turns to text
        │
        ▼
  TF-IDF (1–3 word n-grams)
        │
        ▼
  Logistic Regression  ──►  poisoned / clean  +  probability score
```

## Tech stack

- Python
- scikit-learn (`TfidfVectorizer`, `LogisticRegression`)
- Streamlit (interactive detection UI)
- joblib (model persistence)

## Setup

```bash
pip install scikit-learn streamlit joblib numpy
```

## Usage

**Train the classifier** (regenerates the `.joblib` files from the labelled data):

```bash
python app1.py
```

**Run the detection app:**

```bash
streamlit run app_streamlit.py
```

Then paste text or upload a conversation file to get a trigger probability.

## Dataset

- `Poisoned_Data_24K.json` — conversations containing backdoor triggers (label `1`)
- `Helpful_Data_10K.json` — clean, helpful conversations (label `0`)

Each sample is a `{"conversations": [{"value": "..."}]}` structure; all turns are concatenated into a single text string for classification.

> **Note on data & model files:** the full datasets (`Poisoned_Data_24K.json`, `Helpful_Data_10K.json`) and the trained artifacts (`*.joblib`) are **excluded from this repo for size** (the vectorizer alone exceeds GitHub's 100 MB limit). Running `python app1.py` retrains the classifier and regenerates the `.joblib` files from the datasets. The datasets are available on request.

## Possible extensions

- Add character-level n-grams to catch obfuscated/Unicode triggers.
- Compare against a transformer-based classifier for harder, paraphrased triggers.
- Expose a REST endpoint so it can run inline inside a fine-tuning data pipeline.

> ⚠️ Built for **defensive** research — detecting and filtering poisoned data, not creating it.
