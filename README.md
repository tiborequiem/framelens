# FrameLens

> **Explainable Machine Learning for News Media Bias Detection**

[![Python](https://img.shields.io/badge/Python-3.10%2B-00aaff.svg?style=flat-square&labelColor=000000)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-e6004c.svg?style=flat-square&labelColor=000000)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF%20%2B%20Linear%20ML-00e676.svg?style=flat-square&labelColor=000000)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/Dataset-BABE%20SG2%20%7C%203%2C673%20rows-ffb300.svg?style=flat-square&labelColor=000000)](#dataset-leakage-audit--feature-ablation)

FrameLens is an **explainable machine learning workbench** that analyzes news articles sentence by sentence to surface language patterns statistically associated with media bias. Built on the **BABE (Bias Annotations By Experts)** benchmark dataset, it pairs a leakage-safe Scikit-learn NLP pipeline with an interactive Neobrutalist Streamlit dashboard.

---

## Table of Contents

- [Overview & Architecture](#overview--architecture)
- [Model Benchmarks](#model-benchmarks)
- [Quick Start](#quick-start)
- [Dataset, Leakage Audit & Feature Ablation](#dataset-leakage-audit--feature-ablation)
- [Explainability (XAI)](#explainability-xai)
- [Dashboard Features](#dashboard-features)
- [Project Structure](#project-structure)
- [Reproducing Experiments](#reproducing-experiments)
- [Limitations & Ethics](#limitations--ethics)
- [References & Acknowledgments](#references--acknowledgments)

---

## Overview & Architecture

FrameLens treats bias detection as a **binary sentence-level classification** task (`0 = Non-biased`, `1 = Biased`) combined with article-level aggregation and transparent linear feature attribution.

![FrameLens End-to-End Architecture](assets/architecture_pipeline.png)

### Runtime Model Resolution
`src/predict.py` decouples the Streamlit UI from model artifacts using a three-tier resolution chain:
1. `models/best_model.joblib` — final selected pipeline (reserved for post-tuning final training).
2. `models/baseline_logistic_regression.joblib` — **currently active on disk** (`TF-IDF + LogisticRegression`, `C=1.0`, fitted on all 2,938 training sentences).
3. Deterministic mock stub — fallback only if no `.joblib` artifact is present.

---

## Model Benchmarks

Four classifiers were benchmarked against a majority-class baseline (`DummyClassifier`) using **duplicate-safe 5-fold `StratifiedGroupKFold` cross-validation** on `data/train.csv` (`2,938` sentences), optimizing **Macro F1** across `672` `GridSearchCV` candidates (`src/experiments.py`).

![Model Benchmarks: Preliminary vs Tuned CV and Fold Stability](assets/model_benchmarks.png)

### Cross-Validation Summary (`reports/tuned_comparison.csv`)

| Model | Tuned Macro F1 | ± SD | Accuracy | Non-biased F1 | Biased F1 | Preliminary F1 | Best Tuned Hyperparameters |
|---|---:|---:|---:|---:|---:|---:|---|
| **Logistic Regression** | **0.7166** | 0.0088 | **0.7168** | 0.7227 | **0.7105** | 0.7055 | `C=2.5`, `ngram=(1,2)`, `max_features=15000`, `max_df=0.9`, `sublinear_tf=False` |
| **Multinomial Naive Bayes** | 0.7157 | 0.0147 | 0.7168 | **0.7329** | 0.6984 | 0.6932 | `alpha=1.0`, `ngram=(1,1)`, `min_df=2`, `max_df=0.9`, `sublinear_tf=True` |
| **Linear SVM** | 0.7148 | **0.0070** | 0.7151 | 0.7229 | 0.7067 | **0.7088** | `C=0.1`, `ngram=(1,2)`, `max_features=15000`, `max_df=0.9`, `sublinear_tf=True` |
| **Random Forest** | 0.6974 | 0.0109 | 0.6978 | 0.6948 | 0.7000 | 0.6852 | `n_estimators=150`, `max_depth=40`, `ngram=(1,1)`, `max_features=5000`, `min_df=2` |
| **Majority Baseline** | — | 0.0003 | 0.5071 | 0.6730 | 0.0000 | 0.3365 | `strategy="most_frequent"` |

> **Hold-out Integrity**: The `735`-sentence test split (`data/test.csv`) has **never been evaluated** during EDA, baseline training, or hyperparameter tuning (`"held_out_test_evaluated": false` in `reports/tuned_best_params.json`).

---

## Quick Start

### Prerequisites
- Python **3.10+** (verified on Python 3.13.5)
- `pip`

### Installation

```bash
# Clone the repository
git clone https://github.com/tiborequiem/framelens.git
cd framelens

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .\.venv\Scripts\activate       # Windows PowerShell

# Install project dependencies
pip install -r requirements.txt
```

### Launch the Streamlit Workbench

```bash
streamlit run app/app.py
```

The app opens at `http://localhost:8501` with three interactive tabs:
- **Article Analyzer** — Sentence-level bias predictions, confidence bars, term highlights, and a 3D Sentence Confidence Projection.
- **Global XAI** — Interactive global coefficient explorer (`top_n` slider from 5 to 25 terms per class).
- **Model Benchmarks** — Verified cross-validation tables and comparisons read directly from `reports/*.csv`.

---

## Dataset, Leakage Audit & Feature Ablation

FrameLens uses the cleaned **BABE SG2** dataset (`data/babe_clean.csv`, Spinde et al., EMNLP 2021):

| Split | Sentences | Non-biased (`0`) | Biased (`1`) | Distinct `news_link` IDs | Overlap with Other Split |
|---|---:|---:|---:|---:|---|
| `data/train.csv` (80%) | 2,938 | 1,490 | 1,448 | 1,694 | 0 shared IDs / 0 shared sentences |
| `data/test.csv` (20%) | 735 | 373 | 362 | 433 | Locked hold-out (untouched) |
| **`data/babe_clean.csv` (Total)** | **3,673** | **1,863** | **1,810** | **2,127** | Reconstructs cleanly (`100%`) |

![Dataset & Feature Ablation Insights](assets/dataset_and_features.png)

### Key Data Engineering Decisions (`src/data_nlp.py` & `src/train.py`)
- **Dual-Text Representation**: `original_text` is preserved verbatim for display and XAI highlighting, while `model_text` applies deterministic normalization (`lowercase` → strip HTML tags → collapse whitespace) with zero preprocessing mismatches across all 3,673 rows.
- **Duplicate-Safe Grouping (`leakage_safe_groups`)**: An audit (`reports/data_nlp/leakage_audit.json`) uncovered `3` duplicate normalized training rows (and `1` conflicting label) across different `news_link` values, causing 1 overlapping sentence in original CV folds 3 and 4. Merging connected article groups reduced cross-fold leakage to **zero shared article IDs and zero shared normalized sentences** across all 5 folds (`reports/data_nlp/safe_cv_audit.json`).
- **Feature Ablation**: Adding 9 handcrafted linguistic features (word/char counts, mean word length, exclamations, questions, quotes, negations, hedges, intensifiers) dropped Logistic Regression safe-CV Macro F1 from **`0.7055`** (`TF-IDF Only`) to `0.6966` (`TF-IDF + Linguistic`), while `Linguistic Only` scored `0.5450`. **TF-IDF only** was retained.
- **TF-IDF Configuration**:
  - *Starting baseline (`src/train.py`)*: `ngram_range=(1, 2)`, `min_df=1`, `max_df=1.0`, `max_features=None`, `sublinear_tf=False`, no stopword removal.
  - *Tuned Logistic Regression (`reports/tuned_best_params.json`)*: `ngram_range=(1, 2)`, `min_df=1`, `max_df=0.9`, `max_features=15000`, `sublinear_tf=False`, `C=2.5`.
- **No Outlet/Topic Leakage**: As shown in the outlet chart above, sources like Breitbart, Alternet, and Federalist skew heavily toward `Biased` while Reuters and USA Today skew `Non-biased`. Outlet and topic columns are strictly excluded from model features.

---

## Explainability (XAI)

FrameLens provides two complementary layers of interpretability via `src/xai.py`:

### 1. Global Feature Weights
The diverging bar chart below shows the actual top positive and negative coefficients learned by the active pipeline (`models/baseline_logistic_regression.joblib`):

![Global XAI Top Learned Weights](assets/global_xai_weights.png)

> **Why function words and entities appear**: Without stopword removal, words such as `said` (`-3.427`) and `according` (`-1.146`) strongly correlate with factual reporting in BABE, whereas topic/pronoun tokens like `trump` (`+2.383`) or `you` (`+1.577`) correlate with opinionated framing in the training corpus. This directly illustrates why FrameLens displays `XAI_LIMITATION_NOTE` on every XAI view.

### 2. Sentence-Level Term Attribution
For any input sentence, `explain_sentence()` computes per-feature contributions as `tfidf_value × weight` and highlights influential n-grams in the UI. Example output from `predict_article()` using `models/baseline_logistic_regression.joblib`:

> **Sentence 1:** *"The committee met on Tuesday to discuss the new budget proposal."*  
> **Prediction:** `Non-biased` • **69.9%** confidence  
> **Top Signals:** `tuesday` (`-0.2081`) · `on` (`-0.1883`) · `on tuesday` (`-0.1708`) · `tuesday to` (`-0.0839`) · `met` (`-0.0737`)

> **Sentence 2:** *"Opponents slammed the plan as yet another reckless and disgraceful decision."*  
> **Prediction:** `Biased` • **64.1%** confidence  
> **Top Signals:** `slammed` (`+0.1489`) · `opponents` (`+0.1100`) · `yet` (`+0.0964`) · `and` (`+0.0872`) · `decision` (`-0.0707`)

---

## Dashboard Features

`app/app.py` implements a **Neobrutalist** editorial interface (`#fffdf2` cream canvas, sharp `0px` corners, hard `#000000` shadows, Space Mono typography, `#e6004c` Biased / `#00aaff` Non-biased / `#00e676` Winner accents, an animated 3D CSS newspaper header, and `prefers-reduced-motion` support):

- **Article Analyzer**: Paste custom news text or load preset cases from `reports/data_nlp/demo_test_texts.csv`; inspect article-level bias share, sentence confidence cards, and inline highlighted n-grams.
- **Interactive Sentence Confidence Projection**: Interactive WebGL-style 3D canvas visualizing sentence sequence vs. prediction confidence with 3D Bars/Points modes, Iso/Top/Side camera presets, hover/click inspection, and top-term billboard labels.
- **Global XAI**: Adjustable `top_n` slider (5–25), diverging horizontal bar plots, and exact coefficient tables.
- **Model Benchmarks**: Displays verified tables and pipeline-colored bars sourced directly from `reports/tuned_comparison.csv` and `reports/preliminary_comparison.csv`.

---

## Project Structure

```text
framelens/
├── app/
│   └── app.py                          # Streamlit Neobrutalist workbench & 3D sentence projection
├── assets/
│   ├── architecture_pipeline.png       # End-to-end architecture & model resolution diagram
│   ├── dataset_and_features.png        # Feature ablation & outlet skew chart
│   ├── global_xai_weights.png          # Global top Logistic Regression coefficients
│   └── model_benchmarks.png            # Preliminary vs. tuned CV Macro F1 & fold stability
├── data/
│   ├── babe_clean.csv                  # 3,673 cleaned BABE SG2 sentences
│   ├── final_labels_SG2.csv            # Raw BABE SG2 dataset
│   ├── train.csv                       # 2,938 training sentences (locked 80% split)
│   └── test.csv                        # 735 hold-out sentences (locked 20% split, untouched)
├── models/
│   └── baseline_logistic_regression.joblib  # Active TF-IDF + Logistic Regression demo pipeline
├── notebooks/
│   ├── 02_data_nlp.ipynb               # EDA, leakage audit, and linguistic feature trials
│   └── 03_model_training.ipynb         # Baseline & model training walkthrough
├── reports/
│   ├── baseline_config.json            # Baseline parameters, SHA-256, and package versions
│   ├── baseline_fold_metrics.csv       # 5-fold baseline metrics
│   ├── baseline_results.csv            # Baseline summary (Majority vs. LogReg)
│   ├── preliminary_comparison.csv      # Untuned 4-model safe-CV comparison
│   ├── preliminary_fold_metrics.csv    # Untuned per-fold metrics
│   ├── tuned_best_params.json          # Winning GridSearchCV parameters per classifier
│   ├── tuned_comparison.csv            # Tuned 4-model safe-CV summary
│   ├── tuned_fold_metrics.csv          # Tuned per-fold metrics
│   ├── tuning_top_candidates.csv       # Top 5 GridSearchCV candidates per classifier
│   ├── final_report.md                 # 14-section project report skeleton
│   └── data_nlp/                       # Leakage audits, TF-IDF config, EDA CSVs/PNGs, demo texts
├── src/
│   ├── __init__.py
│   ├── data_nlp.py                     # Linguistic features, EDA, and leakage_safe_groups()
│   ├── evaluate.py                     # Accuracy, Macro F1, and per-class Precision/Recall/F1
│   ├── experiments.py                  # Preliminary comparison + GridSearchCV 4-model tuning
│   ├── predict.py                      # Model loading, sentence splitting, inference + XAI
│   ├── train.py                        # Text normalization, training loader, baseline runner
│   └── xai.py                          # Global weights, sentence attribution, HTML highlighting
├── Clean.ipynb                         # Dataset cleaning and initial train/test split
├── explore.py                          # Initial dataset exploration script
├── requirements.txt                    # Core runtime & UI dependencies
├── requirements-ml.txt                 # Pinned ML experiment environment
└── requirements-data-nlp.txt           # Data/NLP analysis dependencies
```

---

## Reproducing Experiments

Run all commands from the repository root (`framelens/`):

```bash
# 1. Run Data/NLP EDA, leakage audits, and feature ablation
pip install -r requirements-data-nlp.txt
python -m src.data_nlp
# Outputs: reports/data_nlp/*.csv, *.json, *.png

# 2. Train preliminary baseline (Majority vs. TF-IDF + Logistic Regression)
python -m src.train
# Outputs: reports/baseline_*, models/baseline_logistic_regression.joblib

# 3. Run 4-model preliminary comparison & GridSearchCV hyperparameter tuning
python -m src.experiments
# Outputs: reports/preliminary_*, reports/tuned_*, reports/tuning_top_candidates.csv
```

> To deploy a final tuned model into the dashboard, retrain the winning Logistic Regression configuration (`reports/tuned_best_params.json`) on `data/train.csv`, save it as `models/best_model.joblib`, and run a single-pass final evaluation on `data/test.csv`.

---

## Limitations & Ethics

| Limitation | Mitigation in FrameLens |
|---|---|
| **Bag-of-words blindness** — TF-IDF misses sarcasm, negation scope across clauses, and multi-sentence framing | Sentence-level scope banner displayed prominently in the UI |
| **Statistical correlation ≠ inherent bias** — Topic words or stopwords can carry high weights | `XAI_LIMITATION_NOTE` rendered on every Global XAI and sidebar view |
| **Corpus scope** — BABE covers English-language US/Western news outlets from a specific annotator pool | Documented as a language-pattern indicator, not a general "truth" detector |
| **Synthetic unknown URLs** — `32` rows (`23` train, `9` test) have synthetic `unknown_link_*` IDs; paraphrases are not deduplicated | Logged explicitly in `reports/data_nlp/leakage_audit.json` |
| **Test set reserved** — Reported numbers reflect 5-fold CV on `train.csv` only | Honest CV reporting; `data/test.csv` remains untouched |

> **Scope Statement**: *FrameLens detects language patterns associated with bias in the BABE training data. It does not establish factual truth, publisher trustworthiness, author intent, or political ideology.*

---

## References & Acknowledgments

- **Spinde, T., Plank, M., Krieger, J.-D., Ruas, T., Gipp, B., & Aizawa, A.** (2021). *Neural Media Bias Detection Using Distant Supervision With BABE - Bias Annotations By Experts*. EMNLP 2021.
- **scikit-learn** — TF-IDF vectorization, `StratifiedGroupKFold`, `GridSearchCV`, and linear/ensemble classifiers.
- **Streamlit** — Interactive Python dashboard framework.
- **Neobrutalist Design** — High-contrast editorial layout inspiration.

---

<div align="center">

**FrameLens** — *See the frame. Read the lens.*

</div>
