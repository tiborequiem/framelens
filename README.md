# FrameLens

> **Explainable Machine Learning for News Media Bias Detection**

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.38+-FF4B4B.svg)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5+-F7931E.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Overview

FrameLens is an **explainable machine learning workbench** that analyzes news articles sentence-by-sentence to detect language patterns associated with bias. Built on the **BABE (Bias Annotations By Experts)** benchmark dataset, it combines traditional ML pipelines with interactive explainability to provide transparent, interpretable bias detection.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         FRAMELENS ARCHITECTURE                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   ┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌────────────┐  │
│   │   BABE      │───▶│  Data       │───▶│  Feature    │───▶│  Model     │  │
│   │   Dataset   │    │  Cleaning   │    │  Extraction │    │  Training  │  │
│   │  (3,673     │    │  & Split    │    │  (TF-IDF)   │    │  (4 algos) │  │
│   │  sentences) │    │             │    │             │    │            │  │
│   └─────────────┘    └─────────────┘    └─────────────┘    └─────┬──────┘  │
│                                                                    │         │
│                              ┌────────────────────────────────────┘         │
│                              ▼                                                │
│                    ┌─────────────────────┐                                  │
│                    │  StratifiedGroupKFold│                                 │
│                    │  (5-fold, grouped by  │                                 │
│                    │   news_link)          │                                 │
│                    └──────────┬────────────┘                                 │
│                               │                                             │
│              ┌────────────────┼────────────────┐                            │
│              ▼               ▼                ▼                            │
│       ┌──────────┐   ┌─────────────┐  ┌──────────────┐                    │
│       │ Multinomial│  │  Logistic   │  │  Linear SVM  │                    │
│       │ Naive Bayes│  │  Regression │  │              │                    │
│       └──────────┘   └─────────────┘  └──────────────┘                    │
│              │               │                │                            │
│              └───────────────┼────────────────┘                            │
│                              ▼                                             │
│                    ┌─────────────────────┐                                 │
│                    │  Hyperparameter     │                                 │
│                    │  Tuning (GridSearch)│                                 │
│                    │  optimizing Macro F1│                                 │
│                    └──────────┬────────────┘                                 │
│                               │                                             │
│                              ▼                                              │
│                    ┌─────────────────────┐                                  │
│                    │  best_model.joblib  │◀── Final Selected Pipeline       │
│                    └──────────┬────────────┘                                 │
│                               │                                             │
│              ┌────────────────┼────────────────┐                            │
│              ▼               ▼                ▼                            │
│       ┌──────────┐   ┌─────────────┐  ┌──────────────┐                    │
│       │  Streamlit │   │  XAI Module │  │  Prediction  │                    │
│       │  Dashboard │   │  (coefs +   │  │  Interface   │                    │
│       │            │   │   sentence  │  │              │                    │
│       │            │   │   highlight)│  │              │                    │
│       └──────────┘   └─────────────┘  └──────────────┘                    │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Key Results

| Model | CV Macro F1 | Best Parameters |
|-------|-------------|-----------------|
| **Logistic Regression** | **0.7166** | C=2.5, ngram=(1,2), max_features=15000 |
| Multinomial Naive Bayes | 0.7157 | α=1.0, ngram=(1,1), sublinear_tf=True |
| Linear SVM | 0.7148 | C=0.1, ngram=(1,2), sublinear_tf=True |
| Random Forest | 0.6974 | n_estimators=150, max_depth=40 |
| Majority Baseline | 0.3365 | — |

> **Note**: All results are from **duplicate-safe 5-fold StratifiedGroupKFold CV** (grouped by `news_link`). The held-out test set (`data/test.csv`, 735 sentences) was **never evaluated** during development to prevent leakage.

---

## Quick Start

### Prerequisites
- Python 3.10+
- `pip` or `uv`

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd framelens

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Run the Streamlit Dashboard

```bash
# From project root
streamlit run app/app.py
```

The dashboard opens at `http://localhost:8501` with:
- **Article Analyzer** — Paste news text for sentence-level bias predictions
- **Global XAI** — View top biased/non-biased feature weights across the model
- **Model Benchmarks** — Compare cross-validation results across all 4 algorithms

---

## Project Structure

```
framelens/
├── app/
│   └── app.py                 # Streamlit dashboard (neobrutalist UI + 3D visualizations)
├── data/
│   ├── train.csv              # 2,938 training sentences (locked split)
│   ├── test.csv               # 735 hold-out sentences (never used in CV)
│   ├── babe_clean.csv         # Full cleaned BABE dataset
│   └── final_labels_SG2.csv   # Original BABE SG2 annotations
├── models/
│   ├── best_model.joblib      # Final selected pipeline (Logistic Regression)
│   └── baseline_logistic_regression.joblib
├── notebooks/
│   ├── 02_data_nlp.ipynb      # Data exploration & linguistic features
│   └── 03_model_training.ipynb # Model training walkthrough
├── reports/
│   ├── baseline_results.csv   # Preliminary 2-model baseline CV
│   ├── tuned_best_params.json # Final 4-model tuned hyperparameters
│   ├── tuned_comparison.csv   # Full tuned comparison (to be generated)
│   ├── preliminary_comparison.csv
│   └── data_nlp/              # Leakage audits, TF-IDF configs, demo texts
├── src/
│   ├── __init__.py
│   ├── data_nlp.py            # Linguistic features, leakage-safe grouping
│   ├── train.py               # Training pipeline, CV, artifact saving
│   ├── evaluate.py            # Classification metrics
│   ├── predict.py             # Inference + XAI integration
│   └── xai.py                 # Global coefficients + sentence highlighting
└── requirements*.txt          # Dependency files
```

---

## Methodology

### Dataset: BABE (Bias Annotations By Experts)
- **Source**: Spinde et al., EMNLP 2021
- **Size**: 3,673 sentences from news articles
- **Labels**: Binary sentence-level (0 = Non-biased, 1 = Biased)
- **Annotators**: Expert annotators with word-level bias span annotations
- **Split**: 80/20 stratified by article (`news_link`) — **zero overlap**

### Preprocessing Pipeline
```
Raw Text → lowercase → HTML tag removal → whitespace normalization → model_text
                                          ↓
                              Preserve original_text for display & XAI
```

### Feature Extraction
- **TF-IDF**: Word unigrams + bigrams
- **Configuration** (tuned):
  - `ngram_range=(1, 2)`
  - `min_df=1`, `max_df=0.9`
  - `max_features=15000`
  - `sublinear_tf=False`
  - No stopword removal

### Cross-Validation Strategy
```python
StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
    groups=leakage_safe_groups(train_df)  # Merges articles with identical normalized sentences
)
```
- **Groups**: `news_link` (article URL)
- **Leakage Protection**: Member 1 identified 3 duplicate normalized training rows + 1 conflicting label; `leakage_safe_groups()` merges affected article groups
- **Metric**: Macro F1 (primary), with per-class Precision/Recall/F1

---

## Models Compared

| Algorithm | Key Characteristics | Interpretability |
|-----------|---------------------|------------------|
| **Multinomial Naive Bayes** | Probabilistic, fast, strong text baseline | Feature log-prob ratios |
| **Logistic Regression** | Linear, calibrated probabilities, **best CV F1** | **Coefficient weights** |
| **Linear SVM** | Max-margin, robust to high-dim | Coefficient weights (via dual) |
| **Random Forest** | Ensemble, non-linear, handles interactions | Feature importance (Gini) |

> **Winner**: Logistic Regression (C=2.5) achieved **0.7166 Macro F1** — selected as `best_model.joblib`

---

## Explainability (XAI)

FrameLens provides **two complementary explainability layers**:

### 1. Global Feature Weights
Top terms pushing predictions toward **Biased** (+ weight) vs **Non-biased** (- weight):

```
┌─────────────────────────────────────────────────────────────────┐
│                    TOP BIASED-ASSOCIATED TERMS                  │
├─────────────────────────────────────────────────────────────────┤
│  ████████████████████████  disgraceful        +0.847            │
│  ██████████████████████    outrageous         +0.723            │
│  ████████████████████     reckless            +0.689            │
│  ████████████████         radical             +0.591            │
│  █████████████            slammed             +0.542            │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                   TOP NON-BIASED-ASSOCIATED TERMS               │
├─────────────────────────────────────────────────────────────────┤
│  ████████████████████████  according         -0.756            │
│  ██████████████████████    reported           -0.689            │
│  ██████████████████       announced           -0.634            │
│  ███████████████          committee           -0.578            │
│  ████████████             statement           -0.523            │
└─────────────────────────────────────────────────────────────────┘
```

### 2. Sentence-Level Highlighting
Individual sentences show influential n-grams with **TF-IDF × weight** contributions:

> **The committee met on Tuesday to discuss the new budget proposal.**  
> `Non-biased` • 87.3% confidence  
> **Signals**: `committee` (-0.124) · `proposal` (-0.089) · `discuss` (-0.071)

> **Opponents slammed the plan as yet another reckless and disgraceful decision.**  
> `Biased` • 92.1% confidence  
> **Signals**: `slammed` (+0.231) · `reckless` (+0.198) · `disgraceful` (+0.187) · `yet another` (+0.142)

---

## Dashboard Features

### Article Analyzer Tab
- **Input**: Paste any news article text
- **Output**: Sentence-by-sentence predictions with confidence scores
- **Visual**: Interactive **3D Sentence Confidence Projection** (WebGL canvas)
  - Drag to rotate, scroll to zoom, hover/click bars for details
  - Billboard labels show top contributing term per sentence
  - Modes: 3D Bars / Points; Iso / Top / Side camera presets

### Global XAI Tab
- Adjustable `top_n` slider (5–25 terms per class)
- Diverging horizontal bar charts for biased/non-biased terms
- Sortable data tables with exact weights

### Model Benchmarks Tab
- Reads saved CSVs from `reports/` (never fabricates data)
- Pipeline-colored comparison bars for Macro F1
- Full metrics tables with per-class breakdown

---

## Design Philosophy: Neobrutalist UI

The dashboard uses a **neobrutalist** design system:
- **Raw, stark, functional** — no rounded corners, no subtle shadows
- **High contrast** — black borders, visible grid, monospace typography
- **Vibrant semantic colors**:
  - **Hot Pink/Red** (`#e6004c`) → Biased
  - **Electric Cyan** (`#00aaff`) → Non-biased
  - **Neon Green** (`#00e676`) → Success/Final model
- **3D CSS Newspaper** header with floating animation
- **Respects `prefers-reduced-motion`** for accessibility

---

## Limitations & Ethics

| Limitation | Mitigation |
|------------|------------|
| **Bag-of-words blindness** — misses sarcasm, multi-sentence framing, subtle context | Explicit scope note in UI; sentence-level only |
| **Statistical association ≠ inherent bias** | `XAI_LIMITATION_NOTE` displayed on every XAI view |
| **BABE dataset bias** — Western news, English-only, specific annotator pool | Documented in scope; not a general "truth" detector |
| **No outlet/topic/author features** — by design | Prevents demographic/ideological proxy leakage |
| **Held-out test never evaluated** — CV estimates only | Honest reporting; test set reserved for future audit |

> **FrameLens detects language patterns associated with bias in the BABE training data. It does not establish factual truth, publisher trustworthiness, author intent, or political ideology.**

---

## Reproducing Experiments

### Train Baseline Models
```bash
python -m src.train
# Outputs: reports/baseline_results.csv, models/baseline_logistic_regression.joblib
```

### Run Data/NLP Analysis
```bash
pip install -r requirements-data-nlp.txt
python -m src.data_nlp
# Outputs: reports/data_nlp/*.csv, *.png, leakage_safe_groups()
```

### Full Tuning Pipeline
```bash
# See notebooks/03_model_training.ipynb for GridSearchCV over 4 models
# Best params saved to reports/tuned_best_params.json
```

### Generate Final Model
```bash
# Retrain best Logistic Regression on ALL train.csv with tuned params
# Save as models/best_model.joblib
```

---

## References

1. **Spinde et al.** (2021). *BABE: Bias Annotations By Experts*. EMNLP.
2. **Scikit-learn Documentation** — Pipelines, TF-IDF, Model Selection
3. **Streamlit Documentation** — Custom Components, Theming
4. **FrameLens Project Execution Plan** — Internal 14-section report structure

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Acknowledgments

- **BABE Dataset Authors** (Spinde et al.) for the expert-annotated benchmark
- **scikit-learn Team** for robust, interpretable ML primitives
- **Streamlit Team** for the rapid dashboard framework
- **Neobrutalism** design community for visual inspiration

---

<div align="center">

**Built with transparency, interpretability, and editorial rigor.**

*FrameLens — See the frame. Read the lens.*

</div>