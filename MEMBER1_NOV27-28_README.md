# FrameLens — Member 1 (Data/NLP), November 27–28

This delivery extends the supplied Member 2 ZIP. Every original file is preserved byte-for-byte, including the baseline notebook, model and locked datasets. New files are separate.

## November 27
- Completed training-only exploratory data analysis: class balance, topic and outlet distributions, sentence length, and linguistic counts (five PNG charts and corresponding CSVs).
- Implemented nine transparent linguistic features in `src/data_nlp.py`: word and character counts, mean word length, exclamations, questions, double quotes, negation, hedging and intensification. Word lists are illustrative, not validated bias lexicons. No outlet, topic, opinion labels or gold biased-word annotations are model inputs.
- Compared TF-IDF only, linguistic only, and their combination with the same Logistic Regression settings and five grouped training folds. Scaling and TF-IDF are fitted inside each fold.
- Finalized starting TF-IDF configuration: word unigrams/bigrams, min_df=1, max_df=1.0, no vocabulary cap, no stopword removal, no sublinear TF, default token pattern and L2 normalization. This retains the previous baseline; Member 2 can tune it later. See `reports/data_nlp/tfidf_config.json`.

## November 28
- Verified preprocessing on all 3,673 cleaned rows and both splits; no mismatches, invalid mappings, missing required cells or empty normalized sentences. Train: 2,938; holdout: 735. The split reconstructs the cleaned dataset exactly. No shared article IDs or normalized sentences between train and test.
- Found three duplicate normalized training rows (beyond the first occurrence) and one normalized sentence with conflicting labels. Original CV folds 3 and 4 each have one overlapping normalized sentence. Preserved the locked CSVs and historical baseline results. Added `leakage_safe_groups` to merge article groups linked by identical normalized sentences. All five revised folds have zero shared article IDs and exact normalized sentences. The conflicting annotation remains unresolved; review with the team rather than silently changing labels.
- 32 synthetic unknown article IDs (23 train, 9 holdout) mean actual source separation cannot be guaranteed. URL aliases and paraphrases are not checked. These are limitations, not proof of complete absence of leakage.
- Prepared seven original synthetic smoke-test sentences covering neutral, loaded, hedged, negated, quoted, mixed and formatting cases. Raw and normalized text are in `demo_test_texts.csv`; not gold-labeled evaluation data.

## Actual results (mean of five training-validation folds)

| Features | Original CV macro F1 | Duplicate-safe CV macro F1 | Safe CV accuracy |
|---|---:|---:|---:|
| TF-IDF | 0.700612 | 0.705541 | 0.706265 |
| Linguistic only | 0.553388 | 0.544999 | 0.558213 |
| Combined | 0.700478 | 0.696649 | 0.697411 |

Retain TF-IDF only for the next stage. These are preliminary validation estimates, not final test results. The changed folds mean safe-CV scores should not be compared directly with historical baseline scores as evidence of model improvement. No holdout predictions or metrics were generated.

## Run / study
Open `notebooks/02_data_nlp.ipynb`. From the project root in the existing Python environment:

```powershell
python -m pip install -r requirements-data-nlp.txt
python -m src.data_nlp
```

Tested in Linux with the existing ML dependencies and Matplotlib 3.10.8. Windows was not independently tested. The notebook displays the generated figures and tables; uncomment main() to regenerate them. The source script ran successfully, but notebook kernel execution failed in this environment; notebook structure was validated.

## Handoff to Member 2
Use the same unchanged train.csv/test.csv. For all subsequent model comparisons and tuning, use identical duplicate-safe grouped CV folds:

```python
from src.data_nlp import leakage_safe_groups
from sklearn.model_selection import StratifiedGroupKFold
from src.train import load_training_data, SEED
train = load_training_data()
groups = leakage_safe_groups(train)
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
splits = list(cv.split(train.model_text, train.label, groups))
```

Fit vectorizer inside each fold. Do not use the held-out data for tuning. Re-run all classifiers on the same new folds for fair comparison. Member 2's Nov 27–28 model implementation/tuning and Member 3's UI/XAI remain outside this delivery. Keep the existing Git clone and merge only new files; no Git history is bundled.
