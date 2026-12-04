"""FrameLens Member 2 (Nov 27-28): 4-Classifier Comparison & Hyperparameter Tuning.

What this module does
---------------------
1. **Nov 27 — Preliminary 4-Model Comparison**:
   Builds Scikit-learn Pipelines (TF-IDF -> Classifier) for:
   - Majority baseline (DummyClassifier)
   - Multinomial Naive Bayes
   - Logistic Regression
   - Linear SVM (LinearSVC)
   - Random Forest
   Evaluates all five on Member 1's duplicate-safe 5-fold grouped CV splits.

2. **Nov 28 — Hyperparameter Tuning**:
   Uses GridSearchCV on the exact same duplicate-safe 5-fold CV splits
   (optimizing Macro F1) to tune both TF-IDF settings and each classifier's
   hyperparameters, then logs a clean comparison table.

Important: ``data/test.csv`` is NEVER loaded or evaluated here (reserved for Nov 29).

Run from the repository root:
    .venv/bin/python -m src.experiments
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data_nlp import leakage_safe_groups
from src.evaluate import classification_metrics
from src.train import LR_CONFIG, N_SPLITS, ROOT, SEED, TFIDF_CONFIG, load_training_data

REPORTS_DIR = ROOT / "reports"


def make_safe_cv_splits(train_df: pd.DataFrame) -> list[tuple]:
    """Create 5 duplicate-safe, article-grouped, stratified CV splits.

    Uses Member 1's ``leakage_safe_groups`` so neither article URLs nor
    identical normalized sentences can cross between fit and validation folds.
    """
    groups = leakage_safe_groups(train_df)
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    splits = list(cv.split(train_df["model_text"], train_df["label"], groups=groups))

    # Sanity guard: verify zero leakage in every fold.
    for fold_num, (fit_idx, val_idx) in enumerate(splits, start=1):
        shared_links = set(train_df["news_link"].iloc[fit_idx]) & set(
            train_df["news_link"].iloc[val_idx]
        )
        shared_texts = set(train_df["model_text"].iloc[fit_idx]) & set(
            train_df["model_text"].iloc[val_idx]
        )
        if shared_links or shared_texts:
            raise ValueError(f"Leakage detected in fold {fold_num}.")

    return splits


def build_preliminary_models() -> dict[str, Pipeline]:
    """Nov 27: Create unfitted Pipelines using the frozen starting TF-IDF config."""
    return {
        "Majority baseline": Pipeline([
            ("classifier", DummyClassifier(strategy="most_frequent")),
        ]),
        "Multinomial Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(**TFIDF_CONFIG)),
            ("classifier", MultinomialNB()),
        ]),
        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(**TFIDF_CONFIG)),
            ("classifier", LogisticRegression(**LR_CONFIG)),
        ]),
        "Linear SVM": Pipeline([
            ("tfidf", TfidfVectorizer(**TFIDF_CONFIG)),
            ("classifier", LinearSVC(random_state=SEED)),
        ]),
        "Random Forest": Pipeline([
            ("tfidf", TfidfVectorizer(**TFIDF_CONFIG)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200, random_state=SEED, n_jobs=-1
                ),
            ),
        ]),
    }


def evaluate_models_cv(
    models: dict[str, Pipeline],
    X: pd.Series,
    y: pd.Series,
    splits: list[tuple],
) -> tuple[pd.DataFrame, pd.DataFrame]:

    """Fit and score every Pipeline on identical CV splits.

    Returns ``(fold_results, summary)`` sorted by Macro F1 descending.
    """
    rows = []
    for fold_num, (fit_idx, val_idx) in enumerate(splits, start=1):
        X_fit, y_fit = X.iloc[fit_idx], y.iloc[fit_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

        for name, estimator in models.items():
            model = clone(estimator)
            model.fit(X_fit, y_fit)
            preds = model.predict(X_val)
            scores = classification_metrics(y_val, preds)
            rows.append({
                "model": name,
                "fold": fold_num,
                "fit_rows": len(fit_idx),
                "validation_rows": len(val_idx),
                **scores,
            })

    fold_df = pd.DataFrame(rows)
    metric_cols = list(classification_metrics([0, 1], [0, 1]))
    summary = fold_df.groupby("model", sort=False)[metric_cols].mean()
    summary["macro_f1_std"] = fold_df.groupby("model", sort=False)["macro_f1"].std(
        ddof=0
    )
    summary = summary.reset_index().sort_values("macro_f1", ascending=False)
    return fold_df, summary


def get_tuning_specs() -> dict[str, tuple[Pipeline, dict]]:
    """Nov 28: Define each classifier Pipeline and its compact tuning grid.

    Each grid tests TF-IDF parameters (ngram_range, min_df, max_df,
    max_features, sublinear_tf) alongside the classifier's key parameters.
    """
    common_tfidf_grid = {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__min_df": [1, 2],
        "tfidf__max_df": [0.9, 1.0],
        "tfidf__max_features": [None, 15000],
        "tfidf__sublinear_tf": [False, True],
    }

    return {
        "Multinomial Naive Bayes": (
            Pipeline([
                ("tfidf", TfidfVectorizer(lowercase=True)),
                ("classifier", MultinomialNB()),
            ]),
            {
                **common_tfidf_grid,
                "classifier__alpha": [0.25, 0.5, 1.0, 2.0],
            },
        ),
        "Logistic Regression": (
            Pipeline([
                ("tfidf", TfidfVectorizer(lowercase=True)),
                (
                    "classifier",
                    LogisticRegression(
                        solver="lbfgs", max_iter=1000, random_state=SEED
                    ),
                ),
            ]),
            {
                **common_tfidf_grid,
                "classifier__C": [0.5, 1.0, 2.5, 5.0],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "Linear SVM": (
            Pipeline([
                ("tfidf", TfidfVectorizer(lowercase=True)),
                ("classifier", LinearSVC(random_state=SEED)),
            ]),
            {
                **common_tfidf_grid,
                "classifier__C": [0.1, 0.5, 1.0, 2.0],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "Random Forest": (
            Pipeline([
                ("tfidf", TfidfVectorizer(lowercase=True)),
                # Keep estimator n_jobs=1 because GridSearchCV already uses n_jobs=-1.
                ("classifier", RandomForestClassifier(random_state=SEED, n_jobs=1)),
            ]),
            {
                # Keep RF's grid compact since trees are slower on wide sparse TF-IDF.
                "tfidf__ngram_range": [(1, 1), (1, 2)],
                "tfidf__min_df": [2, 5],
                "tfidf__max_df": [0.9],
                "tfidf__max_features": [5000],
                "tfidf__sublinear_tf": [True],
                "classifier__n_estimators": [150, 300],
                "classifier__max_depth": [None, 40],
                "classifier__min_samples_split": [2, 5],
            },
        ),
    }


def tune_models_cv(
    X: pd.Series,
    y: pd.Series,
    splits: list[tuple],
) -> tuple[dict[str, Pipeline], pd.DataFrame, dict[str, dict]]:
    """Run GridSearchCV (Macro F1) for all four classifiers on safe CV splits.

    Returns:
        - ``tuned_models``: dict of unfitted Pipelines configured with best params
        - ``search_summary``: top CV candidate configs per model
        - ``best_params_log``: JSON-serializable dict of winning hyperparameters
    """
    tuned_models: dict[str, Pipeline] = {}
    search_rows: list[pd.DataFrame] = []
    best_params_log: dict[str, dict] = {}

    for name, (pipe, param_grid) in get_tuning_specs().items():
        search = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            scoring="f1_macro",
            cv=splits,
            n_jobs=-1,
            refit=False,
        )
        search.fit(X, y)

        best_params = search.best_params_
        best_score = float(search.best_score_)
        n_candidates = len(search.cv_results_["params"])
        print(f"Tuned {name} ({n_candidates} candidates) -> best CV Macro F1: {best_score:.4f}")

        # Build an unfitted Pipeline with the winning hyperparameters for clean CV logging.
        tuned_pipe = clone(pipe).set_params(**best_params)
        tuned_models[name] = tuned_pipe

        best_params_log[name] = {
            "best_cv_macro_f1": round(best_score, 6),
            "best_params": best_params,
            "candidates_tested": n_candidates,
        }

        cv_df = pd.DataFrame({
            "model": name,
            "rank": search.cv_results_["rank_test_score"],
            "mean_macro_f1": search.cv_results_["mean_test_score"],
            "std_macro_f1": search.cv_results_["std_test_score"],
            "params": [json.dumps(p, default=str) for p in search.cv_results_["params"]],
        }).sort_values("rank")
        search_rows.append(cv_df.head(5))

    return tuned_models, pd.concat(search_rows, ignore_index=True), best_params_log


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    train_df = load_training_data()
    X = train_df["model_text"]
    y = train_df["label"]
    splits = make_safe_cv_splits(train_df)

    # --- Nov 27: Preliminary 4-model comparison (plus majority baseline) ---
    prelim_models = build_preliminary_models()
    prelim_folds, prelim_summary = evaluate_models_cv(prelim_models, X, y, splits)
    prelim_folds.to_csv(
        REPORTS_DIR / "preliminary_fold_metrics.csv", index=False, float_format="%.6f"
    )
    prelim_summary.to_csv(
        REPORTS_DIR / "preliminary_comparison.csv", index=False, float_format="%.6f"
    )

    print("=== Nov 27: Preliminary Comparison (Duplicate-Safe 5-Fold CV) ===")
    print(
        prelim_summary[["model", "accuracy", "macro_f1", "macro_f1_std"]]
        .round(4)
        .to_string(index=False)
    )

    # --- Nov 28: Hyperparameter tuning via StratifiedGroupKFold (Macro F1) ---
    tuned_models, top_candidates, best_params_log = tune_models_cv(X, y, splits)
    tuned_folds, tuned_summary = evaluate_models_cv(tuned_models, X, y, splits)

    top_candidates.to_csv(
        REPORTS_DIR / "tuning_top_candidates.csv", index=False, float_format="%.6f"
    )
    tuned_folds.to_csv(
        REPORTS_DIR / "tuned_fold_metrics.csv", index=False, float_format="%.6f"
    )
    tuned_summary.to_csv(
        REPORTS_DIR / "tuned_comparison.csv", index=False, float_format="%.6f"
    )

    tuning_metadata = {
        "stage": "Nov 27-28: preliminary 4-model comparison & CV hyperparameter tuning",
        "cv": "StratifiedGroupKFold (n_splits=5, shuffle=True, random_state=42, leakage_safe_groups)",
        "primary_metric": "macro_f1",
        "held_out_test_evaluated": False,
        "models": best_params_log,
    }
    (REPORTS_DIR / "tuned_best_params.json").write_text(
        json.dumps(tuning_metadata, indent=2, default=str) + "\n", encoding="utf-8"
    )

    print("\n=== Nov 28: Tuned Models (Duplicate-Safe 5-Fold CV) ===")
    print(
        tuned_summary[["model", "accuracy", "macro_f1", "macro_f1_std"]]
        .round(4)
        .to_string(index=False)
    )
    print("\nSaved reports to reports/ (held-out test.csv untouched).")


if __name__ == "__main__":
    main()
