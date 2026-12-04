"""FrameLens explainability helpers (coefficient extraction & word highlighting).

Provides two complementary explainability layers for linear TF-IDF pipelines:
1. Global top positive/negative features learned across the training set.
2. Sentence-level influential term contributions (``tfidf_value * weight``).

Limitation: A high weight reflects statistical association in the training data,
not proof that a word is inherently biased in every context.
"""
from __future__ import annotations

import html
import re
from typing import Any

import numpy as np
from sklearn.pipeline import Pipeline

XAI_LIMITATION_NOTE = (
    "Feature weights reflect statistical associations in the BABE training data, "
    "not proof that a word is inherently biased."
)


def _get_linear_weights(pipeline: Pipeline) -> np.ndarray | None:
    """Extract 1D class-1 feature weights from supported TF-IDF classifiers."""
    classifier = pipeline.named_steps.get("classifier")
    if classifier is None:
        return None

    if hasattr(classifier, "coef_"):
        coef = np.asarray(classifier.coef_)
        weights = coef[0] if coef.ndim > 1 else coef
        classes = list(getattr(classifier, "classes_", [0, 1]))
        # Flip sign only if scikit-learn ordered class 1 before class 0.
        if 1 in classes and classes.index(1) == 0 and len(classes) == 2 and coef.ndim == 1:
            weights = -weights
        return weights

    if hasattr(classifier, "feature_log_prob_"):
        log_probs = np.asarray(classifier.feature_log_prob_)
        classes = list(getattr(classifier, "classes_", [0, 1]))
        if log_probs.shape[0] == 2 and 0 in classes and 1 in classes:
            return log_probs[classes.index(1)] - log_probs[classes.index(0)]

    return None


def get_global_coefficients(pipeline: Pipeline, top_n: int = 15) -> dict[str, Any]:
    """Return top global biased and non-biased terms for a fitted pipeline."""
    tfidf = pipeline.named_steps.get("tfidf")
    weights = _get_linear_weights(pipeline)
    if tfidf is None or weights is None:
        return {
            "supported": False,
            "biased_terms": [],
            "non_biased_terms": [],
            "note": XAI_LIMITATION_NOTE,
        }

    feature_names = tfidf.get_feature_names_out()
    sorted_desc = np.argsort(weights)[::-1]
    sorted_asc = np.argsort(weights)

    biased_terms = [
        {"term": str(feature_names[idx]), "weight": round(float(weights[idx]), 4)}
        for idx in sorted_desc[:top_n]
        if weights[idx] > 0
    ]
    non_biased_terms = [
        {"term": str(feature_names[idx]), "weight": round(float(weights[idx]), 4)}
        for idx in sorted_asc[:top_n]
        if weights[idx] < 0
    ]

    return {
        "supported": True,
        "biased_terms": biased_terms,
        "non_biased_terms": non_biased_terms,
        "note": XAI_LIMITATION_NOTE,
    }


def explain_sentence(
    pipeline: Pipeline,
    processed_text: str,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Compute top contributing words/bigrams present in one normalized sentence."""
    tfidf = pipeline.named_steps.get("tfidf")
    weights = _get_linear_weights(pipeline)
    if tfidf is None or weights is None or not processed_text.strip():
        return []

    vector = tfidf.transform([processed_text])
    indices = vector.indices
    values = vector.data
    if len(indices) == 0:
        return []

    feature_names = tfidf.get_feature_names_out()
    contributions = values * weights[indices]
    order = np.argsort(np.abs(contributions))[::-1][:top_k]

    features: list[dict[str, Any]] = []
    for pos in order:
        feat_idx = indices[pos]
        contrib = float(contributions[pos])
        features.append({
            "term": str(feature_names[feat_idx]),
            "weight": round(contrib, 4),
            "direction": "biased" if contrib >= 0 else "non-biased",
        })
    return features


def highlight_sentence_html(sentence: str, features: list[dict[str, Any]]) -> str:
    """Return HTML with influential terms highlighted safely in a single pass."""
    term_map = {
        str(feat["term"]).lower(): feat.get("direction", "non-biased")
        for feat in features
        if feat.get("term")
    }
    if not term_map:
        return html.escape(sentence)

    # Match longer bigrams before single words to avoid partial highlights.
    ordered_terms = sorted(term_map, key=len, reverse=True)
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(term) for term in ordered_terms) + r")\b",
        re.IGNORECASE,
    )

    chunks: list[str] = []
    last_end = 0
    for match in pattern.finditer(sentence):
        chunks.append(html.escape(sentence[last_end : match.start()]))
        direction = term_map.get(match.group(0).lower(), "non-biased")
        bg = "#ffe3e3" if direction == "biased" else "#e7f5ff"
        fg = "#a51111" if direction == "biased" else "#0b4f8c"
        chunks.append(
            f'<mark style="background-color:{bg};color:{fg};'
            f'padding:0 3px;border-radius:3px;">{html.escape(match.group(0))}</mark>'
        )
        last_end = match.end()
    chunks.append(html.escape(sentence[last_end:]))
    return "".join(chunks)
