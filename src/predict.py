"""FrameLens prediction interface (real model inference + XAI integration).

All application calls go through ``predict_article(text)`` in this module so
training, preprocessing, explainability, and the Streamlit UI stay decoupled.

Model resolution order:
1. ``models/best_model.joblib`` (final selected pipeline)
2. ``models/baseline_logistic_regression.joblib`` (preliminary baseline)
3. Deterministic mock stub (only if no saved ``.joblib`` artifact exists)
"""
from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any
import warnings

import joblib
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.pipeline import Pipeline

from src.train import preprocess_text
from src.xai import XAI_LIMITATION_NOTE, explain_sentence, get_global_coefficients

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = ROOT / "models" / "best_model.joblib"
BASELINE_MODEL_PATH = ROOT / "models" / "baseline_logistic_regression.joblib"

_MODEL_CACHE: dict[str, tuple[float, Pipeline]] = {}

# Illustrative cue words used ONLY when no .joblib artifact is present.
_MOCK_BIASED_CUES = {
    "disgraceful": 0.62,
    "outrageous": 0.58,
    "reckless": 0.54,
    "radical": 0.49,
    "failed": 0.45,
    "so-called": 0.44,
    "slammed": 0.41,
    "blasted": 0.40,
    "disaster": 0.48,
    "corrupt": 0.56,
    "extreme": 0.43,
    "yet another": 0.38,
}

_MOCK_NEUTRAL_CUES = {
    "reported": -0.35,
    "announced": -0.32,
    "committee": -0.28,
    "tuesday": -0.25,
    "data": -0.30,
    "according": -0.33,
    "statement": -0.27,
    "proposal": -0.24,
}


def split_sentences(text: str) -> list[str]:
    """Split raw article text into clean, non-empty original sentences."""
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return [sentence.strip() for sentence in parts if sentence.strip()]


def _resolve_model() -> tuple[Pipeline | None, Path, str]:
    """Load the active Scikit-learn pipeline once and cache by file mtime."""
    candidates = [
        (DEFAULT_MODEL_PATH, "final_best_model"),
        (BASELINE_MODEL_PATH, "preliminary_baseline"),
    ]
    for path, status in candidates:
        if path.is_file():
            key = str(path)
            mtime = path.stat().st_mtime
            cached = _MODEL_CACHE.get(key)
            if cached is None or cached[0] != mtime:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", InconsistentVersionWarning)
                    pipeline = joblib.load(path)
                _MODEL_CACHE[key] = (mtime, pipeline)
            return _MODEL_CACHE[key][1], path, status
    return None, DEFAULT_MODEL_PATH, "mock"


def _prediction_confidence(pipeline: Pipeline, processed_text: str, predicted_label: int) -> float | None:
    """Return confidence score for the predicted class when supported."""
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba([processed_text])[0]
        classes = list(getattr(pipeline, "classes_", [0, 1]))
        if predicted_label in classes:
            return round(float(probs[classes.index(predicted_label)]), 4)
        return round(float(max(probs)), 4)

    if hasattr(pipeline, "decision_function"):
        margin = float(pipeline.decision_function([processed_text])[0])
        prob_biased = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, margin))))
        prob_pred = prob_biased if predicted_label == 1 else (1.0 - prob_biased)
        return round(prob_pred, 4)

    return None


def _mock_score_sentence(sentence: str) -> dict[str, Any]:
    """Deterministic fallback scoring when no .joblib model file exists."""
    lowered = sentence.lower()
    features: list[dict[str, Any]] = []
    score = -0.15

    for term, weight in _MOCK_BIASED_CUES.items():
        if re.search(rf"\b{re.escape(term)}\b", lowered):
            score += weight
            features.append({"term": term, "weight": weight, "direction": "biased"})

    for term, weight in _MOCK_NEUTRAL_CUES.items():
        if re.search(rf"\b{re.escape(term)}\b", lowered):
            score += weight
            features.append({"term": term, "weight": weight, "direction": "non-biased"})

    if not features:
        tokens = re.findall(r"\b[a-z]{4,}\b", lowered)
        if tokens:
            features.append({"term": tokens[0], "weight": -0.05, "direction": "non-biased"})

    is_biased = score > 0.0
    label = 1 if is_biased else 0
    confidence = round(min(0.95, 0.55 + min(abs(score), 1.0) * 0.40), 3)
    features.sort(key=lambda item: abs(item["weight"]), reverse=True)
    return {
        "label": label,
        "label_name": "Biased" if is_biased else "Non-biased",
        "confidence": confidence,
        "influential_features": features[:5],
    }


def get_global_top_terms(top_n: int = 15) -> dict[str, Any]:
    """Expose global model coefficients for the active pipeline."""
    pipeline, path, status = _resolve_model()
    if pipeline is None:
        return {
            "supported": False,
            "model_status": status,
            "model_path": str(path),
            "biased_terms": [],
            "non_biased_terms": [],
            "note": XAI_LIMITATION_NOTE,
        }
    info = get_global_coefficients(pipeline, top_n=top_n)
    info["model_status"] = status
    info["model_path"] = str(path)
    return info


def predict_article(text: str) -> dict[str, Any]:
    """Analyze raw news article text sentence by sentence."""
    pipeline, model_path, model_status = _resolve_model()
    is_mock = pipeline is None

    if not isinstance(text, str) or not text.strip():
        return {
            "is_mock": is_mock,
            "model_status": model_status,
            "model_path": str(model_path),
            "sentences": [],
            "summary": {
                "total_sentences": 0,
                "biased_count": 0,
                "non_biased_count": 0,
                "biased_share": 0.0,
            },
        }

    raw_sentences = split_sentences(text)
    sentence_results: list[dict[str, Any]] = []
    biased_count = 0

    for idx, sentence in enumerate(raw_sentences):
        if pipeline is None:
            pred = _mock_score_sentence(sentence)
        else:
            normalized = preprocess_text(sentence)
            if not normalized:
                pred = {
                    "label": 0,
                    "label_name": "Non-biased",
                    "confidence": None,
                    "influential_features": [],
                }
            else:
                label = int(pipeline.predict([normalized])[0])
                pred = {
                    "label": label,
                    "label_name": "Biased" if label == 1 else "Non-biased",
                    "confidence": _prediction_confidence(pipeline, normalized, label),
                    "influential_features": explain_sentence(pipeline, normalized, top_k=5),
                }

        if pred["label"] == 1:
            biased_count += 1
        sentence_results.append({
            "index": idx,
            "text": sentence,
            **pred,
        })

    total = len(sentence_results)
    non_biased_count = total - biased_count
    biased_share = round(biased_count / total, 4) if total else 0.0

    return {
        "is_mock": is_mock,
        "model_status": model_status,
        "model_path": str(model_path),
        "sentences": sentence_results,
        "summary": {
            "total_sentences": total,
            "biased_count": biased_count,
            "non_biased_count": non_biased_count,
            "biased_share": biased_share,
        },
    }
