"""FrameLens — Editorial News Language Bias Workbench (Streamlit UI).

Displays sentence-level bias predictions, confidence scores, an interactive
sentence bias profile, global XAI weights, and saved CV benchmarks using
``src/predict.py`` and ``src/xai.py``.

Run from the repository root:
    .venv/bin/streamlit run app/app.py
"""
from __future__ import annotations

import html
import json
from pathlib import Path
import re
import sys
from typing import Any

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import get_global_top_terms, predict_article  # noqa: E402
from src.xai import XAI_LIMITATION_NOTE, highlight_sentence_html  # noqa: E402

SAMPLE_ARTICLE = (
    "The committee met on Tuesday to discuss the new budget proposal. "
    "Opponents slammed the plan as yet another reckless and disgraceful decision. "
    "According to the official statement, revised figures will be published next week. "
    "Critics warned that the outrageous policy could become a costly disaster."
)

DEMO_TEXTS_CSV = ROOT / "reports" / "data_nlp" / "demo_test_texts.csv"
TUNED_COMPARISON_CSV = ROOT / "reports" / "tuned_comparison.csv"
PRELIMINARY_COMPARISON_CSV = ROOT / "reports" / "preliminary_comparison.csv"

_HIGHLIGHT_TAG_RE = re.compile(
    r"<(?P<tag>mark|span)\b(?P<attrs>[^>]*)>(?P<inner>[^<]*)</(?P=tag)>",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Security & Formatting Helpers
# ---------------------------------------------------------------------------
def _esc(value: Any) -> str:
    """HTML-escape any value safely for injection into HTML markup."""
    return html.escape(str(value), quote=True)


def _safe_json_for_script(payload: Any) -> str:
    """Serialize data for safe embedding inside an inline <script> block."""
    raw = json.dumps(payload, ensure_ascii=True)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("/", "\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _adapt_highlight_html(
    sentence_text: str, features: list[dict[str, Any]]
) -> str:
    """Normalize ``highlight_sentence_html`` output to theme tokens."""
    raw_html = highlight_sentence_html(sentence_text, features)
    if not raw_html:
        return _esc(sentence_text)

    term_directions: dict[str, str] = {}
    token_directions: dict[str, str] = {}
    for feat in features:
        term = str(feat.get("term", "")).strip().lower()
        direction = str(feat.get("direction", "biased")).strip().lower()
        norm_dir = "non-biased" if "non" in direction else "biased"
        if term:
            term_directions[term] = norm_dir
            for tok in re.findall(r"[a-z0-9']+", term):
                token_directions.setdefault(tok, norm_dir)

    def _replace_tag(match: re.Match[str]) -> str:
        attrs = match.group("attrs").lower()
        inner = match.group("inner")
        plain = html.unescape(inner).strip().lower()

        kind = term_directions.get(plain) or token_directions.get(plain)
        if kind is None:
            if any(hint in attrs for hint in ("non-biased", "non_biased", "e7f5ff", "0b4f8c")):
                kind = "non-biased"
            else:
                kind = "biased"

        css_class = "fl-hl-nonbiased" if kind == "non-biased" else "fl-hl-biased"
        return f'<mark class="fl-hl {css_class}">{inner}</mark>'

    if _HIGHLIGHT_TAG_RE.search(raw_html):
        return _HIGHLIGHT_TAG_RE.sub(_replace_tag, raw_html)
    return raw_html


@st.cache_data(ttl=60, show_spinner=False)
def _load_demo_cases() -> list[dict[str, str]]:
    """Load synthetic preset demo cases from disk if available."""
    if not DEMO_TEXTS_CSV.exists():
        return []
    try:
        df = pd.read_csv(DEMO_TEXTS_CSV)
    except Exception:
        return []

    text_col = (
        "raw_text"
        if "raw_text" in df.columns
        else ("model_text" if "model_text" in df.columns else None)
    )
    if text_col is None:
        return []

    cases: list[dict[str, str]] = []
    for idx, row in df.iterrows():
        raw_val = row.get(text_col)
        if pd.isna(raw_val) or not str(raw_val).strip():
            continue
        case_name = (
            str(row.get("case", f"Demo {idx + 1}")).strip()
            if "case" in df.columns and not pd.isna(row.get("case"))
            else f"Demo {idx + 1}"
        )
        cases.append({"case": case_name, "raw_text": str(raw_val).strip()})
    return cases


@st.cache_data(ttl=60, show_spinner=False)
def _load_csv_safe(path_str: str) -> pd.DataFrame | None:
    """Safely load a saved benchmark CSV without fabricating data."""
    path = Path(path_str)
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
        return df if not df.empty else None
    except Exception:
        return None


@st.cache_data(ttl=60, show_spinner=False)
def _cached_global_terms(top_n: int = 15) -> dict[str, Any]:
    """Cache global model feature weights across UI reruns."""
    return get_global_top_terms(top_n=top_n)


def _status_meta(model_status: str) -> dict[str, str] | None:
    """Return factual label, tone class, and explanation for the final model."""
    if model_status == "final_best_model":
        return {
            "label": "Final Model: best_model.joblib",
            "tone": "final",
            "detail": (
                "Predictions are generated by models/best_model.joblib "
                "(final selected cross-validated pipeline)."
            ),
        }
    return None


def _set_article_input(text: str) -> None:
    st.session_state["article_input"] = text
    st.session_state.pop("last_result", None)


def _clear_article_input() -> None:
    st.session_state["article_input"] = ""
    st.session_state.pop("last_result", None)


# ---------------------------------------------------------------------------
# Neobrutalist CSS — Raw, Stark, Functional — NOW WITH MORE COLOR
# High contrast, visible borders, monospace, zero polish
# ---------------------------------------------------------------------------
_APP_CSS = """
<style>
:root {
  --fl-bg: #fafafa;
  --fl-surface: #ffffff;
  --fl-border: #000000;
  --fl-muted: #6b6b6b;
  --fl-ink: #000000;
  /* Biased = Hot Pink/Red, Non-biased = Electric Blue/Cyan — vibrant but brutal */
  --fl-biased: #e6004c;
  --fl-biased-bg: #fff0f5;
  --fl-biased-border: #e6004c;
  --fl-biased-fill: #e6004c;
  --fl-nonbiased: #00aaff;
  --fl-nonbiased-bg: #eef9ff;
  --fl-nonbiased-border: #00aaff;
  --fl-nonbiased-fill: #00aaff;
  /* Extended vibrant palette for accents */
  --fl-accent-0: #e6004c;   /* Hot pink-red */
  --fl-accent-1: #00aaff;   /* Electric cyan */
  --fl-accent-2: #00e676;   /* Neon green */
  --fl-accent-3: #ffaa00;   /* Bright amber */
  --fl-accent-4: #b34cff;   /* Electric purple */
  --fl-accent-5: #ff3366;   /* Magenta pink */
  --fl-accent-6: #00ffcc;   /* Aqua mint */
  --fl-accent-7: #ff6600;   /* Traffic orange */
  --fl-accent-8: #66e0ff;   /* Sky blue */
  --fl-accent-9: #ccff00;   /* Chartreuse */
  /* Pipeline colors for benchmarks — distinct, vibrant, high contrast */
  --fl-pipe-0: #e6004c;   /* Hot pink-red */
  --fl-pipe-1: #00aaff;   /* Electric cyan */
  --fl-pipe-2: #00e676;   /* Neon green */
  --fl-pipe-3: #ffaa00;   /* Bright amber */
  --fl-pipe-4: #b34cff;   /* Electric purple */
  --fl-pipe-5: #ff3366;   /* Magenta pink */
  --fl-pipe-6: #00ffcc;   /* Aqua mint */
  --fl-pipe-7: #ff6600;   /* Traffic orange */
  --fl-pipe-8: #66e0ff;   /* Sky blue */
  --fl-pipe-9: #ccff00;   /* Chartreuse */
  --fl-pipe-10: #ff00cc;  /* Hot magenta */
  --fl-pipe-11: #00cc88;  /* Teal */
  --fl-pipe-12: #ffcc00;  /* Gold */
  --fl-pipe-13: #aa44ff;  /* Deep violet */
  --fl-pipe-14: #00ff88;  /* Spring green */
  --fl-pipe-15: #ff4444;  /* Coral */
  --fl-warn-bg: #fff8e7;
  --fl-warn-border: #000000;
  --fl-warn-ink: #000000;
  --fl-ok-bg: #e7fff4;
  --fl-ok-border: #000000;
  --fl-ok-ink: #000000;
  --fl-font-sans: "Space Mono", "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  --fl-font-mono: "Space Mono", "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  --fl-shadow: 4px 4px 0 0 #000000;
  --fl-shadow-sm: 2px 2px 0 0 #000000;
  --fl-shadow-lg: 6px 6px 0 0 #000000;
  --fl-radius: 0;
}

::selection {
  background: #000000;
  color: #ffffff;
}

::-webkit-scrollbar {
  width: 12px;
  height: 12px;
}
::-webkit-scrollbar-track {
  background: #ffffff;
  border-left: 2px solid #000000;
}
::-webkit-scrollbar-thumb {
  background: #000000;
  border: 2px solid #ffffff;
}
::-webkit-scrollbar-thumb:hover {
  background: #333333;
}

.stApp {
  background-color: var(--fl-bg);
  font-family: var(--fl-font-sans);
  color: var(--fl-ink);
}

.stApp :focus-visible {
  outline: 3px solid #000000 !important;
  outline-offset: 2px !important;
}

section[data-testid="stSidebar"] {
  background-color: #fafafa;
  border-right: 3px solid #000000;
  font-family: var(--fl-font-sans);
}
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
  color: #000000;
}

.block-container {
  padding-top: 32px;
  padding-bottom: 64px;
  max-width: 1200px;
}

/* Header */
.fl-header {
  width: 100%;
  padding-bottom: 24px;
  margin-bottom: 24px;
  border-bottom: 3px solid #000000;
}
.fl-header-top {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 20px 36px;
}
.fl-header-brand {
  flex: 1 1 360px;
  min-width: 0;
}
.fl-header-brand .fl-scope-note {
  margin-top: 18px;
  max-width: none;
  width: 100%;
  box-sizing: border-box;
}
.fl-header-status {
  margin-top: 12px;
}
.fl-title {
  margin: 0;
  font-size: 2.5rem;
  font-weight: 700;
  letter-spacing: -0.03em;
  line-height: 1.1;
  color: #000000;
  text-transform: uppercase;
}
.fl-subtitle {
  margin: 8px 0 0 0;
  font-size: 1rem;
  color: #6b6b6b;
  max-width: 70ch;
  line-height: 1.5;
  font-weight: 400;
}
.fl-scope-note {
  margin-top: 24px;
  padding: 16px;
  border: 2px solid #000000;
  background: #ffffff;
  font-size: 0.875rem;
  color: #000000;
  line-height: 1.6;
  max-width: 80ch;
  box-shadow: var(--fl-shadow);
}
.fl-scope-note strong {
  color: #000000;
  font-weight: 700;
}

/* Status Tag & Alert Banner */
.fl-tag {
  display: inline-block;
  max-width: 100%;
  padding: 6px 12px;
  border: 2px solid #000000;
  font-family: var(--fl-font-mono);
  font-size: 0.75rem;
  font-weight: 700;
  background: #ffffff;
  color: #000000;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  box-shadow: var(--fl-shadow-sm);
  overflow-wrap: anywhere;
}
.fl-tone-final {
  background: var(--fl-ok-bg);
  border-color: var(--fl-accent-2);
  color: #000000;
}
.fl-tone-baseline {
  background: var(--fl-biased-bg);
  border-color: var(--fl-biased);
  color: #000000;
}
.fl-tone-mock {
  background: var(--fl-warn-bg);
  border-color: var(--fl-accent-3);
  color: #000000;
}

.fl-status-banner {
  padding: 16px;
  border: 3px solid #000000;
  margin: 24px 0;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  background: #ffffff;
  box-shadow: var(--fl-shadow);
}
.fl-status-title {
  font-size: 0.875rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
}
.fl-status-detail {
  font-size: 0.84rem;
  margin-top: 4px;
  color: #000000;
  line-height: 1.5;
}

/* Section Headers */
.fl-section-head {
  margin: 32px 0 16px 0;
  padding-bottom: 12px;
  border-bottom: 2px solid #000000;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: baseline;
  gap: 8px;
}
.fl-section-title {
  font-size: 1.25rem;
  font-weight: 700;
  color: #000000;
  margin: 0;
  text-transform: uppercase;
  letter-spacing: -0.02em;
}
.fl-section-sub {
  font-size: 0.875rem;
  color: #6b6b6b;
  font-weight: 400;
}

/* KPI Strip — Brutal Cards */
.fl-kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 16px;
  margin-bottom: 24px;
}
@media (max-width: 900px) {
  .fl-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 520px) {
  .fl-kpi-grid { grid-template-columns: 1fr; }
}
.fl-kpi-box {
  background: #ffffff;
  border: 3px solid #000000;
  padding: 20px;
  box-shadow: var(--fl-shadow);
  transition: transform 100ms ease, box-shadow 100ms ease;
}
.fl-kpi-box:hover {
  transform: translate(-2px, -2px);
  box-shadow: var(--fl-shadow-lg);
}
.fl-kpi-label {
  font-size: 0.75rem;
  font-weight: 700;
  color: #6b6b6b;
  text-transform: uppercase;
  letter-spacing: 0.1em;
}
.fl-kpi-value {
  margin-top: 8px;
  font-size: 2.5rem;
  font-weight: 700;
  line-height: 1.1;
  font-variant-numeric: tabular-nums;
  color: #000000;
}
.fl-kpi-value.biased { color: var(--fl-biased); }
.fl-kpi-value.nonbiased { color: var(--fl-nonbiased); }
.fl-kpi-foot {
  margin-top: 8px;
  font-size: 0.75rem;
  color: #6b6b6b;
  font-weight: 400;
  text-transform: uppercase;
  letter-spacing: 0.05em;
}

/* Panel — Brutal Container */
.fl-panel {
  background: #ffffff;
  border: 3px solid #000000;
  padding: 20px;
  margin-bottom: 24px;
  box-shadow: var(--fl-shadow);
}

/* Ratio Distribution Bar — Raw */
.fl-split-track {
  height: 16px;
  border: 2px solid #000000;
  overflow: hidden;
  display: flex;
  background: #f5f5f5;
  margin: 16px 0;
  box-shadow: inset 2px 2px 0 0 #000000;
}
.fl-split-biased { background: var(--fl-biased); }
.fl-split-nonbiased { background: var(--fl-nonbiased); border-left: 2px solid #000000; }

/* Sentence List Items — Raw Lines */
.fl-sent-row {
  padding: 20px 0;
  border-bottom: 2px solid #000000;
}
.fl-sent-row:last-child {
  border-bottom: none;
}
.fl-sent-top {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  margin-bottom: 12px;
}
.fl-sent-meta {
  display: flex;
  align-items: center;
  gap: 12px;
}
.fl-sent-idx {
  font-family: var(--fl-font-mono);
  font-size: 0.875rem;
  font-weight: 700;
  color: #6b6b6b;
}
.fl-badge-biased,
.fl-badge-nonbiased {
  display: inline-block;
  padding: 6px 12px;
  border: 2px solid #000000;
  font-size: 0.75rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  box-shadow: var(--fl-shadow-sm);
}
.fl-badge-biased {
  background: var(--fl-biased-bg);
  border-color: var(--fl-biased);
  color: var(--fl-biased);
}
.fl-badge-nonbiased {
  background: var(--fl-nonbiased-bg);
  border-color: var(--fl-nonbiased);
  color: var(--fl-nonbiased);
}
.fl-conf-wrap {
  display: flex;
  align-items: center;
  gap: 12px;
  min-width: 200px;
}
.fl-conf-track {
  flex: 1;
  height: 10px;
  border: 2px solid #000000;
  background: #f5f5f5;
  overflow: hidden;
  box-shadow: inset 2px 2px 0 0 #000000;
}
.fl-conf-fill-b { height: 100%; background: var(--fl-biased-fill); }
.fl-conf-fill-n { height: 100%; background: var(--fl-nonbiased-fill); }
.fl-conf-num {
  font-family: var(--fl-font-mono);
  font-size: 0.875rem;
  font-weight: 700;
  color: #000000;
  font-variant-numeric: tabular-nums;
  min-width: 60px;
  text-align: right;
}

/* Highlighted Sentence Text — Raw */
.fl-sentence-text {
  font-size: 1.0625rem;
  line-height: 1.7;
  color: #000000;
  max-width: 85ch;
  margin-bottom: 12px;
  font-weight: 400;
}
.fl-sentence-text mark {
  border: 2px solid #000000;
  padding: 2px 6px;
  font-weight: 700;
  font-family: var(--fl-font-mono);
  font-size: 0.9em;
}
.fl-sentence-text mark.fl-hl-biased {
  background: var(--fl-biased-bg) !important;
  color: var(--fl-biased) !important;
  border-color: var(--fl-biased) !important;
}
.fl-sentence-text mark.fl-hl-nonbiased {
  background: var(--fl-nonbiased-bg) !important;
  color: var(--fl-nonbiased) !important;
  border-color: var(--fl-nonbiased) !important;
}

/* Feature Tokens — Raw Pills */
.fl-tokens-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-top: 8px;
}
.fl-tokens-label {
  font-size: 0.75rem;
  font-weight: 700;
  color: #6b6b6b;
  text-transform: uppercase;
  letter-spacing: 0.05em;
}
.fl-token {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 6px 12px;
  border: 2px solid #000000;
  font-size: 0.8125rem;
  font-family: var(--fl-font-mono);
  font-weight: 600;
  background: #ffffff;
  color: #000000;
  box-shadow: var(--fl-shadow-sm);
}
.fl-token-b {
  background: var(--fl-biased-bg);
  border-color: var(--fl-biased);
  color: var(--fl-biased);
}
.fl-token-n {
  background: var(--fl-nonbiased-bg);
  border-color: var(--fl-nonbiased);
  color: var(--fl-nonbiased);
}

/* Horizontal Metric / XAI Bars */
.fl-bar-row {
  display: grid;
  grid-template-columns: 180px 1fr 80px;
  align-items: center;
  gap: 16px;
  margin-bottom: 12px;
}
.fl-bar-term {
  font-family: var(--fl-font-mono);
  font-size: 0.875rem;
  color: #000000;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  font-weight: 600;
}
.fl-bar-track {
  height: 14px;
  border: 2px solid #000000;
  background: #f5f5f5;
  overflow: hidden;
  box-shadow: inset 2px 2px 0 0 #000000;
}
.fl-bar-fill-b { height: 100%; background: var(--fl-biased-fill); }
.fl-bar-fill-n { height: 100%; background: var(--fl-nonbiased-fill); }
.fl-bar-val {
  font-family: var(--fl-font-mono);
  font-size: 0.8125rem;
  font-variant-numeric: tabular-nums;
  text-align: right;
  color: #000000;
  font-weight: 600;
}

/* Native Streamlit Controls — Brutal Override */
.stTextArea textarea {
  background: #ffffff !important;
  color: #000000 !important;
  border: 3px solid #000000 !important;
  border-radius: 0 !important;
  font-size: 1rem !important;
  line-height: 1.6 !important;
  font-family: var(--fl-font-mono) !important;
  box-shadow: var(--fl-shadow) !important;
}
.stTextArea textarea:focus {
  border-color: #000000 !important;
  box-shadow: 6px 6px 0 0 #000000 !important;
  outline: none !important;
}

.stButton > button {
  border-radius: 0 !important;
  border: 3px solid #000000 !important;
  background: #ffffff !important;
  color: #000000 !important;
  font-weight: 700 !important;
  font-family: var(--fl-font-mono) !important;
  font-size: 0.875rem !important;
  text-transform: uppercase !important;
  letter-spacing: 0.05em !important;
  box-shadow: var(--fl-shadow) !important;
  padding: 12px 24px !important;
  transition: transform 100ms ease, box-shadow 100ms ease !important;
}
.stButton > button:hover {
  transform: translate(-2px, -2px) !important;
  box-shadow: var(--fl-shadow-lg) !important;
  background: #f5f5f5 !important;
}
.stButton > button:active {
  transform: translate(1px, 1px) !important;
  box-shadow: 1px 1px 0 0 #000000 !important;
}
.stButton > button[kind="primary"] {
  background: #000000 !important;
  border: 3px solid #000000 !important;
  color: #ffffff !important;
}
.stButton > button[kind="primary"]:hover {
  background: #1a1a1a !important;
  color: #ffffff !important;
}

.stTabs [data-baseweb="tab-list"] {
  gap: 8px;
  border-bottom: 3px solid #000000;
  background: transparent;
  padding-bottom: 4px;
}
.stTabs [data-baseweb="tab"] {
  border-radius: 0 !important;
  color: #6b6b6b !important;
  font-weight: 700 !important;
  font-family: var(--fl-font-mono) !important;
  font-size: 0.875rem !important;
  text-transform: uppercase !important;
  letter-spacing: 0.05em !important;
  padding: 12px 20px !important;
  border: 3px solid transparent !important;
  background: #ffffff !important;
  margin-bottom: -3px !important;
  box-shadow: var(--fl-shadow-sm) !important;
}
.stTabs [aria-selected="true"] {
  background: #000000 !important;
  color: #ffffff !important;
  border: 3px solid #000000 !important;
  border-bottom-color: #ffffff !important;
  box-shadow: var(--fl-shadow) !important;
  z-index: 1;
}

.stDataFrame {
  border: 3px solid #000000 !important;
  box-shadow: var(--fl-shadow) !important;
}
.stDataFrame [data-testid="stTable"] {
  border: none !important;
}
.stDataFrame th {
  background: #000000 !important;
  color: #ffffff !important;
  font-family: var(--fl-font-mono) !important;
  font-size: 0.75rem !important;
  font-weight: 700 !important;
  text-transform: uppercase !important;
  letter-spacing: 0.05em !important;
  border: 2px solid #000000 !important;
}
.stDataFrame td {
  font-family: var(--fl-font-mono) !important;
  font-size: 0.8125rem !important;
  border: 1px solid #e0e0e0 !important;
}

.stSelectbox > div > div,
.stRadio > div {
  border: 3px solid #000000 !important;
  background: #ffffff !important;
  box-shadow: var(--fl-shadow) !important;
}
.stSelectbox label,
.stRadio label {
  font-family: var(--fl-font-mono) !important;
  font-size: 0.8125rem !important;
  font-weight: 700 !important;
  text-transform: uppercase !important;
  letter-spacing: 0.05em !important;
  color: #000000 !important;
}

.stSlider > div > div > div {
  background: #000000 !important;
}
.stSlider [role="slider"] {
  background: #000000 !important;
  border: 3px solid #000000 !important;
  box-shadow: var(--fl-shadow-sm) !important;
}

.stExpander {
  border: 3px solid #000000 !important;
  box-shadow: var(--fl-shadow) !important;
  background: #ffffff !important;
}
.stExpander summary {
  font-family: var(--fl-font-mono) !important;
  font-size: 0.875rem !important;
  font-weight: 700 !important;
  text-transform: uppercase !important;
  letter-spacing: 0.05em !important;
  padding: 12px 16px !important;
}
.stExpander summary:hover {
  background: #f5f5f5 !important;
}

@media (max-width: 640px) {
  .fl-bar-row { grid-template-columns: 130px 1fr 60px !important; gap: 8px; }
  .fl-conf-wrap { min-width: 150px; }
  .fl-title { font-size: 1.75rem; }
  .fl-kpi-value { font-size: 1.75rem; }
}

@media (prefers-reduced-motion: reduce) {
  * {
    transition: none !important;
    animation: none !important;
  }
}

/* Force monospace in specific places */
.fl-sentence-text { font-family: var(--fl-font-sans); }
.fl-subtitle { font-family: var(--fl-font-sans); }
.fl-status-detail { font-family: var(--fl-font-sans); }
.fl-section-sub { font-family: var(--fl-font-sans); }
.fl-kpi-foot { font-family: var(--fl-font-mono); }
.fl-scope-note { font-family: var(--fl-font-sans); }

/* 3D Neobrutalist Newspaper — Header Model */
.fl-news3d-wrap {
  position: relative;
  width: 170px;
  height: 228px;
  margin: 0 12px 0 0;
  perspective: 880px;
  perspective-origin: 48% 45%;
  flex-shrink: 0;
}
@media (max-width: 720px) {
  .fl-news3d-wrap {
    margin: 4px auto 0 auto;
  }
}
.fl-news3d {
  position: relative;
  width: 100%;
  height: 100%;
  transform-style: preserve-3d;
  transform: rotateX(10deg) rotateY(-22deg) rotateZ(-3deg);
  animation: np-float 6s ease-in-out infinite;
  will-change: transform;
}
@keyframes np-float {
  0%, 100% { transform: rotateX(10deg) rotateY(-22deg) rotateZ(-3deg) translateY(0px); }
  50% { transform: rotateX(13deg) rotateY(-18deg) rotateZ(-2deg) translateY(-7px); }
}
@keyframes np-shadow-pulse {
  0%, 100% { transform: translateX(-50%) scaleX(1) scaleY(1); opacity: 0.34; }
  50% { transform: translateX(-50%) scaleX(0.88) scaleY(0.86); opacity: 0.2; }
}
@media (prefers-reduced-motion: reduce) {
  .fl-news3d { animation: none; transform: rotateX(10deg) rotateY(-22deg) rotateZ(-3deg); }
  .np-shadow { animation: none !important; }
}
.np-page {
  position: absolute;
  left: 14px;
  top: 6px;
  width: 138px;
  height: 196px;
  background: #ffffff;
  border: 2px solid #000000;
  border-radius: 0;
  box-sizing: border-box;
  transform-style: preserve-3d;
}
.np-page-0 {
  transform: translateZ(0px);
  z-index: 4;
  padding: 6px 7px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  background: linear-gradient(135deg, #ffffff 0%, #fcfcfc 55%, #f3f3f3 100%);
  box-shadow:
    inset 1px 1px 0 #ffffff,
    inset -2px -2px 0 rgba(0, 0, 0, 0.06);
  overflow: hidden;
}
.np-page-1 {
  transform: translate3d(3px, 4px, -6px) rotateZ(0.7deg);
  z-index: 3;
  background: #f4f4f4;
}
.np-page-2 {
  transform: translate3d(6px, 8px, -12px) rotateZ(1.4deg);
  z-index: 2;
  background: #e8e8e8;
}
.np-page-3 {
  transform: translate3d(9px, 12px, -18px) rotateZ(2deg);
  z-index: 1;
  background: #dcdcdc;
  box-shadow: 4px 4px 0 0 #000000;
}
.np-spine {
  position: absolute;
  left: 14px;
  top: 6px;
  width: 18px;
  height: 196px;
  box-sizing: border-box;
  border: 2px solid #000000;
  background: repeating-linear-gradient(
    to right,
    #ffffff 0px,
    #ffffff 4px,
    #000000 4px,
    #000000 6px,
    #e6e6e6 6px,
    #e6e6e6 10px
  );
  transform-origin: left center;
  transform: rotateY(-90deg);
}
.np-shadow {
  position: absolute;
  left: 52%;
  bottom: 2px;
  width: 126px;
  height: 14px;
  border-radius: 50%;
  background: radial-gradient(ellipse at center, rgba(0, 0, 0, 0.55) 0%, rgba(0, 0, 0, 0) 72%);
  filter: blur(3px);
  transform: translateX(-50%);
  animation: np-shadow-pulse 6s ease-in-out infinite;
  pointer-events: none;
}

/* Front Page Typography & Layout */
.np-masthead {
  border-top: 2px solid #000000;
  border-bottom: 2px solid #000000;
  padding: 2px 0;
  text-align: center;
  font-family: var(--fl-font-mono);
  font-size: 6.5px;
  font-weight: 700;
  letter-spacing: 0.12em;
  line-height: 1.15;
  color: #000000;
  text-transform: uppercase;
  background: #ffffff;
}
.np-dateline {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-family: var(--fl-font-mono);
  font-size: 4.5px;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: #000000;
  padding: 2px 0;
  border-bottom: 1px solid #000000;
}
.np-dateline-dot {
  display: inline-block;
  width: 5px;
  height: 5px;
  background: var(--fl-biased);
  border: 1px solid #000000;
}
.np-hero-row {
  display: grid;
  grid-template-columns: 1fr 48px;
  gap: 5px;
  margin-top: 4px;
  align-items: start;
}
.np-lead-col {
  display: flex;
  flex-direction: column;
  gap: 3px;
}
.np-headline-bar {
  height: 7px;
  background: #000000;
  width: 100%;
}
.np-headline-bar.short {
  width: 78%;
  height: 6px;
}
.np-kicker {
  display: inline-block;
  align-self: flex-start;
  background: var(--fl-biased);
  color: #ffffff;
  font-family: var(--fl-font-mono);
  font-size: 4.5px;
  font-weight: 700;
  letter-spacing: 0.08em;
  padding: 1px 3px;
  border: 1px solid #000000;
  line-height: 1;
}
.np-line {
  height: 2.5px;
  background: rgba(0, 0, 0, 0.62);
  width: 100%;
}
.np-line.w85 { width: 85%; }
.np-line.w70 { width: 70%; }
.np-line.w90 { width: 90%; }

/* Top-Right Smiling Politician Silhouette Box */
.np-pol-box {
  position: relative;
  width: 48px;
  height: 56px;
  border: 1.5px solid #000000;
  background: linear-gradient(180deg, #eef9ff 0%, #d8f2ff 100%);
  box-shadow: 2px 2px 0 0 #000000;
  overflow: hidden;
  display: flex;
  align-items: flex-end;
  justify-content: center;
}
.np-pol-box::before {
  content: "";
  position: absolute;
  inset: 0;
  background: repeating-linear-gradient(
    0deg,
    transparent,
    transparent 3px,
    rgba(0, 170, 255, 0.14) 3px,
    rgba(0, 170, 255, 0.14) 4px
  );
  pointer-events: none;
}
.np-pol-svg {
  position: relative;
  width: 44px;
  height: 52px;
  display: block;
  z-index: 1;
}

/* Horizontal Center Fold */
.np-fold-h {
  width: 100%;
  height: 0;
  border-top: 1px dashed rgba(0, 0, 0, 0.35);
  box-shadow: 0 1px 0 rgba(255, 255, 255, 0.9);
  margin: 4px 0;
}

/* Lower Broadsheet Columns */
.np-lower-cols {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 6px;
  flex: 1;
}
.np-col {
  display: flex;
  flex-direction: column;
  gap: 3px;
}
.np-col + .np-col {
  border-left: 1px solid rgba(0, 0, 0, 0.25);
  padding-left: 5px;
}
.np-quote {
  border-left: 2.5px solid var(--fl-nonbiased);
  background: var(--fl-nonbiased-bg);
  padding: 3px;
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.np-chart-box {
  border: 1px solid #000000;
  background: #fafafa;
  padding: 3px;
  display: flex;
  align-items: flex-end;
  gap: 2px;
  height: 22px;
}
.np-cbar {
  flex: 1;
  background: #000000;
}
.np-cbar.b { background: var(--fl-biased); }
.np-cbar.n { background: var(--fl-nonbiased); }
.np-subhead {
  height: 4px;
  background: #000000;
  width: 92%;
}
.np-footer-rule {
  border-top: 1.5px solid #000000;
  padding-top: 2px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-family: var(--fl-font-mono);
  font-size: 4.5px;
  font-weight: 700;
  color: #000000;
}
.np-barcode {
  width: 18px;
  height: 4px;
  background: repeating-linear-gradient(
    to right,
    #000000 0,
    #000000 1.5px,
    transparent 1.5px,
    transparent 3px
  );
}
</style>
"""


# ---------------------------------------------------------------------------
# Interactive 3D-Projected Sentence Bias Profile — Neobrutalist Edition
# Raw, stark, functional — visible grid, hard shadows, monospace
# ---------------------------------------------------------------------------
_SCENE_3D_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: #ffffff;
    font-family: "Space Mono", "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    color: #000000;
    user-select: none;
  }
  .stage {
    position: relative;
    width: 100%;
    height: 100%;
    border: 3px solid #000000;
    background: #ffffff;
    overflow: hidden;
    box-shadow: 4px 4px 0 0 #000000;
  }
  canvas {
    display: block;
    width: 100%;
    height: 100%;
    cursor: grab;
    touch-action: none;
  }
  canvas:active { cursor: grabbing; }

  .hud-top {
    position: absolute;
    top: 12px;
    left: 12px;
    right: 12px;
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 12px;
    pointer-events: none;
  }
  .hud-title-box {
    pointer-events: auto;
    padding: 10px 14px;
    border: 2px solid #000000;
    background: #ffffff;
    box-shadow: 2px 2px 0 0 #000000;
  }
  .hud-title {
    font-size: 13px;
    font-weight: 700;
    color: #000000;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }
  .hud-hint {
    font-size: 11px;
    color: #6b6b6b;
    margin-top: 4px;
    font-weight: 400;
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }
  .hud-controls {
    pointer-events: auto;
    display: flex;
    flex-wrap: wrap;
    justify-content: flex-end;
    gap: 6px;
  }
  .hud-btn {
    border: 2px solid #000000;
    background: #ffffff;
    color: #000000;
    font-size: 10.5px;
    font-weight: 700;
    font-family: inherit;
    padding: 5px 10px;
    cursor: pointer;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    box-shadow: 2px 2px 0 0 #000000;
    transition: transform 100ms ease, box-shadow 100ms ease;
    white-space: nowrap;
  }
  .hud-btn:hover {
    transform: translate(-1px, -1px);
    box-shadow: 3px 3px 0 0 #000000;
    background: #f5f5f5;
  }
  .hud-btn:active {
    transform: translate(1px, 1px);
    box-shadow: 1px 1px 0 0 #000000;
  }
  .hud-btn:focus-visible {
    outline: 3px solid #000000;
    outline-offset: 2px;
  }
  .hud-btn.active {
    background: #000000;
    border-color: #000000;
    color: #ffffff;
  }

  .hud-legend {
    position: absolute;
    bottom: 12px;
    right: 12px;
    display: flex;
    align-items: center;
    gap: 16px;
    padding: 10px 14px;
    border: 2px solid #000000;
    background: #ffffff;
    font-size: 11px;
    color: #000000;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    pointer-events: none;
    box-shadow: 2px 2px 0 0 #000000;
  }
  .leg-dot {
    display: inline-block;
    width: 10px;
    height: 10px;
    border: 2px solid #000000;
    margin-right: 6px;
    vertical-align: middle;
  }
  .dot-b { background: #e6004c; }
  .dot-n { background: #00aaff; }

  .hud-inspector {
    position: absolute;
    left: 12px;
    bottom: 12px;
    max-width: min(520px, calc(100% - 280px));
    min-width: 260px;
    padding: 14px;
    border: 2px solid #000000;
    background: #ffffff;
    pointer-events: none;
    box-shadow: 3px 3px 0 0 #000000;
  }
  .insp-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 8px;
    padding-bottom: 8px;
    border-bottom: 2px solid #000000;
  }
  .insp-id {
    font-family: inherit;
    font-size: 12px;
    font-weight: 700;
    color: #6b6b6b;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }
  .insp-pill {
    font-size: 11px;
    font-weight: 700;
    padding: 4px 10px;
    border: 2px solid #000000;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    box-shadow: 1px 1px 0 0 #000000;
  }
  .insp-pill-b { background: #fff0f0; color: #000000; }
  .insp-pill-n { background: #f0fff0; color: #000000; }
  .insp-text {
    font-size: 13px;
    line-height: 1.5;
    color: #000000;
    margin-bottom: 10px;
    font-family: "Space Mono", "IBM Plex Mono", ui-monospace, monospace;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .insp-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .insp-chip {
    font-family: inherit;
    font-size: 10px;
    font-weight: 600;
    padding: 4px 8px;
    border: 2px solid #000000;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    box-shadow: 1px 1px 0 0 #000000;
  }
  .insp-chip-b { background: #fff0f0; color: #000000; }
  .insp-chip-n { background: #f0fff0; color: #000000; }

  .fallback-box {
    display: none;
    padding: 16px;
    height: 100%;
    overflow-y: auto;
    font-family: inherit;
  }
</style>
</head>
<body>
<div class="stage" id="stage">
  <canvas id="scene3d"></canvas>

  <div class="hud-top">
    <div class="hud-title-box">
      <div class="hud-title">Sentence Confidence Projection</div>
      <div class="hud-hint">Drag to rotate · Scroll to zoom · Hover or click a bar or billboard</div>
    </div>
    <div class="hud-controls">
      <button class="hud-btn active" id="btnMode">Mode: Bars</button>
      <button class="hud-btn active" id="btnBillboards">Billboards: On</button>
      <button class="hud-btn" id="btnIso">Iso</button>
      <button class="hud-btn" id="btnTop">Top</button>
      <button class="hud-btn" id="btnSide">Side</button>
    </div>
  </div>

  <div class="hud-inspector" id="inspector"></div>

  <div class="hud-legend">
    <span><span class="leg-dot dot-b"></span>Biased</span>
    <span><span class="leg-dot dot-n"></span>Non-Biased</span>
    <span>Height = Confidence</span>
  </div>

  <div class="fallback-box" id="fallback">__STATIC_FALLBACK__</div>
</div>

<noscript>
  <div style="padding:16px;color:#000000;background:#ffffff;border:3px solid #000000;box-shadow:4px 4px 0 0 #000000;font-family:monospace;">
    __STATIC_FALLBACK__
  </div>
</noscript>

<script>
(function() {
  const DATA = __SENTENCE_DATA__;
  const canvas = document.getElementById("scene3d");
  const fallbackEl = document.getElementById("fallback");
  const inspectorEl = document.getElementById("inspector");

  if (!canvas || !canvas.getContext) {
    if (fallbackEl) fallbackEl.style.display = "block";
    return;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    if (fallbackEl) fallbackEl.style.display = "block";
    return;
  }

  let W = 800, H = 440, DPR = Math.min(window.devicePixelRatio || 1, 2);
  function resize() {
    const rect = canvas.parentElement.getBoundingClientRect();
    W = Math.max(300, rect.width);
    H = Math.max(260, rect.height);
    canvas.width = Math.round(W * DPR);
    canvas.height = Math.round(H * DPR);
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  }

  const reducedMotion = Boolean(
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );

  const cam = {
    yaw: -0.44,
    pitch: 0.38,
    dist: 13.8,
    targetYaw: -0.44,
    targetPitch: 0.38,
    targetDist: 13.8,
    mode: "bars",
    billboards: true
  };

  let dragging = false;
  let lastX = 0, lastY = 0;
  let hoveredIdx = -1;
  let pinnedIdx = 0;
  let hitTargets = [];
  let rafId = null;

  function scheduleRender() {
    if (rafId === null) {
      rafId = requestAnimationFrame(render);
    }
  }

  window.addEventListener("resize", () => {
    resize();
    scheduleRender();
  });

  const N = DATA.length;
  const spacing = Math.max(0.6, Math.min(2.45, 12.6 / Math.max(N, 1)));
  const span = spacing * Math.max(0, N - 1);
  const halfW = Math.max(0.14, Math.min(0.42, spacing * 0.28));
  const arcDepth = N > 2 ? Math.min(2.2, 0.55 + N * 0.08) : 0;

  const nodes = DATA.map((d, i) => {
    const t = N > 1 ? i / (N - 1) : 0.5;
    const x = -span * 0.5 + i * spacing;
    const z = (Math.cos((t - 0.5) * Math.PI) - 0.5) * arcDepth;
    const conf = typeof d.confidence === "number" ? d.confidence : 0.52;
    const h = 0.65 + conf * 3.2;
    return {
      ...d,
      wx: x,
      wz: z,
      h: h,
      hw: halfW,
      isBiased: d.label === 1
    };
  });

  function project(wx, wy, wz) {
    const x0 = wx;
    const y0 = wy - 1.65;
    const z0 = wz;
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
    const x1 = x0 * cy - z0 * sy;
    const z1 = x0 * sy + z0 * cy;
    const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const y2 = y0 * cp + z1 * sp;
    const z2 = -y0 * sp + z1 * cp;
    const depth = z2 + cam.dist;
    if (depth <= 0.6) return null;
    const scale = (Math.min(W, H) * 1.18) / depth;
    return {
      x: W * 0.5 + x1 * scale,
      y: H * 0.58 - y2 * scale,
      depth: depth,
      scale: scale
    };
  }

  function updateInspector(idx) {
    const item = nodes[idx] || nodes[0];
    if (!item) {
      inspectorEl.style.display = "none";
      return;
    }
    inspectorEl.style.display = "block";

    const confLabel = typeof item.confidence === "number"
      ? (item.confidence * 100).toFixed(1) + "%"
      : "N/A";
    const pillClass = item.isBiased ? "insp-pill-b" : "insp-pill-n";
    const pillText = item.isBiased ? "BIASED" : "NON-BIASED";

    const chipsHtml = (item.features || []).slice(0, 4).map(f => {
      const c = f.direction === "biased" ? "insp-chip-b" : "insp-chip-n";
      const sign = f.weight >= 0 ? "+" : "";
      return '<span class="insp-chip ' + c + '">' + f.term_html + " (" + sign + f.weight.toFixed(2) + ")</span>";
    }).join("");

    inspectorEl.innerHTML =
      '<div class="insp-head">' +
        '<span class="insp-id">Sentence #' + (item.index + 1) + ' · ' + confLabel + '</span>' +
        '<span class="insp-pill ' + pillClass + '">' + pillText + '</span>' +
      '</div>' +
      '<div class="insp-text">' + item.text_html + '</div>' +
      (chipsHtml ? '<div class="insp-chips">' + chipsHtml + '</div>' : '');
  }
  updateInspector(0);

  const btnMode = document.getElementById("btnMode");
  const btnBillboards = document.getElementById("btnBillboards");
  const btnIso = document.getElementById("btnIso");
  const btnTop = document.getElementById("btnTop");
  const btnSide = document.getElementById("btnSide");

  function snapOrMove(yaw, pitch, dist) {
    cam.targetYaw = yaw;
    cam.targetPitch = pitch;
    cam.targetDist = dist;
    if (reducedMotion) {
      cam.yaw = yaw;
      cam.pitch = pitch;
      cam.dist = dist;
    }
    scheduleRender();
  }

  btnMode.addEventListener("click", () => {
    cam.mode = cam.mode === "bars" ? "points" : "bars";
    btnMode.textContent = cam.mode === "bars" ? "Mode: Bars" : "Mode: Points";
    scheduleRender();
  });
  btnBillboards.addEventListener("click", () => {
    cam.billboards = !cam.billboards;
    btnBillboards.textContent = cam.billboards ? "Billboards: On" : "Billboards: Off";
    btnBillboards.classList.toggle("active", cam.billboards);
    scheduleRender();
  });
  btnIso.addEventListener("click", () => snapOrMove(-0.44, 0.38, 13.8));
  btnTop.addEventListener("click", () => snapOrMove(0.0, 1.24, 14.4));
  btnSide.addEventListener("click", () => snapOrMove(0.0, 0.18, 13.4));

  canvas.addEventListener("pointerdown", (e) => {
    dragging = true;
    lastX = e.clientX;
    lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
    scheduleRender();
  });
  canvas.addEventListener("pointermove", (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    if (dragging) {
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      cam.targetYaw += dx * 0.008;
      cam.targetPitch = Math.max(0.08, Math.min(1.38, cam.targetPitch + dy * 0.0065));
      if (reducedMotion) {
        cam.yaw = cam.targetYaw;
        cam.pitch = cam.targetPitch;
      }
      scheduleRender();
      return;
    }

    let found = -1;
    for (let i = 0; i < hitTargets.length; i++) {
      const t = hitTargets[i];
      if (mx >= t.minX && mx <= t.maxX && my >= t.minY && my <= t.maxY) {
        found = t.idx;
        break;
      }
    }
    if (found !== hoveredIdx) {
      hoveredIdx = found;
      canvas.style.cursor = found >= 0 ? "pointer" : "grab";
      updateInspector(found >= 0 ? found : pinnedIdx);
      scheduleRender();
    }
  });
  function stopDrag(e) {
    dragging = false;
    try { canvas.releasePointerCapture(e.pointerId); } catch (_) {}
    scheduleRender();
  }
  canvas.addEventListener("pointerup", stopDrag);
  canvas.addEventListener("pointercancel", stopDrag);
  canvas.addEventListener("click", () => {
    if (hoveredIdx >= 0) {
      pinnedIdx = hoveredIdx;
      updateInspector(pinnedIdx);
      scheduleRender();
    }
  });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    cam.targetDist = Math.max(6.2, Math.min(22.0, cam.targetDist + e.deltaY * 0.009));
    if (reducedMotion) cam.dist = cam.targetDist;
    scheduleRender();
  }, { passive: false });

  function drawGrid() {
    const extent = Math.max(6, span * 0.65 + 2.2);
    const step = 1.25;
    ctx.lineWidth = 1;
    ctx.strokeStyle = "#e0e0e0";
    for (let g = -extent; g <= extent + 0.01; g += step) {
      const a = project(g, 0, -extent * 0.7);
      const b = project(g, 0, extent * 0.7);
      if (a && b) {
        ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
      }
    }
    for (let g = -extent * 0.7; g <= extent * 0.7 + 0.01; g += step) {
      const a = project(-extent, 0, g);
      const b = project(extent, 0, g);
      if (a && b) {
        ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
      }
    }
    // Axes
    ctx.strokeStyle = "#000000";
    ctx.lineWidth = 2;
    const ox = project(0, 0, -extent * 0.7);
    const oy = project(0, 0, extent * 0.7);
    const oz = project(-extent, 0, 0);
    const ow = project(extent, 0, 0);
    if (ox && oy) { ctx.beginPath(); ctx.moveTo(ox.x, ox.y); ctx.lineTo(oy.x, oy.y); ctx.stroke(); }
    if (oz && ow) { ctx.beginPath(); ctx.moveTo(oz.x, oz.y); ctx.lineTo(ow.x, ow.y); ctx.stroke(); }
  }

  function drawPolygon(pts, fill, stroke, lineW) {
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
    ctx.closePath();
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lineW || 2; ctx.stroke(); }
  }

  function truncateToWidth(text, maxPx) {
    if (!text) return "";
    if (ctx.measureText(text).width <= maxPx) return text;
    let lo = 0, hi = text.length;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (ctx.measureText(text.slice(0, mid) + "...").width <= maxPx) lo = mid;
      else hi = mid - 1;
    }
    return text.slice(0, lo) + "...";
  }

  function drawBillboard(n, isFocused) {
    const stemBaseY = cam.mode === "bars" ? n.h : n.h + 0.16;
    const staggerLift = (n.index % 2 === 1 ? 1.08 : 0.42) + (isFocused ? 0.12 : 0);
    const baseTop = project(n.wx, stemBaseY, n.wz);
    const boardAnchor = project(n.wx, stemBaseY + staggerLift, n.wz);
    if (!baseTop || !boardAnchor) return null;

    // Signpost mast rising from top of bar/point
    ctx.strokeStyle = "#000000";
    ctx.lineWidth = isFocused ? 2.5 : 1.75;
    ctx.beginPath();
    ctx.moveTo(baseTop.x, baseTop.y);
    ctx.lineTo(boardAnchor.x, boardAnchor.y);
    ctx.stroke();

    // Mounting flange at base of post
    ctx.fillStyle = "#000000";
    ctx.fillRect(baseTop.x - 3, baseTop.y - 2, 6, 4);

    const k = Math.max(0.72, Math.min(1.28, boardAnchor.scale / 58)) * (isFocused ? 1.08 : 1.0);
    const bw = Math.round(132 * k);
    const bh = Math.round(52 * k);
    const bx = Math.round(boardAnchor.x - bw * 0.5);
    const by = Math.round(boardAnchor.y - bh);

    const headerH = Math.round(17 * k);
    const accent = n.isBiased ? "#e6004c" : "#00aaff";
    const tintBg = n.isBiased ? "#fff0f5" : "#eef9ff";
    const pad = Math.max(4, Math.round(6 * k));

    // Brutalist hard drop shadow
    ctx.fillStyle = "#000000";
    ctx.fillRect(bx + 4, by + 4, bw, bh);

    // Billboard panel body
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(bx, by, bw, bh);

    // Colored header banner
    ctx.fillStyle = accent;
    ctx.fillRect(bx, by, bw, headerH);

    // Header divider & outer frame
    ctx.strokeStyle = "#000000";
    ctx.lineWidth = isFocused ? 2.5 : 2;
    ctx.strokeRect(bx, by, bw, bh);
    ctx.beginPath();
    ctx.moveTo(bx, by + headerH);
    ctx.lineTo(bx + bw, by + headerH);
    ctx.stroke();

    // Header text: S# + label (left) and confidence % (right)
    const fontHead = Math.max(8, Math.round(9.5 * k));
    ctx.font = "700 " + fontHead + 'px "Space Mono", "IBM Plex Mono", ui-monospace, monospace';
    ctx.fillStyle = "#ffffff";
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    ctx.fillText("S" + (n.index + 1) + " " + (n.isBiased ? "BIASED" : "NEUTRAL"), bx + pad, by + headerH * 0.5 + 0.5);

    const confPct = typeof n.confidence === "number" ? Math.round(n.confidence * 100) + "%" : "N/A";
    ctx.textAlign = "right";
    ctx.fillText(confPct, bx + bw - pad, by + headerH * 0.5 + 0.5);

    // Top signal strip & sentence preview inside billboard body
    const fontBody = Math.max(7.5, Math.round(8.5 * k));
    const maxTextW = bw - pad * 2;
    const bodyTop = by + headerH + Math.round(4 * k);

    if (n.top_term) {
      const sign = typeof n.top_weight === "number" && n.top_weight >= 0 ? "+" : "";
      const wt = typeof n.top_weight === "number" ? " (" + sign + n.top_weight.toFixed(2) + ")" : "";
      const sigStr = truncateToWidth(n.top_term.toUpperCase() + wt, maxTextW - 4);
      const pillH = Math.round(13 * k);
      ctx.fillStyle = tintBg;
      ctx.fillRect(bx + pad, bodyTop, bw - pad * 2, pillH);
      ctx.strokeStyle = "#000000";
      ctx.lineWidth = 1;
      ctx.strokeRect(bx + pad, bodyTop, bw - pad * 2, pillH);

      ctx.font = "700 " + Math.max(7, Math.round(8 * k)) + 'px "Space Mono", "IBM Plex Mono", ui-monospace, monospace';
      ctx.fillStyle = "#000000";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(sigStr, bx + pad + 3, bodyTop + pillH * 0.5 + 0.5);

      ctx.font = "500 " + fontBody + 'px "Space Mono", "IBM Plex Mono", ui-monospace, monospace';
      ctx.fillStyle = "#333333";
      ctx.textBaseline = "top";
      ctx.fillText(truncateToWidth(n.snippet || "", maxTextW), bx + pad, bodyTop + pillH + Math.round(3 * k));
    } else {
      ctx.font = "500 " + fontBody + 'px "Space Mono", "IBM Plex Mono", ui-monospace, monospace';
      ctx.fillStyle = "#222222";
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText(truncateToWidth(n.snippet || "", maxTextW), bx + pad, bodyTop + Math.round(3 * k));
    }

    // Active focus beacon pin at top-left corner
    if (isFocused) {
      ctx.fillStyle = "#ffaa00";
      ctx.fillRect(bx - 3, by - 3, 7, 7);
      ctx.strokeStyle = "#000000";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(bx - 3, by - 3, 7, 7);
    }

    ctx.textBaseline = "alphabetic";
    return {
      idx: n.index,
      depth: boardAnchor.depth - 0.5,
      minX: bx,
      maxX: bx + bw + 4,
      minY: by,
      maxY: by + bh + 4
    };
  }

  function render() {
    const lerp = reducedMotion ? 1.0 : 0.22;
    cam.yaw += (cam.targetYaw - cam.yaw) * lerp;
    cam.pitch += (cam.targetPitch - cam.pitch) * lerp;
    cam.dist += (cam.targetDist - cam.dist) * lerp;

    ctx.clearRect(0, 0, W, H);
    drawGrid();

    if (nodes.length > 1) {
      ctx.strokeStyle = "#000000";
      ctx.lineWidth = 2;
      ctx.setLineDash([8, 6]);
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < nodes.length; i++) {
        const p = project(nodes[i].wx, nodes[i].h + 0.16, nodes[i].wz);
        if (!p) continue;
        if (!started) { ctx.moveTo(p.x, p.y); started = true; }
        else ctx.lineTo(p.x, p.y);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }

    const activeIdx = hoveredIdx >= 0 ? hoveredIdx : pinnedIdx;
    const projectedNodes = nodes.map((n, idx) => {
      const center = project(n.wx, n.h * 0.5, n.wz);
      return { n, idx, depth: center ? center.depth : 9999 };
    }).sort((a, b) => b.depth - a.depth);

    const newHits = [];
    const billboardQueue = [];
    const bbStride = N > 10 ? Math.ceil(N / 8) : 1;

    // Distinct vibrant colors for biased vs non-biased
    const BIASED_FILL = "#e6004c";
    const BIASED_SIDE = "#b3003d";
    const BIASED_TOP = "#80002e";
    const NONBIASED_FILL = "#00aaff";
    const NONBIASED_SIDE = "#0088cc";
    const NONBIASED_TOP = "#006699";

    for (let k = 0; k < projectedNodes.length; k++) {
      const { n, idx } = projectedNodes[k];
      const isFocused = idx === activeIdx;
      const strokeCol = "#000000";
      const sideCol = n.isBiased ? BIASED_SIDE : NONBIASED_SIDE;
      const topCol = n.isBiased ? BIASED_TOP : NONBIASED_TOP;
      const showBillboard = cam.billboards && (isFocused || idx % bbStride === 0);

      if (cam.mode === "bars") {
        const hw = n.hw;
        const h = n.h;
        const v = [
          project(n.wx - hw, 0, n.wz - hw),
          project(n.wx + hw, 0, n.wz - hw),
          project(n.wx + hw, 0, n.wz + hw),
          project(n.wx - hw, 0, n.wz + hw),
          project(n.wx - hw, h, n.wz - hw),
          project(n.wx + hw, h, n.wz - hw),
          project(n.wx + hw, h, n.wz + hw),
          project(n.wx - hw, h, n.wz + hw)
        ];
        if (v.some(p => !p)) continue;

        const faces = [
          { pts: [v[0], v[1], v[5], v[4]], fill: sideCol },
          { pts: [v[1], v[2], v[6], v[5]], fill: sideCol },
          { pts: [v[2], v[3], v[7], v[6]], fill: sideCol },
          { pts: [v[3], v[0], v[4], v[7]], fill: sideCol },
          { pts: [v[4], v[5], v[6], v[7]], fill: topCol }
        ].map(f => ({
          ...f,
          depth: (f.pts[0].depth + f.pts[1].depth + f.pts[2].depth + f.pts[3].depth) * 0.25
        })).sort((a, b) => b.depth - a.depth);

        for (let fi = 0; fi < faces.length; fi++) {
          drawPolygon(faces[fi].pts, faces[fi].fill, strokeCol, isFocused ? 3 : 2);
        }

        const xs = v.map(p => p.x), ys = v.map(p => p.y);
        newHits.push({
          idx,
          depth: projectedNodes[k].depth,
          minX: Math.min(...xs) - 6,
          maxX: Math.max(...xs) + 6,
          minY: Math.min(...ys) - 18,
          maxY: Math.max(...ys) + 6
        });

        if (showBillboard) {
          billboardQueue.push({ n, isFocused, depth: projectedNodes[k].depth });
        } else {
          const topP = project(n.wx, h + 0.16, n.wz);
          if (topP && N <= 26) {
            ctx.font = (isFocused ? "700 12px " : "600 11px ") + '"Space Mono", "IBM Plex Mono", ui-monospace, monospace';
            ctx.fillStyle = isFocused ? "#000000" : "#6b6b6b";
            ctx.textAlign = "center";
            ctx.fillText("S" + (n.index + 1), topP.x, topP.y - 8);
          }
        }
      } else {
        const baseP = project(n.wx, 0, n.wz);
        const topP = project(n.wx, n.h + 0.16, n.wz);
        if (!baseP || !topP) continue;

        ctx.strokeStyle = "#000000";
        ctx.lineWidth = isFocused ? 3 : 2;
        ctx.beginPath(); ctx.moveTo(baseP.x, baseP.y); ctx.lineTo(topP.x, topP.y); ctx.stroke();

        const rad = Math.max(8, Math.min(16, topP.scale * 0.14));
        ctx.fillStyle = n.isBiased ? BIASED_FILL : NONBIASED_FILL;
        ctx.strokeStyle = "#000000";
        ctx.lineWidth = isFocused ? 3 : 2;
        ctx.beginPath(); ctx.arc(topP.x, topP.y, rad, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

        // Inner dot for non-biased
        if (!n.isBiased) {
          ctx.fillStyle = "#000000";
          ctx.beginPath(); ctx.arc(topP.x, topP.y, rad * 0.4, 0, Math.PI * 2); ctx.fill();
        }

        if (showBillboard) {
          billboardQueue.push({ n, isFocused, depth: projectedNodes[k].depth });
        } else {
          ctx.font = (isFocused ? "700 12px " : "600 11px ") + '"Space Mono", "IBM Plex Mono", ui-monospace, monospace';
          ctx.fillStyle = isFocused ? "#000000" : "#6b6b6b";
          ctx.textAlign = "center";
          ctx.fillText("S" + (n.index + 1), topP.x, topP.y - rad - 8);
        }

        newHits.push({
          idx,
          depth: projectedNodes[k].depth,
          minX: topP.x - rad - 8,
          maxX: topP.x + rad + 8,
          minY: topP.y - rad - 8,
          maxY: topP.y + rad + 8
        });
      }
    }

    // Draw 3D billboards back-to-front with focused billboard on top
    billboardQueue.sort((a, b) => {
      if (a.isFocused !== b.isFocused) return a.isFocused ? 1 : -1;
      return b.depth - a.depth;
    });
    for (let bi = 0; bi < billboardQueue.length; bi++) {
      const bHit = drawBillboard(billboardQueue[bi].n, billboardQueue[bi].isFocused);
      if (bHit) newHits.push(bHit);
    }

    hitTargets = newHits.sort((a, b) => a.depth - b.depth);
    rafId = null;
    const settled =
      Math.abs(cam.targetYaw - cam.yaw) < 0.0008 &&
      Math.abs(cam.targetPitch - cam.pitch) < 0.0008 &&
      Math.abs(cam.targetDist - cam.dist) < 0.004;
    if (dragging || !settled) {
      scheduleRender();
    }
  }

  resize();
  scheduleRender();
})();
</script>
</body>
</html>
"""


def _render_3d_sentence_landscape(sentences: list[dict[str, Any]]) -> None:
    """Render the interactive 3D-projected Sentence Confidence chart."""
    payload: list[dict[str, Any]] = []
    fallback_rows: list[str] = []

    for item in sentences:
        idx = int(item.get("index", 0))
        label = int(item.get("label", 0))
        conf = item.get("confidence")
        conf_val = float(conf) if isinstance(conf, (int, float)) else None
        raw_text = str(item.get("text", "")).strip()
        text_escaped = _esc(raw_text)

        raw_feats = (item.get("influential_features") or [])[:5]
        feats_clean = [
            {
                "term_html": _esc(f.get("term", "")),
                "weight": float(f.get("weight", 0.0)),
                "direction": (
                    "biased"
                    if str(f.get("direction", "")).lower() == "biased"
                    else "non-biased"
                ),
            }
            for f in raw_feats
        ]
        top_feat = raw_feats[0] if raw_feats else None

        payload.append(
            {
                "index": idx,
                "label": label,
                "confidence": conf_val,
                "text_html": text_escaped,
                "snippet": raw_text[:48],
                "top_term": str(top_feat.get("term", "")) if top_feat else "",
                "top_weight": float(top_feat.get("weight", 0.0)) if top_feat else None,
                "features": feats_clean,
            }
        )

        bar_pct = int(round((conf_val if conf_val is not None else 0.5) * 100))
        bar_col = "#e6004c" if label == 1 else "#00aaff"
        tag = "Biased" if label == 1 else "Non-biased"
        fallback_rows.append(
            f"<div style='margin-bottom:8px;font-size:12px;'>"
            f"<strong>S{idx + 1} ({tag})</strong>: "
            f"<span style='display:inline-block;height:8px;width:{bar_pct}px;"
            f"background:{bar_col};border:2px solid #000000;margin:0 8px;'></span>"
            f"{text_escaped[:110]}</div>"
        )

    fallback_html = (
        "<div style='font-weight:700;margin-bottom:8px;'>"
        "Sentence Confidence Summary (Static Fallback)</div>"
        + "".join(fallback_rows)
    )

    scene_html = _SCENE_3D_TEMPLATE.replace(
        "__SENTENCE_DATA__", _safe_json_for_script(payload)
    ).replace("__STATIC_FALLBACK__", fallback_html)

    st.iframe(scene_html, height=440, width="stretch")


# ---------------------------------------------------------------------------
# 3D Neobrutalist Newspaper — Elongated CSS 3D Model for Header
# (CSS lives in _APP_CSS; lines are kept flat when injected into Markdown)
# ---------------------------------------------------------------------------
_NEWS_3D_HTML = r"""<div class="fl-news3d-wrap" aria-hidden="true">
<div class="fl-news3d" id="flNews3d">
<div class="np-page np-page-3"></div>
<div class="np-page np-page-2"></div>
<div class="np-page np-page-1"></div>
<div class="np-spine"></div>
<div class="np-page np-page-0">
<div>
<div class="np-masthead">THE DAILY FRAME</div>
<div class="np-dateline"><span>VOL. 04</span><span class="np-dateline-dot"></span><span>POLITICS</span></div>
<div class="np-hero-row">
<div class="np-lead-col">
<span class="np-kicker">SPIN WATCH</span>
<div class="np-headline-bar"></div>
<div class="np-headline-bar short"></div>
<div class="np-line"></div>
<div class="np-line w85"></div>
<div class="np-line w70"></div>
</div>
<div class="np-pol-box">
<svg class="np-pol-svg" viewBox="0 0 60 70" xmlns="http://www.w3.org/2000/svg">
<path d="M17 22 C16 11 23 6 33 7 C42 8 46 14 44 23 C43 18 39 14 31 14 C23 14 19 18 17 22 Z" fill="#000000"/>
<ellipse cx="18" cy="28" rx="2.5" ry="3.8" fill="#000000"/>
<ellipse cx="42" cy="28" rx="2.5" ry="3.8" fill="#000000"/>
<path d="M18 19 C18 32 22 42 30 43 C38 42 42 32 42 19 C40 13 20 13 18 19 Z" fill="#000000"/>
<circle cx="25.5" cy="25.5" r="1.8" fill="#ffffff"/>
<circle cx="34.5" cy="25.5" r="1.8" fill="#ffffff"/>
<path d="M22.5 31.5 Q30 39 37.5 31.5 Z" fill="#ffffff"/>
<rect x="26.5" y="40" width="7" height="7" fill="#000000"/>
<path d="M5 70 L9 52 Q14 46 23 45 L30 59 L37 45 Q46 46 51 52 L55 70 Z" fill="#000000"/>
<polygon points="23,45 30,59 37,45" fill="#ffffff"/>
<polygon points="28.3,46 31.7,46 32.8,64 30,68 27.2,64" fill="#e6004c"/>
<circle cx="41" cy="55" r="1.9" fill="#ffaa00"/>
</svg>
</div>
</div>
</div>
<div class="np-fold-h"></div>
<div class="np-lower-cols">
<div class="np-col">
<div class="np-subhead"></div>
<div class="np-line"></div>
<div class="np-line w90"></div>
<div class="np-quote">
<div class="np-line"></div>
<div class="np-line w70"></div>
</div>
<div class="np-line"></div>
<div class="np-line w85"></div>
<div class="np-line w70"></div>
</div>
<div class="np-col">
<div class="np-chart-box">
<div class="np-cbar b" style="height:82%;"></div>
<div class="np-cbar n" style="height:48%;"></div>
<div class="np-cbar b" style="height:95%;"></div>
<div class="np-cbar n" style="height:60%;"></div>
<div class="np-cbar b" style="height:70%;"></div>
</div>
<div class="np-line"></div>
<div class="np-line w85"></div>
<div class="np-line"></div>
<div class="np-line w70"></div>
<div class="np-line w90"></div>
</div>
</div>
<div class="np-footer-rule">
<span>P. 01</span>
<div class="np-barcode"></div>
<span>BABE</span>
</div>
</div>
</div>
<div class="np-shadow"></div>
</div>"""


# ---------------------------------------------------------------------------
# UI Section Renderers
# ---------------------------------------------------------------------------
def _render_header(active_status: str) -> None:
    """Render the editorial page header, optional final model tag, and scope note."""
    meta = _status_meta(active_status)
    status_html = (
        f'<div class="fl-header-status">'
        f'<span class="fl-tag fl-tone-{meta["tone"]}">{_esc(meta["label"])}</span>'
        f"</div>"
        if meta and meta.get("label")
        else ""
    )
    raw_header = f"""
<div class="fl-header">
<div class="fl-header-top">
<div class="fl-header-brand">
<h1 class="fl-title">FrameLens</h1>
<p class="fl-subtitle">
Sentence-level news language bias analysis with feature-weight explanations.
</p>
{status_html}
<div class="fl-scope-note">
<strong>Scope:</strong> FrameLens detects language patterns associated with bias
using models trained on the BABE dataset. It does not establish factual truth,
publisher trustworthiness, or political ideology.
</div>
</div>
{_NEWS_3D_HTML}
</div>
</div>
"""
    header_html = "\n".join(line.strip() for line in raw_header.splitlines() if line.strip())
    st.markdown(header_html, unsafe_allow_html=True)


def _render_status_banner(result: dict[str, Any]) -> None:
    """Display an honest status banner when the final model artifact runs."""
    status = str(result.get("model_status", ""))
    meta = _status_meta(status)
    if not meta:
        return
    model_path = str(result.get("model_path", "") or "")
    short_path = Path(model_path).name if model_path else ""

    banner_html = f"""
    <div class="fl-status-banner fl-tone-{meta['tone']}">
      <div>
        <div class="fl-status-title">{_esc(meta['label'])}</div>
        <div class="fl-status-detail">{_esc(meta['detail'])}</div>
      </div>
      {f'<span class="fl-tag">{_esc(short_path)}</span>' if short_path else ''}
    </div>
    """
    st.markdown(banner_html, unsafe_allow_html=True)


def _render_summary(result: dict[str, Any]) -> None:
    """Render article-level summary counts and biased/non-biased ratio bar."""
    summary = result["summary"]
    sentences = result.get("sentences", [])
    total = int(summary["total_sentences"])
    biased = int(summary["biased_count"])
    non_biased = int(summary["non_biased_count"])
    share_pct = float(summary["biased_share"]) * 100.0
    non_share_pct = max(0.0, 100.0 - share_pct)

    confs = [
        float(s["confidence"])
        for s in sentences
        if isinstance(s.get("confidence"), (int, float))
    ]
    avg_conf_str = f"{(sum(confs) / len(confs)) * 100:.1f}%" if confs else "N/A"

    kpi_html = f"""
    <div class="fl-kpi-grid">
      <div class="fl-kpi-box">
        <div class="fl-kpi-label">Total Sentences</div>
        <div class="fl-kpi-value">{total}</div>
        <div class="fl-kpi-foot">Split sequentially</div>
      </div>
      <div class="fl-kpi-box">
        <div class="fl-kpi-label">Flagged (Biased)</div>
        <div class="fl-kpi-value biased">{biased}</div>
        <div class="fl-kpi-foot">Bias-associated phrasing</div>
      </div>
      <div class="fl-kpi-box">
        <div class="fl-kpi-label">Non-biased</div>
        <div class="fl-kpi-value nonbiased">{non_biased}</div>
        <div class="fl-kpi-foot">Neutral reporting cues</div>
      </div>
      <div class="fl-kpi-box">
        <div class="fl-kpi-label">Biased Share</div>
        <div class="fl-kpi-value">{share_pct:.1f}%</div>
        <div class="fl-kpi-foot">Mean confidence: {_esc(avg_conf_str)}</div>
      </div>
    </div>
    <div class="fl-panel">
      <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;">
        <span style="font-size:0.9rem;font-weight:600;color:var(--fl-ink);">Article Sentence Distribution</span>
        <span style="font-family:var(--fl-font-mono);font-size:0.8rem;color:var(--fl-muted);">
          {biased} Biased ({share_pct:.1f}%) · {non_biased} Non-biased ({non_share_pct:.1f}%)
        </span>
      </div>
      <div class="fl-split-track">
        <div class="fl-split-biased" style="width:{share_pct:.2f}%;"></div>
        <div class="fl-split-nonbiased" style="width:{non_share_pct:.2f}%;"></div>
      </div>
    </div>
    """
    st.markdown(kpi_html, unsafe_allow_html=True)


def _render_sentence_inspector(sentences: list[dict[str, Any]]) -> None:
    """Render filter/sort controls and hairline-separated sentence breakdown."""
    st.markdown(
        """
        <div class="fl-section-head">
          <h2 class="fl-section-title">Sentence-by-Sentence Breakdown</h2>
          <span class="fl-section-sub">Black terms pushed toward Biased; black terms pushed toward Non-biased.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ctrl_left, ctrl_right = st.columns([2.2, 1.0])
    with ctrl_left:
        filter_choice = st.radio(
            "Filter sentences:",
            ["All", "Biased only", "Non-biased only"],
            horizontal=True,
        )
    with ctrl_right:
        sort_choice = st.selectbox(
            "Order sentences by:",
            [
                "Article order",
                "Highest confidence",
                "Lowest confidence",
                "Biased first",
            ],
        )

    filtered = []
    for item in sentences:
        if filter_choice == "Biased only" and item.get("label") != 1:
            continue
        if filter_choice == "Non-biased only" and item.get("label") != 0:
            continue
        filtered.append(item)

    if sort_choice == "Highest confidence":
        filtered.sort(
            key=lambda s: (
                float(s["confidence"])
                if isinstance(s.get("confidence"), (int, float))
                else -1.0
            ),
            reverse=True,
        )
    elif sort_choice == "Lowest confidence":
        filtered.sort(
            key=lambda s: (
                float(s["confidence"])
                if isinstance(s.get("confidence"), (int, float))
                else 2.0
            )
        )
    elif sort_choice == "Biased first":
        filtered.sort(
            key=lambda s: (
                0 if s.get("label") == 1 else 1,
                int(s.get("index", 0)),
            )
        )

    if not filtered:
        st.info(f"No sentences match the '{filter_choice}' filter.")
        return

    rows_html: list[str] = []
    for item in filtered:
        is_biased = item.get("label") == 1
        badge_cls = "fl-badge-biased" if is_biased else "fl-badge-nonbiased"
        fill_cls = "fl-conf-fill-b" if is_biased else "fl-conf-fill-n"
        badge_text = "Biased" if is_biased else "Non-biased"

        conf = item.get("confidence")
        if isinstance(conf, (int, float)):
            conf_pct = max(0.0, min(100.0, float(conf) * 100.0))
            conf_text = f"{conf_pct:.1f}%"
        else:
            conf_pct = 0.0
            conf_text = "N/A"

        features = item.get("influential_features") or []
        highlighted_html = _adapt_highlight_html(str(item.get("text", "")), features)

        if features:
            tok_parts = ['<span class="fl-tokens-label">Top signals:</span>']
            for feat in features:
                term_esc = _esc(feat.get("term", ""))
                weight = float(feat.get("weight", 0.0))
                f_dir = str(feat.get("direction", "")).lower()
                tok_cls = "fl-token-b" if f_dir == "biased" else "fl-token-n"
                tok_parts.append(
                    f'<span class="fl-token {tok_cls}" '
                    f'title="TF-IDF x weight contribution: {weight:+.4f}">'
                    f"{term_esc} ({weight:+.3f})</span>"
                )
            tokens_html = f'<div class="fl-tokens-row">{"".join(tok_parts)}</div>'
        else:
            tokens_html = (
                '<div class="fl-tokens-row">'
                '<span class="fl-tokens-label">'
                "No strong TF-IDF feature weights extracted for this sentence."
                "</span></div>"
            )

        idx_num = int(item.get("index", 0)) + 1
        rows_html.append(
            f'<div class="fl-sent-row">'
            f'  <div class="fl-sent-top">'
            f'    <div class="fl-sent-meta">'
            f'      <span class="fl-sent-idx">Sentence {idx_num:02d}</span>'
            f'      <span class="{badge_cls}">{badge_text}</span>'
            f'    </div>'
            f'    <div class="fl-conf-wrap">'
            f'      <div class="fl-conf-track">'
            f'        <div class="{fill_cls}" style="width:{conf_pct:.1f}%;"></div>'
            f'      </div>'
            f'      <span class="fl-conf-num">{conf_text}</span>'
            f'    </div>'
            f'  </div>'
            f'  <div class="fl-sentence-text">{highlighted_html}</div>'
            f'  {tokens_html}'
            f'</div>'
        )

    st.markdown(
        f'<div class="fl-panel">{"".join(rows_html)}</div>',
        unsafe_allow_html=True,
    )


def _render_global_xai_tab(default_global: dict[str, Any]) -> None:
    """Render diverging global feature weight bars and ranked tables."""
    st.markdown(
        f'<div class="fl-scope-note" style="margin-top:0;margin-bottom:16px;">'
        f"<strong>Limitation:</strong> {_esc(XAI_LIMITATION_NOTE)}</div>",
        unsafe_allow_html=True,
    )

    top_n = st.slider(
        "Number of top n-grams per class:",
        min_value=5,
        max_value=25,
        value=15,
        step=1,
    )
    info = default_global if top_n == 15 else _cached_global_terms(top_n=top_n)

    if not info.get("supported"):
        st.info(
            "Global linear feature weights are unavailable for the currently active model."
        )
        return

    biased_terms = info.get("biased_terms") or []
    non_biased_terms = info.get("non_biased_terms") or []
    max_abs = max(
        [abs(float(t.get("weight", 0.0))) for t in biased_terms + non_biased_terms]
        or [1.0]
    )

    col_b, col_n = st.columns(2)
    with col_b:
        rows_b = [
            f'<div class="fl-bar-row">'
            f'<div class="fl-bar-term" title="{_esc(e.get("term", ""))}">'
            f'{_esc(e.get("term", ""))}</div>'
            f'<div class="fl-bar-track">'
            f'<div class="fl-bar-fill-b" style="width:{min(100.0, (abs(float(e.get("weight", 0.0))) / max_abs) * 100.0):.1f}%;"></div></div>'
            f'<div class="fl-bar-val">{float(e.get("weight", 0.0)):+.3f}</div></div>'
            for e in biased_terms
        ]
        st.markdown(
            f'<div class="fl-panel">'
            f'<div style="font-weight:700;color:var(--fl-biased);margin-bottom:12px;">'
            f"Top Biased-Associated Terms (+ weight)</div>"
            f'{"".join(rows_b)}</div>',
            unsafe_allow_html=True,
        )
        if biased_terms:
            st.dataframe(
                pd.DataFrame(biased_terms),
                width="stretch",
                hide_index=True,
            )

    with col_n:
        rows_n = [
            f'<div class="fl-bar-row">'
            f'<div class="fl-bar-term" title="{_esc(e.get("term", ""))}">'
            f'{_esc(e.get("term", ""))}</div>'
            f'<div class="fl-bar-track">'
            f'<div class="fl-bar-fill-n" style="width:{min(100.0, (abs(float(e.get("weight", 0.0))) / max_abs) * 100.0):.1f}%;"></div></div>'
            f'<div class="fl-bar-val">{float(e.get("weight", 0.0)):+.3f}</div></div>'
            for e in non_biased_terms
        ]
        st.markdown(
            f'<div class="fl-panel">'
            f'<div style="font-weight:700;color:var(--fl-nonbiased);margin-bottom:12px;">'
            f"Top Non-biased-Associated Terms (- weight)</div>"
            f'{"".join(rows_n)}</div>',
            unsafe_allow_html=True,
        )
        if non_biased_terms:
            st.dataframe(
                pd.DataFrame(non_biased_terms),
                width="stretch",
                hide_index=True,
            )


def _render_benchmark_block(title: str, subtitle: str, csv_path: Path) -> None:
    """Render a real saved benchmark CSV with clean comparison bars."""
    st.markdown(
        f'<div class="fl-section-head">'
        f'<h2 class="fl-section-title">{_esc(title)}</h2>'
        f'<span class="fl-section-sub">{_esc(subtitle)}</span></div>',
        unsafe_allow_html=True,
    )

    df = _load_csv_safe(str(csv_path))
    if df is None:
        st.info(
            f"Saved benchmark report not found at `{csv_path.relative_to(ROOT)}`. "
            "Run the experiment pipeline to populate this comparison."
        )
        return

    str_cols = [c for c in df.columns if df[c].dtype == "object" or str(df[c].dtype) == "string"]
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    label_col = str_cols[0] if str_cols else df.columns[0]

    preferred_metric = None
    for candidate in num_cols:
        low = candidate.lower()
        if "f1" in low and "std" not in low:
            preferred_metric = candidate
            break
    if preferred_metric is None and num_cols:
        preferred_metric = num_cols[0]

    if preferred_metric is not None:
        valid_vals = df[preferred_metric].dropna()
        max_val = float(valid_vals.max()) if not valid_vals.empty else 1.0
        scale_max = 1.0 if max_val <= 1.0 else max_val

        bars_html = []
        for idx, row in df.iterrows():
            m_name = _esc(row.get(label_col, "Model"))
            val = row.get(preferred_metric)
            if pd.isna(val):
                continue
            val_f = float(val)
            pct = max(0.0, min(100.0, (val_f / scale_max) * 100.0)) if scale_max else 0.0
            is_best = val_f == max_val
            # Assign a distinct pipeline color based on row index
            pipe_colors = [
                "var(--fl-pipe-0)", "var(--fl-pipe-1)", "var(--fl-pipe-2)", "var(--fl-pipe-3)",
                "var(--fl-pipe-4)", "var(--fl-pipe-5)", "var(--fl-pipe-6)", "var(--fl-pipe-7)"
            ]
            pipe_color = pipe_colors[idx % len(pipe_colors)]
            best_tag = " (top)" if is_best else ""
            bars_html.append(
                f'<div class="fl-bar-row" style="grid-template-columns:220px 1fr 76px;">'
                f'<div class="fl-bar-term" title="{m_name}">{m_name}{best_tag}</div>'
                f'<div class="fl-bar-track">'
                f'<div style="height:100%;width:{pct:.1f}%;background:{pipe_color};"></div></div>'
                f'<div class="fl-bar-val">{val_f:.4f}</div></div>'
            )

        if bars_html:
            st.markdown(
                f'<div class="fl-panel">'
                f'<div style="font-size:0.84rem;font-weight:700;color:var(--fl-ink);margin-bottom:12px;">'
                f"Metric Comparison: <code>{_esc(preferred_metric)}</code></div>"
                f'{"".join(bars_html)}</div>',
                unsafe_allow_html=True,
            )

    st.dataframe(df, width="stretch", hide_index=True)


def _render_benchmarks_tab() -> None:
    """Display saved cross-validation benchmarks from reports/ only."""
    st.markdown(
        '<div class="fl-scope-note" style="margin-top:0;margin-bottom:16px;">'
        "<strong>Evaluation Integrity:</strong> Metrics below are read directly from "
        "saved cross-validation reports in <code>reports/</code>. Held-out "
        "<code>data/test.csv</code> is never evaluated here.</div>",
        unsafe_allow_html=True,
    )

    _render_benchmark_block(
        "Tuned Classifier Comparison (Duplicate-Safe 5-Fold CV)",
        "Source: reports/tuned_comparison.csv",
        TUNED_COMPARISON_CSV,
    )
    _render_benchmark_block(
        "Preliminary Untuned Baseline Comparison",
        "Source: reports/preliminary_comparison.csv",
        PRELIMINARY_COMPARISON_CSV,
    )


def _render_sidebar(global_info: dict[str, Any]) -> None:
    """Show model telemetry, methodology note, and collapsible global weights."""
    status = str(global_info.get("model_status", ""))
    meta = _status_meta(status)

    with st.sidebar:
        if meta:
            st.subheader("Model Telemetry")
            st.markdown(
                f'<span class="fl-tag fl-tone-{meta["tone"]}">{_esc(meta["label"])}</span>',
                unsafe_allow_html=True,
            )
            st.caption(meta["detail"])
            st.divider()

        st.subheader("About FrameLens")
        st.write(
            "Analyzes news articles sentence by sentence using a Scikit-learn "
            "TF-IDF pipeline trained on the BABE dataset."
        )
        st.caption(XAI_LIMITATION_NOTE)

        with st.expander("Global Top Feature Weights", expanded=False):
            if not global_info.get("supported"):
                st.write("Global feature weights are unavailable for the active model.")
            else:
                st.markdown(f'<div style="font-weight:700;color:var(--fl-biased);margin-bottom:8px;">Top Biased-Associated Terms</div>', unsafe_allow_html=True)
                st.dataframe(
                    pd.DataFrame((global_info.get("biased_terms") or [])[:10]),
                    width="stretch",
                    hide_index=True,
                )
                st.markdown(f'<div style="font-weight:700;color:var(--fl-nonbiased);margin-bottom:8px;margin-top:12px;">Top Non-biased-Associated Terms</div>', unsafe_allow_html=True)
                st.dataframe(
                    pd.DataFrame((global_info.get("non_biased_terms") or [])[:10]),
                    width="stretch",
                    hide_index=True,
                )


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="FrameLens — News Language Bias Workbench",
        layout="wide",
    )
    st.markdown(_APP_CSS, unsafe_allow_html=True)

    global_info = _cached_global_terms(top_n=15)
    _render_sidebar(global_info)

    last_result = st.session_state.get("last_result")
    header_status = (
        str(last_result.get("model_status"))
        if isinstance(last_result, dict) and last_result.get("model_status")
        else str(global_info.get("model_status", "mock"))
    )
    _render_header(header_status)

    tab_analyze, tab_xai, tab_bench = st.tabs(
        ["Article Analyzer", "Global XAI", "Model Benchmarks"]
    )

    with tab_analyze:
        if "article_input" not in st.session_state:
            st.session_state["article_input"] = SAMPLE_ARTICLE

        st.markdown(
            """
            <div class="fl-section-head" style="margin-top:8px;">
              <h2 class="fl-section-title">Article Input</h2>
              <span class="fl-section-sub">Paste news text or load a preset example.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        btn_col1, btn_col2, _ = st.columns([1.4, 1.0, 3.6])
        btn_col1.button(
            "Load Sample Article",
            on_click=_set_article_input,
            args=(SAMPLE_ARTICLE,),
            width="stretch",
        )
        btn_col2.button(
            "Clear Text",
            on_click=_clear_article_input,
            width="stretch",
        )

        demo_cases = _load_demo_cases()
        if demo_cases:
            with st.expander(
                f"Preset Demo Cases ({len(demo_cases)} from demo_test_texts.csv)",
                expanded=False,
            ):
                per_row = 4
                for start in range(0, len(demo_cases), per_row):
                    row_cases = demo_cases[start : start + per_row]
                    cols = st.columns(len(row_cases))
                    for col, case_item in zip(cols, row_cases):
                        label = case_item["case"].replace("_", " ").title()
                        col.button(
                            label,
                            key=f"demo_case_{start}_{case_item['case']}",
                            on_click=_set_article_input,
                            args=(case_item["raw_text"],),
                            width="stretch",
                        )

        article_text = st.text_area(
            "Paste news article text below:",
            key="article_input",
            height=160,
            placeholder="Paste one or more sentences from a news article...",
        )

        if st.button("Analyze Article", type="primary"):
            st.session_state["last_result"] = predict_article(article_text)

        result = st.session_state.get("last_result")
        if not result:
            st.markdown(
                """
                <div class="fl-panel" style="margin-top:16px;">
                  <div style="font-weight:700;color:var(--fl-ink);margin-bottom:4px;">
                    Ready to Analyze
                  </div>
                  <div style="font-size:0.875rem;color:var(--fl-muted);line-height:1.5;">
                    Click <strong>Analyze Article</strong> to split the text into sentences,
                    compute model predictions and confidence scores, and inspect influential words.
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            _render_status_banner(result)
            summary = result.get("summary", {})
            if int(summary.get("total_sentences", 0)) == 0:
                st.warning("Please enter at least one sentence to analyze.")
            else:
                _render_summary(result)

                st.markdown(
                    """
                    <div class="fl-section-head">
                      <h2 class="fl-section-title">Interactive Sentence Confidence Projection</h2>
                      <span class="fl-section-sub">Drag to inspect sentence order and confidence height.</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                _render_3d_sentence_landscape(result.get("sentences", []))
                _render_sentence_inspector(result.get("sentences", []))

    with tab_xai:
        _render_global_xai_tab(global_info)

    with tab_bench:
        _render_benchmarks_tab()


if __name__ == "__main__":
    main()