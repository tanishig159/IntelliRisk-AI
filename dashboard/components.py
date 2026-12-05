"""
Shared UI styling, KPI cards, Plotly light theme, and cached model/data loaders
for the IntelliRisk AI Streamlit dashboard.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import train_test_split

from src.config import (
    CREDIT_DEFAULT_ID_COL,
    CREDIT_DEFAULT_TARGET,
    DEFAULT_TEST_SIZE,
    FRAUD_TARGET,
    MODELS_CREDIT_DIR,
    MODELS_FRAUD_DIR,
    RANDOM_STATE,
    REPORTS_RESULTS_DIR,
)
from src.data.data_loader import load_credit_default_data, load_fraud_data
from src.explainability.shap_explainer import ShapExplainerBundle, build_shap_bundle
from src.preprocessing.credit_preprocessing import split_credit_features_target
from src.preprocessing.fraud_preprocessing import split_fraud_features_target

# ---------------------------------------------------------------------------
# Enterprise Light Theme Palette
# ---------------------------------------------------------------------------
BG_MAIN = "#F8FAFC"
CARD_BG = "#FFFFFF"
TEXT_PRIMARY = "#172554"
TEXT_SECONDARY = "#475569"
PRIMARY_BLUE = "#2563EB"
ACCENT_BLUE = "#2563EB"
TEAL_ACCENT = "#0F766E"
BORDER_COLOR = "#E2E8F0"
HIGHLIGHT_BG = "#EFF6FF"
RISK_LOW_COLOR = "#0F766E"
RISK_MED_COLOR = "#B45309"
RISK_HIGH_COLOR = "#DC2626"


def inject_fintech_theme() -> None:
    """Inject clean light-theme fintech CSS with high-contrast dark navy typography."""
    st.markdown(
        f"""
        <style>
        /* Global Canvas & Typography */
        .stApp {{
            background-color: {BG_MAIN};
            color: {TEXT_PRIMARY};
        }}
        .stApp p, .stApp li, .stApp span, .stApp label,
        .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        [data-testid="stMarkdownContainer"] {{
            color: {TEXT_PRIMARY};
        }}
        [data-testid="stCaptionContainer"], .stCaption {{
            color: {TEXT_SECONDARY} !important;
        }}
        [data-testid="stHeader"] {{
            background-color: rgba(248, 250, 252, 0.92);
            border-bottom: 1px solid {BORDER_COLOR};
        }}

        /* Sidebar */
        [data-testid="stSidebar"] {{
            background-color: {CARD_BG};
            border-right: 1px solid {BORDER_COLOR};
        }}
        [data-testid="stSidebar"] * {{
            color: {TEXT_PRIMARY};
        }}
        [data-testid="stSidebar"] [data-testid="stRadio"] > label {{
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {TEXT_SECONDARY} !important;
            margin-bottom: 0.35rem;
        }}
        [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {{
            gap: 0.35rem;
        }}
        [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] {{
            background-color: {CARD_BG};
            border: 1px solid transparent;
            border-radius: 10px;
            padding: 0.55rem 0.75rem;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }}
        [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:hover {{
            background-color: {BG_MAIN};
            border-color: {BORDER_COLOR};
        }}
        [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {{
            background-color: {HIGHLIGHT_BG};
            border-color: #BFDBFE;
        }}
        [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p {{
            color: {PRIMARY_BLUE} !important;
            font-weight: 700 !important;
        }}

        /* Page Header Banner */
        .ir-header {{
            background-color: {CARD_BG};
            border: 1px solid {BORDER_COLOR};
            border-left: 5px solid {PRIMARY_BLUE};
            border-radius: 12px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }}
        .ir-badge {{
            display: inline-block;
            background-color: {HIGHLIGHT_BG};
            color: {PRIMARY_BLUE};
            border: 1px solid #BFDBFE;
            border-radius: 999px;
            padding: 0.22rem 0.75rem;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-bottom: 0.5rem;
        }}
        .ir-title {{
            font-size: 1.65rem;
            font-weight: 700;
            color: {TEXT_PRIMARY} !important;
            margin: 0;
            line-height: 1.25;
        }}
        .ir-subtitle {{
            font-size: 0.95rem;
            color: {TEXT_SECONDARY} !important;
            margin-top: 0.35rem;
            margin-bottom: 0;
        }}

        /* KPI Cards */
        .ir-kpi {{
            background-color: {CARD_BG};
            border: 1px solid {BORDER_COLOR};
            border-radius: 12px;
            padding: 1.05rem 1.2rem;
            height: 100%;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }}
        .ir-kpi-label {{
            font-size: 0.76rem;
            font-weight: 700;
            color: {TEXT_SECONDARY} !important;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.35rem;
        }}
        .ir-kpi-value {{
            font-size: 1.65rem;
            font-weight: 800;
            color: {TEXT_PRIMARY} !important;
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
        }}
        .ir-kpi-sub {{
            font-size: 0.82rem;
            font-weight: 600;
            margin-top: 0.35rem;
        }}

        /* Risk Pill & Notice Box */
        .ir-risk-pill {{
            display: inline-block;
            padding: 0.35rem 0.9rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.9rem;
            letter-spacing: 0.02em;
        }}
        .ir-note-box {{
            background-color: {HIGHLIGHT_BG};
            border: 1px solid #BFDBFE;
            border-left: 4px solid {PRIMARY_BLUE};
            border-radius: 8px;
            padding: 0.85rem 1.05rem;
            font-size: 0.90rem;
            color: {TEXT_PRIMARY} !important;
            margin: 0.6rem 0 1.1rem 0;
            line-height: 1.5;
        }}
        .ir-inline-code {{
            display: inline !important;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.86em;
            background-color: #DBEAFE;
            color: #1E3A8A;
            border: 1px solid #BFDBFE;
            padding: 0.06rem 0.34rem;
            border-radius: 4px;
            font-weight: 600;
            white-space: nowrap;
        }}
        .ir-note-box code, .stApp code {{
            display: inline;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.85em;
            background-color: #DBEAFE !important;
            color: #1E3A8A !important;
            border: 1px solid #BFDBFE;
            padding: 0.08rem 0.34rem;
            border-radius: 4px;
            font-weight: 600;
            vertical-align: baseline;
            line-height: 1.2;
        }}

        /* Tabs */
        [data-baseweb="tab-list"] {{
            gap: 0.5rem;
            border-bottom: 2px solid {BORDER_COLOR};
            background-color: transparent;
        }}
        button[data-baseweb="tab"] {{
            background-color: {CARD_BG} !important;
            color: {TEXT_SECONDARY} !important;
            border: 1px solid {BORDER_COLOR} !important;
            border-bottom: none !important;
            border-radius: 8px 8px 0 0 !important;
            padding: 0.55rem 1.1rem !important;
            font-weight: 600 !important;
        }}
        button[data-baseweb="tab"]:hover {{
            color: {TEXT_PRIMARY} !important;
            background-color: {BG_MAIN} !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            background-color: {HIGHLIGHT_BG} !important;
            color: {PRIMARY_BLUE} !important;
            border-color: #BFDBFE !important;
            font-weight: 700 !important;
        }}

        /* Buttons */
        .stButton > button[kind="primary"],
        .stFormSubmitButton > button[kind="primary"],
        .stDownloadButton > button[kind="primary"] {{
            background-color: {PRIMARY_BLUE} !important;
            color: #FFFFFF !important;
            border: 1px solid {PRIMARY_BLUE} !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
        }}
        .stButton > button[kind="primary"] *,
        .stFormSubmitButton > button[kind="primary"] *,
        .stDownloadButton > button[kind="primary"] * {{
            color: #FFFFFF !important;
        }}
        .stButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button[kind="primary"]:hover,
        .stDownloadButton > button[kind="primary"]:hover {{
            background-color: #1D4ED8 !important;
            border-color: #1D4ED8 !important;
        }}
        .stButton > button:not([kind="primary"]),
        .stDownloadButton > button:not([kind="primary"]) {{
            background-color: {CARD_BG} !important;
            color: {TEXT_PRIMARY} !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
        }}
        .stButton > button:not([kind="primary"]):hover,
        .stDownloadButton > button:not([kind="primary"]):hover {{
            background-color: {HIGHLIGHT_BG} !important;
            border-color: {PRIMARY_BLUE} !important;
            color: {PRIMARY_BLUE} !important;
        }}

        /* Forms, Inputs, Selectboxes, Expanders, File Uploader */
        [data-testid="stForm"] {{
            background-color: {CARD_BG};
            border: 1px solid {BORDER_COLOR};
            border-radius: 12px;
            padding: 1.25rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }}
        [data-testid="stExpander"] {{
            background-color: {CARD_BG};
            border: 1px solid {BORDER_COLOR};
            border-radius: 10px;
        }}
        [data-testid="stFileUploader"] section {{
            background-color: {CARD_BG} !important;
            border: 1.5px dashed #94A3B8 !important;
            border-radius: 10px !important;
        }}
        [data-testid="stFileUploader"] section * {{
            color: {TEXT_PRIMARY} !important;
        }}
        [data-baseweb="input"] > div,
        [data-baseweb="select"] > div {{
            background-color: {CARD_BG} !important;
            border: 1px solid #CBD5E1 !important;
            color: {TEXT_PRIMARY} !important;
            border-radius: 8px !important;
        }}
        [data-baseweb="input"] input,
        [data-baseweb="select"] span {{
            color: {TEXT_PRIMARY} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, badge: str) -> None:
    """Render a consistent light-theme fintech page banner."""
    st.markdown(
        f"""
        <div class="ir-header">
            <div class="ir-badge">{html.escape(badge)}</div>
            <h1 class="ir-title">{html.escape(title)}</h1>
            <p class="ir-subtitle">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtext: str = "",
    accent_color: str = PRIMARY_BLUE,
) -> None:
    """Render a white KPI metric card with crisp dark-navy text."""
    val_size = "1.22rem" if len(value) > 13 else "1.65rem"
    st.markdown(
        f"""
        <div class="ir-kpi" style="border-top: 3px solid {accent_color};">
            <div class="ir-kpi-label">{html.escape(label)}</div>
            <div class="ir-kpi-value" style="font-size: {val_size}; overflow-wrap: anywhere;">{html.escape(value)}</div>
            <div class="ir-kpi-sub" style="color: {accent_color};">{html.escape(subtext)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_risk_pill(risk_level: str) -> str:
    """Return high-contrast HTML pill for Low, Medium, or High risk."""
    palette = {
        "Low": (RISK_LOW_COLOR, "#ECFDF5", "#A7F3D0"),
        "Medium": (RISK_MED_COLOR, "#FFFBEB", "#FDE68A"),
        "High": (RISK_HIGH_COLOR, "#FEF2F2", "#FECACA"),
    }
    fg, bg, bdr = palette.get(risk_level, (PRIMARY_BLUE, HIGHLIGHT_BG, "#BFDBFE"))
    return (
        f'<span class="ir-risk-pill" '
        f'style="color:{fg}; background-color:{bg}; border:1px solid {bdr};">'
        f"{html.escape(risk_level)} Risk</span>"
    )


def style_plotly_fig(fig: go.Figure, height: int = 400) -> go.Figure:
    """Apply consistent white-background, high-contrast light styling to Plotly."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font=dict(color=TEXT_PRIMARY, size=12),
        title_font=dict(color=TEXT_PRIMARY, size=15),
        height=height,
        margin=dict(l=50, r=30, t=60, b=50),
        legend=dict(
            bgcolor=CARD_BG,
            bordercolor=BORDER_COLOR,
            borderwidth=1,
            font=dict(color=TEXT_PRIMARY, size=11),
        ),
        hoverlabel=dict(
            bgcolor=CARD_BG,
            bordercolor=BORDER_COLOR,
            font=dict(color=TEXT_PRIMARY, size=12),
        ),
    )
    fig.update_xaxes(
        gridcolor=BORDER_COLOR,
        linecolor="#CBD5E1",
        title_font=dict(color=TEXT_PRIMARY),
        tickfont=dict(color=TEXT_SECONDARY),
        zeroline=False,
    )
    fig.update_yaxes(
        gridcolor=BORDER_COLOR,
        linecolor="#CBD5E1",
        title_font=dict(color=TEXT_PRIMARY),
        tickfont=dict(color=TEXT_SECONDARY),
        zeroline=False,
    )
    return fig


def _task_dir(task: str) -> Path:
    if task == "credit_default":
        return MODELS_CREDIT_DIR
    if task == "fraud_detection":
        return MODELS_FRAUD_DIR
    raise ValueError(f"Unknown task '{task}'.")


@st.cache_resource(show_spinner=False)
def load_selected_artifact(task: str) -> dict[str, Any]:
    """
    Load the saved `lightgbm.joblib`, `preprocessor.joblib`, and
    `selected_model_metadata.json` for a given pipeline task.
    """
    model_dir = _task_dir(task)
    meta_path = model_dir / "selected_model_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata file not found: '{meta_path}'")

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    slug = metadata.get("selected_slug", "lightgbm")
    model_path = model_dir / f"{slug}.joblib"
    prep_path = model_dir / "preprocessor.joblib"

    if not model_path.exists():
        raise FileNotFoundError(f"Serialized model not found: '{model_path}'")
    if not prep_path.exists():
        raise FileNotFoundError(f"Serialized preprocessor not found: '{prep_path}'")

    pipeline = joblib.load(model_path)
    preprocessor = joblib.load(prep_path)
    return {
        "pipeline": pipeline,
        "preprocessor": preprocessor,
        "metadata": metadata,
        "model_path": model_path,
        "metadata_path": meta_path,
    }


@st.cache_resource(show_spinner=False)
def load_shap_bundle_cached(task: str) -> ShapExplainerBundle:
    """Build and cache a TreeExplainer bundle for the selected task model."""
    model_dir = _task_dir(task)
    meta_path = model_dir / "selected_model_metadata.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    slug = metadata.get("selected_slug", "lightgbm")
    return build_shap_bundle(
        model_path=model_dir / f"{slug}.joblib",
        metadata_path=meta_path,
        task_name=task,
    )


@st.cache_data(show_spinner=False)
def load_results_csv(filename: str) -> pd.DataFrame:
    """Load an evaluation CSV table from `reports/model_evaluation/results/`."""
    path = REPORTS_RESULTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Evaluation report CSV not found: '{path}'")
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_eval_metadata(task: str) -> dict[str, Any]:
    """Load `<task>_evaluation_metadata.json`."""
    path = REPORTS_RESULTS_DIR / f"{task}_evaluation_metadata.json"
    if not path.exists():
        raise FileNotFoundError(f"Evaluation metadata JSON not found: '{path}'")
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_credit_default_cached() -> pd.DataFrame:
    """Load the UCI Credit Default dataset once per session."""
    return load_credit_default_data()


@st.cache_data(show_spinner=False)
def load_fraud_cached() -> pd.DataFrame:
    """Load the Kaggle Credit Card Fraud dataset once per session."""
    return load_fraud_data()


@st.cache_data(show_spinner=False)
def get_untouched_test_splits() -> dict[str, Any]:
    """
    Reproduce the exact deterministic Phase 1 stratified test splits
    (`random_state=42, test_size=0.20`) for evaluation curves and overview metrics.
    """
    c_df = load_credit_default_cached()
    X_c, y_c = split_credit_features_target(
        c_df, target_column=CREDIT_DEFAULT_TARGET, id_column=CREDIT_DEFAULT_ID_COL
    )
    _, X_c_test, _, y_c_test = train_test_split(
        X_c, y_c, test_size=DEFAULT_TEST_SIZE, stratify=y_c, random_state=RANDOM_STATE
    )

    f_df = load_fraud_cached()
    X_f, y_f = split_fraud_features_target(
        f_df, target_column=FRAUD_TARGET, drop_duplicates=False
    )
    _, X_f_test, _, y_f_test = train_test_split(
        X_f, y_f, test_size=DEFAULT_TEST_SIZE, stratify=y_f, random_state=RANDOM_STATE
    )

    c_art = load_selected_artifact("credit_default")
    f_art = load_selected_artifact("fraud_detection")

    c_probs = c_art["pipeline"].predict_proba(X_c_test)[:, 1]
    f_probs = f_art["pipeline"].predict_proba(X_f_test)[:, 1]

    return {
        "credit_total_rows": len(c_df),
        "credit_actual_defaults": int(c_df[CREDIT_DEFAULT_TARGET].sum()),
        "credit_X_test": X_c_test,
        "credit_y_test": y_c_test.to_numpy(),
        "credit_test_probs": c_probs,
        "credit_threshold": float(c_art["metadata"]["threshold"]),
        "fraud_total_rows": len(f_df),
        "fraud_actual_frauds": int(f_df[FRAUD_TARGET].sum()),
        "fraud_X_test": X_f_test,
        "fraud_y_test": y_f_test.to_numpy(),
        "fraud_test_probs": f_probs,
        "fraud_threshold": float(f_art["metadata"]["threshold"]),
    }


def classify_credit_risk(probability: float, threshold: float) -> str:
    """
    Map default probability into Low / Medium / High risk tiers anchored
    around the model's OOF decision threshold.
    """
    low_cutoff = min(0.20, threshold * 0.75)
    if probability < low_cutoff:
        return "Low"
    if probability < 0.50:
        return "Medium"
    return "High"
