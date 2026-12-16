"""CreditGuard AI — Intelligent Credit Card Fraud Detection System (Streamlit App)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (  # noqa: E402
    DATASET_PATH,
    METADATA_PATH,
    PIPELINE_PATH,
    PROJECT_NAME,
    PROJECT_TAGLINE,
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.data_generator import generate_transactions  # noqa: E402
from src.train_pipeline import chronological_split, evaluate_at_threshold, train_and_evaluate  # noqa: E402
from src.ui.branding import FAVICON_PNG_PATH, ensure_logo_assets  # noqa: E402
from src.ui.components import render_sidebar  # noqa: E402
from src.ui.pages import (  # noqa: E402
    render_about_page,
    render_analytics_page,
    render_dashboard_page,
    render_documentation_page,
    render_history_page,
    render_performance_page,
    render_settings_page,
    render_analyzer_page,
)
from src.ui.theme import get_active_theme, init_theme_state, inject_global_styles  # noqa: E402

if not FAVICON_PNG_PATH.exists():
    ensure_logo_assets()

st.set_page_config(
    page_title=f"{PROJECT_NAME} | {PROJECT_TAGLINE}",
    page_icon=str(FAVICON_PNG_PATH) if FAVICON_PNG_PATH.exists() else "✦",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_artifacts():
    """Load trained Joblib pipeline and metadata; auto-train if missing or incompatible."""
    if not DATASET_PATH.exists():
        generate_transactions(output_path=DATASET_PATH)

    if not PIPELINE_PATH.exists() or not METADATA_PATH.exists():
        train_and_evaluate()

    try:
        pipeline = joblib.load(PIPELINE_PATH)
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    except Exception:
        train_and_evaluate()
        pipeline = joblib.load(PIPELINE_PATH)
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    return pipeline, metadata


@st.cache_data
def load_dataset() -> pd.DataFrame:
    """Load deterministic synthetic transaction dataset."""
    if not DATASET_PATH.exists():
        return generate_transactions(output_path=DATASET_PATH)
    return pd.read_csv(DATASET_PATH)


def main() -> None:
    init_theme_state()
    inject_global_styles(get_active_theme())
    pipeline, metadata = load_artifacts()
    df = load_dataset()

    fixed_thr = float(metadata["model"]["fixed_precision_operating_point"]["threshold"])
    active_thr = float(st.session_state.get("alert_threshold", fixed_thr))
    _, test_df = chronological_split(df, test_size=TEST_SIZE)
    test_probs = pipeline.predict_proba(test_df[RAW_FEATURE_COLUMNS])[:, 1]
    sidebar_eval = evaluate_at_threshold(test_df[TARGET_COLUMN].to_numpy(), test_probs, active_thr)

    active_page = render_sidebar(
        metadata,
        active_precision=sidebar_eval["precision"],
        active_recall=sidebar_eval["recall"],
        model_online=(PIPELINE_PATH.exists() and pipeline is not None),
    )

    if active_page == "Dashboard":
        render_dashboard_page(df, pipeline, metadata)
    elif active_page == "Transaction Analyzer":
        render_analyzer_page(pipeline, metadata)
    elif active_page == "Transaction History":
        render_history_page(df, pipeline, metadata)
    elif active_page == "Fraud Analytics":
        render_analytics_page(df, pipeline, metadata)
    elif active_page == "Model Performance":
        render_performance_page(df, pipeline, metadata)
    elif active_page == "Settings":
        render_settings_page(df, pipeline, metadata)
    elif active_page == "Documentation":
        render_documentation_page()
    elif active_page == "About Project":
        render_about_page(metadata)
    else:
        render_dashboard_page(df, pipeline, metadata)


if __name__ == "__main__":
    main()
