"""Automated unit and integration tests for CreditGuard AI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (  # noqa: E402
    DATASET_PATH,
    MERCHANT_CATEGORIES,
    METADATA_PATH,
    N_TRANSACTIONS,
    PIPELINE_PATH,
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
)
from src.data_generator import generate_transactions  # noqa: E402
from src.features import FraudFeatureEngineer  # noqa: E402
from src.train_pipeline import chronological_split, recall_at_fixed_precision  # noqa: E402


def test_dataset_exists_and_matches_case_study_specs():
    assert DATASET_PATH.exists(), "Dataset CSV must exist."
    df = pd.read_csv(DATASET_PATH)
    assert len(df) == N_TRANSACTIONS
    for col in ["transaction_id", "timestamp", *RAW_FEATURE_COLUMNS, TARGET_COLUMN]:
        assert col in df.columns

    fraud_rate = df[TARGET_COLUMN].mean()
    assert 0.015 <= fraud_rate <= 0.025, f"Expected ~2% fraud, got {fraud_rate:.4f}"
    assert set(df["merchant_category"].unique()).issubset(set(MERCHANT_CATEGORIES))
    assert (df["hour"].between(0, 23)).all()
    assert (df["amount"] > 0).all()
    assert (df["distance_from_home"] >= 0).all()


def test_feature_engineering_has_no_data_leakage():
    df = pd.read_csv(DATASET_PATH)
    train_df, test_df = chronological_split(df)

    fe = FraudFeatureEngineer()
    fe.fit(train_df[RAW_FEATURE_COLUMNS])

    # Verify learned category means match training split only (not full/test dataset)
    train_grocery_mean = float(
        train_df.loc[train_df["merchant_category"] == "Grocery", "amount"].mean()
    )
    assert fe.category_mean_amount_["Grocery"] == pytest.approx(train_grocery_mean, rel=1e-6)

    transformed_test = fe.transform(test_df[RAW_FEATURE_COLUMNS])
    assert "hour_of_day" in transformed_test.columns
    assert "amount_ratio" in transformed_test.columns
    assert not transformed_test.isna().any().any()


def test_saved_joblib_pipeline_and_metadata():
    assert PIPELINE_PATH.exists(), "Saved Joblib pipeline must exist."
    assert METADATA_PATH.exists(), "Model metadata JSON must exist."

    pipeline = joblib.load(PIPELINE_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    assert "fixed_precision_operating_point" in metadata["model"]
    fixed_op = metadata["model"]["fixed_precision_operating_point"]
    assert 0.0 <= fixed_op["precision"] <= 1.0
    assert 0.0 <= fixed_op["recall"] <= 1.0

    # Verify single-row inference consistency for safe and risky examples
    safe_ex = metadata["demo_predictions"]["safe_example"]
    risky_ex = metadata["demo_predictions"]["risky_example"]

    safe_df = pd.DataFrame(
        [
            {
                "amount": safe_ex["amount"],
                "hour": safe_ex["hour"],
                "merchant_category": safe_ex["merchant_category"],
                "distance_from_home": safe_ex["distance_from_home"],
            }
        ]
    )
    risky_df = pd.DataFrame(
        [
            {
                "amount": risky_ex["amount"],
                "hour": risky_ex["hour"],
                "merchant_category": risky_ex["merchant_category"],
                "distance_from_home": risky_ex["distance_from_home"],
            }
        ]
    )

    safe_prob = float(pipeline.predict_proba(safe_df)[0, 1])
    risky_prob = float(pipeline.predict_proba(risky_df)[0, 1])
    threshold = float(fixed_op["threshold"])

    assert safe_prob < threshold, "Safe example must score below alert threshold."
    assert risky_prob >= threshold, "Risky example must trigger fraud alert."
    assert risky_prob > safe_prob


def test_edge_case_and_invalid_inputs_handled_gracefully():
    import numpy as np

    pipeline = joblib.load(PIPELINE_PATH)
    edge_df = pd.DataFrame(
        [
            {"amount": 0.0, "hour": 12, "merchant_category": "Grocery", "distance_from_home": 1.0},
            {"amount": -50.0, "hour": 12, "merchant_category": "Grocery", "distance_from_home": 1.0},
            {"amount": 50.0, "hour": -1, "merchant_category": "Grocery", "distance_from_home": 1.0},
            {"amount": 50.0, "hour": 25, "merchant_category": "Grocery", "distance_from_home": 1.0},
            {"amount": 100000.0, "hour": 3, "merchant_category": "Electronics", "distance_from_home": 500.0},
            {"amount": 50.0, "hour": 12, "merchant_category": "Grocery", "distance_from_home": -10.0},
            {"amount": None, "hour": None, "merchant_category": "UnknownCat", "distance_from_home": None},
        ]
    )
    probs = pipeline.predict_proba(edge_df)[:, 1]
    assert probs.shape == (7,)
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    # Verify UI clamps out-of-range inputs and catches invalid session state gracefully
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=25)
    at.run()
    analyzer_btn = [b for b in at.sidebar.button if b.label == "Transaction Analyzer"][0]
    analyzer_btn.click().run()
    assert not at.exception
    amt_input = [n for n in at.number_input if n.key == "txn_amount"][0]
    amt_input.set_value(0.0).run()
    assert not at.exception
    amt_after = [n for n in at.number_input if n.key == "txn_amount"][0]
    assert amt_after.value == pytest.approx(0.01, abs=1e-6)

    # Verify max reasonable amount (100000.0) scores without exception
    amt_input = [n for n in at.number_input if n.key == "txn_amount"][0]
    amt_input.set_value(100000.0).run()
    assert not at.exception


def test_recall_at_fixed_precision_helper():
    import numpy as np

    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    y_probs = np.array([0.1, 0.2, 0.3, 0.7, 0.4, 0.5, 0.6, 0.8, 0.9, 0.95])
    res = recall_at_fixed_precision(y_true, y_probs, min_precision=0.80)
    assert res["precision"] >= 0.80
    assert res["recall"] > 0.0


def test_logo_assets_exist():
    from src.ui.branding import LOGOS_DIR

    expected_files = [
        "creditguard_primary.svg",
        "creditguard_primary_halftone.svg",
        "creditguard_secondary.svg",
        "creditguard_compact.svg",
        "creditguard_sidebar.svg",
        "creditguard_favicon.svg",
        "creditguard_favicon.png",
    ]
    for fname in expected_files:
        fpath = LOGOS_DIR / fname
        assert fpath.exists() and fpath.stat().st_size > 0, f"Missing logo asset: {fpath}"


def test_system_information_dynamic_fields():
    from src import __version__
    from src.config import get_system_information

    info = get_system_information(pipeline_loaded=True)
    assert info["Application Name"] == "CreditGuard AI"
    assert info["Version"] == __version__
    assert info["Release Channel"] == "Stable"
    assert info["Case Study"] == "No. 135"
    assert info["Model Status"] == "Online"
    assert info["Dataset Status"] == "Available"
    assert info["Model Configuration"] == "class_weight='balanced'"
    assert "Scikit-learn" in info["Machine Learning Library"]
    assert "Streamlit" in info["Framework"]


def test_streamlit_app_renders_all_pages_and_interactions():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=25)
    at.run()
    assert not at.exception, f"App raised exception on Dashboard load: {at.exception}"
    assert at.session_state["theme_mode"] == "Dark Mode"

    # Confirm Appearance controls were removed from sidebar
    sidebar_labels = [b.label for b in at.sidebar.button]
    assert "Dark" not in sidebar_labels and "Light" not in sidebar_labels
    sidebar_html = " ".join(m.value for m in at.sidebar.markdown)
    assert "Active Inference Policy" in sidebar_html
    assert "ONLINE" in sidebar_html

    # Verify functional Search Pages in sidebar
    search_box = [t for t in at.sidebar.text_input if t.key == "sidebar_nav_search"][0]
    search_box.input("zzzznotfound").run()
    assert not at.exception
    assert "No pages match" in " ".join(m.value for m in at.sidebar.markdown)

    search_box = [t for t in at.sidebar.text_input if t.key == "sidebar_nav_search"][0]
    search_box.input("hist").run()
    assert not at.exception
    match_btn = [b for b in at.sidebar.button if b.label == "Transaction History"][0]
    match_btn.click().run()
    assert not at.exception
    assert at.session_state["active_page"] == "Transaction History"
    assert at.session_state["sidebar_nav_search"] == ""

    # Verify every navigation page renders with zero exceptions in Dark Mode
    nav_pages = [
        "Transaction Analyzer",
        "Transaction History",
        "Fraud Analytics",
        "Model Performance",
        "Settings",
        "Documentation",
        "About Project",
        "Dashboard",
    ]
    for page in nav_pages:
        btn = [b for b in at.sidebar.button if b.label == page][0]
        btn.click().run()
        assert not at.exception, f"Exception on page '{page}' (Dark Mode): {at.exception}"

    # Switch to Light Mode via Settings Appearance & Personalization and test all pages
    settings_btn = [b for b in at.sidebar.button if b.label == "Settings"][0]
    settings_btn.click().run()
    assert not at.exception
    theme_radio = [r for r in at.radio if r.key == "settings_theme_radio"][0]
    theme_radio.set_value("Light Mode").run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "Light Mode"
    light_css = " ".join(m.value for m in at.markdown)
    assert "#F5F5F5" in light_css and "#E5E7EB" in light_css

    for page in nav_pages:
        btn = [b for b in at.sidebar.button if b.label == page][0]
        btn.click().run()
        assert not at.exception, f"Exception on page '{page}' (Light Mode): {at.exception}"

    # Switch back to Dark Mode via Settings
    settings_btn = [b for b in at.sidebar.button if b.label == "Settings"][0]
    settings_btn.click().run()
    theme_radio = [r for r in at.radio if r.key == "settings_theme_radio"][0]
    theme_radio.set_value("Dark Mode").run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "Dark Mode"
    dark_css = " ".join(m.value for m in at.markdown)
    assert "#101010" in dark_css and "#090909" in dark_css

    # Verify Transaction Analyzer custom SAFE and FRAUD ALERT result panels
    analyzer_btn = [b for b in at.sidebar.button if b.label == "Transaction Analyzer"][0]
    analyzer_btn.click().run()
    assert not at.exception

    safe_btn = [b for b in at.button if "Safe" in b.label][0]
    safe_btn.click().run()
    assert not at.exception
    safe_html = " ".join(m.value for m in at.markdown)
    assert "Transaction approved" in safe_html
    assert "#0D2B20" in safe_html and "#34D399" in safe_html

    risky_btn = [b for b in at.button if "Risky" in b.label][0]
    risky_btn.click().run()
    assert not at.exception
    risky_html = " ".join(m.value for m in at.markdown)
    assert "Transaction flagged for review" in risky_html
    assert "#351515" in risky_html and "#F87171" in risky_html

    analyze_btn = [b for b in at.button if "Analyze Transaction" in b.label][0]
    analyze_btn.click().run()
    assert not at.exception
    assert "Transaction flagged for review" in " ".join(m.value for m in at.markdown)

    # Verify Transaction History filter & reset interactions
    hist_btn = [b for b in at.sidebar.button if b.label == "Transaction History"][0]
    hist_btn.click().run()
    assert not at.exception

    reset_btn = [b for b in at.button if b.label == "Reset Filters"][0]
    reset_btn.click().run()
    assert not at.exception

    # Verify About Project excludes Compact Identity Mark and uses 2-line description
    about_btn = [b for b in at.sidebar.button if b.label == "About Project"][0]
    about_btn.click().run()
    assert not at.exception
    about_text = " ".join(m.value for m in at.markdown)
    assert "Compact Identity Mark" not in about_text
    assert "Custom geometric CG monogram" not in about_text
    assert "Learn about Case Study No. 135" in about_text

    # Verify Dashboard renders translucent status pills without circle dots
    dash_btn = [b for b in at.sidebar.button if b.label == "Dashboard"][0]
    dash_btn.click().run()
    assert not at.exception
    dash_html = " ".join(m.value for m in at.markdown)
    assert "cg-status-pill" in dash_html
    assert "🟢" not in dash_html and "🔴" not in dash_html

    # Verify Settings System Information & threshold propagation
    settings_btn = [b for b in at.sidebar.button if b.label == "Settings"][0]
    settings_btn.click().run()
    assert not at.exception
    settings_md = " ".join(m.value for m in at.markdown)
    assert "Appearance &amp; Personalization" in settings_md
    assert "C. System Information" in settings_md
    assert "1.0.0" in settings_md
    assert "Stable" in settings_md
    op_radio = [r for r in at.radio if r.key != "settings_theme_radio"][0]
    op_radio.set_value("Balanced Sensitivity (Threshold = 0.50)").run()
    assert not at.exception
    assert at.session_state["alert_threshold"] == pytest.approx(0.50, abs=1e-6)
