"""Configuration constants, paths, and runtime metadata for CreditGuard AI."""

from __future__ import annotations

import os
import platform
from pathlib import Path

from src import __app_name__, __tagline__, __version__

PROJECT_NAME = __app_name__
PROJECT_TAGLINE = __tagline__
APP_VERSION = __version__
RELEASE_CHANNEL = "Stable"
CASE_STUDY_NUMBER = "No. 135"
CASE_STUDY_INFO = "Case Study No. 135 – Machine Learning Fundamentals | ITM Skills University | School of FutureTech"

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DATASET_PATH = DATA_DIR / "creditguard_transactions.csv"
PIPELINE_PATH = MODELS_DIR / "creditguard_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
EVAL_REPORT_PATH = REPORTS_DIR / "evaluation_report.json"

RANDOM_STATE = 42
N_TRANSACTIONS = 10_000
TARGET_FRAUD_RATE = 0.02
TEST_SIZE = 0.20

# Fixed-precision operating target for fraud analyst alert queue
FIXED_PRECISION_TARGET = 0.80

MERCHANT_CATEGORIES = [
    "Grocery",
    "Gas & Fuel",
    "Dining & Restaurants",
    "Retail & Apparel",
    "Entertainment",
    "Online Services",
    "Electronics",
    "Travel & Lodging",
]

# Typical spend profiles per category (log-normal location/scale parameters)
CATEGORY_PROFILES = {
    "Grocery": {"median_amt": 55.0, "sigma": 0.65, "base_risk": -1.1},
    "Gas & Fuel": {"median_amt": 42.0, "sigma": 0.45, "base_risk": -0.9},
    "Dining & Restaurants": {"median_amt": 48.0, "sigma": 0.60, "base_risk": -0.8},
    "Retail & Apparel": {"median_amt": 85.0, "sigma": 0.70, "base_risk": -0.3},
    "Entertainment": {"median_amt": 65.0, "sigma": 0.65, "base_risk": -0.2},
    "Online Services": {"median_amt": 75.0, "sigma": 0.80, "base_risk": 0.4},
    "Electronics": {"median_amt": 210.0, "sigma": 0.75, "base_risk": 0.9},
    "Travel & Lodging": {"median_amt": 240.0, "sigma": 0.80, "base_risk": 0.8},
}

RAW_FEATURE_COLUMNS = ["amount", "hour", "merchant_category", "distance_from_home"]
TARGET_COLUMN = "fraud_flag"


def detect_runtime_environment() -> str:
    """Detect whether CreditGuard AI is running in Production (cloud) or Local."""
    explicit = os.getenv("CREDITGUARD_ENV")
    if explicit:
        return explicit.strip()
    is_cloud = any(
        [
            bool(os.getenv("STREAMLIT_SHARING_MODE")),
            bool(os.getenv("IS_STREAMLIT_CLOUD")),
            str(ROOT_DIR).startswith("/mount/src"),
            "streamlit" in os.getenv("HOSTNAME", "").lower(),
        ]
    )
    return "Production" if is_cloud else "Local"


def get_system_information(pipeline_loaded: bool = True) -> dict[str, str]:
    """Return dynamic runtime and version metadata from centralized constants."""
    import sklearn
    import streamlit as st

    model_online = PIPELINE_PATH.exists() and pipeline_loaded
    dataset_available = DATASET_PATH.exists()

    return {
        "Application Name": PROJECT_NAME,
        "Product Description": PROJECT_TAGLINE,
        "Case Study": CASE_STUDY_NUMBER,
        "Version": APP_VERSION,
        "Release Channel": RELEASE_CHANNEL,
        "Environment": detect_runtime_environment(),
        "Framework": f"Streamlit v{st.__version__}",
        "Machine Learning Library": f"Scikit-learn v{sklearn.__version__}",
        "Algorithm": "Logistic Regression",
        "Model Configuration": "class_weight='balanced'",
        "Python Version": platform.python_version(),
        "Model Status": "Online" if model_online else "Offline",
        "Dataset Status": "Available" if dataset_available else "Missing",
    }
