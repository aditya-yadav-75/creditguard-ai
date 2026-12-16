"""Exploratory Data Analysis and model evaluation visualizations for CreditGuard AI."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    confusion_matrix,
)

from src.config import (
    DATASET_PATH,
    FIGURES_DIR,
    METADATA_PATH,
    PIPELINE_PATH,
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.train_pipeline import chronological_split

sns.set_theme(style="whitegrid", palette="deep")
PRIMARY_BLUE = "#0F4C81"
ALERT_RED = "#DC2626"
SAFE_GREEN = "#059669"


def generate_all_figures(
    dataset_path: Path = DATASET_PATH,
    pipeline_path: Path = PIPELINE_PATH,
    metadata_path: Path = METADATA_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate publication-quality EDA and evaluation charts saved as PNGs."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(dataset_path)
    pipeline = joblib.load(pipeline_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    train_df, test_df = chronological_split(df, test_size=TEST_SIZE)
    fe = pipeline.named_steps["feature_engineering"]
    engineered_df = fe.transform(df[RAW_FEATURE_COLUMNS])
    engineered_df[TARGET_COLUMN] = df[TARGET_COLUMN].values

    created_paths: list[Path] = []

    # 1. Class Imbalance Bar Chart
    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    bars = ax.bar(
        ["Legitimate (0)", "Fraudulent (1)"],
        counts.values,
        color=[SAFE_GREEN, ALERT_RED],
        width=0.55,
    )
    for bar, cnt in zip(bars, counts.values):
        pct = cnt / len(df) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            cnt + len(df) * 0.015,
            f"{cnt:,} ({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    ax.set_title("CreditGuard AI — Severe Class Imbalance (~2% Fraud)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Transactions")
    ax.set_ylim(0, counts.max() * 1.15)
    p1 = figures_dir / "01_class_imbalance.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    created_paths.append(p1)

    # 2. Amount & Distance Distributions by Class (log scale)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.boxplot(
        data=engineered_df,
        x=TARGET_COLUMN,
        y="log_amount",
        hue=TARGET_COLUMN,
        palette={0: SAFE_GREEN, 1: ALERT_RED},
        legend=False,
        ax=axes[0],
    )
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["Legitimate", "Fraud"])
    axes[0].set_title("Log Transaction Amount by Class", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("log(1 + Amount)")

    sns.boxplot(
        data=engineered_df,
        x=TARGET_COLUMN,
        y="log_distance",
        hue=TARGET_COLUMN,
        palette={0: SAFE_GREEN, 1: ALERT_RED},
        legend=False,
        ax=axes[1],
    )
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Legitimate", "Fraud"])
    axes[1].set_title("Log Distance from Home by Class", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("log(1 + Distance km)")

    fig.suptitle("CreditGuard AI — Monetary & Spatial Risk Drivers", fontsize=13, fontweight="bold")
    p2 = figures_dir / "02_amount_distance_distributions.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    created_paths.append(p2)

    # 3. Fraud Rate by Hour of Day & Merchant Category
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    hourly_rate = df.groupby("hour")[TARGET_COLUMN].mean() * 100
    axes[0].plot(hourly_rate.index, hourly_rate.values, marker="o", color=PRIMARY_BLUE, linewidth=2)
    axes[0].axvspan(0, 5, color=ALERT_RED, alpha=0.10, label="Late-Night Window (00:00–05:00)")
    axes[0].axvspan(23, 23.5, color=ALERT_RED, alpha=0.10)
    axes[0].set_title("Fraud Rate (%) by Hour of Day", fontweight="bold")
    axes[0].set_xlabel("Hour of Day (0–23)")
    axes[0].set_ylabel("Fraud Rate (%)")
    axes[0].set_xticks(range(0, 24, 2))
    axes[0].legend()

    cat_rate = (df.groupby("merchant_category")[TARGET_COLUMN].mean() * 100).sort_values()
    cat_rate.plot(kind="barh", color=PRIMARY_BLUE, ax=axes[1])
    axes[1].set_title("Fraud Rate (%) by Merchant Category", fontweight="bold")
    axes[1].set_xlabel("Fraud Rate (%)")
    axes[1].set_ylabel("")

    p3 = figures_dir / "03_temporal_and_category_fraud_rates.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    created_paths.append(p3)

    # 4. Engineered Feature: Amount Ratio vs Fraud
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.kdeplot(
        data=engineered_df[engineered_df[TARGET_COLUMN] == 0],
        x="log_amount_ratio",
        label="Legitimate",
        color=SAFE_GREEN,
        fill=True,
        alpha=0.3,
        ax=ax,
    )
    sns.kdeplot(
        data=engineered_df[engineered_df[TARGET_COLUMN] == 1],
        x="log_amount_ratio",
        label="Fraud",
        color=ALERT_RED,
        fill=True,
        alpha=0.35,
        ax=ax,
    )
    ax.set_title("CreditGuard AI — Engineered Amount Ratio Separation", fontsize=13, fontweight="bold")
    ax.set_xlabel("log(1 + Amount / Category Training Mean)")
    ax.legend()
    p4 = figures_dir / "04_engineered_amount_ratio.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    created_paths.append(p4)

    # 5. Model Evaluation: Precision-Recall Curve & ROC Curve on Test Set
    X_test = test_df[RAW_FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN].to_numpy()
    y_probs = pipeline.predict_proba(X_test)[:, 1]
    fixed_op = metadata["model"]["fixed_precision_operating_point"]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    PrecisionRecallDisplay.from_predictions(
        y_test, y_probs, ax=axes[0], name="CreditGuard LR (Balanced)", curve_kwargs={"color": PRIMARY_BLUE}
    )
    axes[0].scatter(
        fixed_op["recall"],
        fixed_op["precision"],
        color=ALERT_RED,
        s=90,
        zorder=5,
        label=(
            f"Operating Point (P={fixed_op['precision']:.2f}, "
            f"R={fixed_op['recall']:.2f}, thr={fixed_op['threshold']:.2f})"
        ),
    )
    axes[0].axhline(fixed_op["target_precision"], linestyle="--", color="gray", alpha=0.7)
    axes[0].set_title("Test Precision-Recall Curve", fontweight="bold")
    axes[0].legend(loc="lower left")

    RocCurveDisplay.from_predictions(
        y_test, y_probs, ax=axes[1], name="CreditGuard LR (Balanced)", curve_kwargs={"color": PRIMARY_BLUE}
    )
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.6)
    axes[1].set_title("Test ROC Curve", fontweight="bold")

    p5 = figures_dir / "05_pr_and_roc_curves.png"
    fig.tight_layout()
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    created_paths.append(p5)

    # 6. Confusion Matrices (Default 0.50 vs Fixed-Precision Operating Point)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    cm_default = confusion_matrix(y_test, (y_probs >= 0.50).astype(int), labels=[0, 1])
    cm_fixed = confusion_matrix(
        y_test, (y_probs >= fixed_op["threshold"]).astype(int), labels=[0, 1]
    )

    ConfusionMatrixDisplay(cm_default, display_labels=["Legit", "Fraud"]).plot(
        ax=axes[0], cmap="Blues", colorbar=False
    )
    axes[0].set_title("Confusion Matrix (Threshold = 0.50)", fontweight="bold")

    ConfusionMatrixDisplay(cm_fixed, display_labels=["Legit", "Fraud"]).plot(
        ax=axes[1], cmap="Blues", colorbar=False
    )
    axes[1].set_title(
        f"Confusion Matrix (Fixed Precision thr = {fixed_op['threshold']:.3f})",
        fontweight="bold",
    )

    p6 = figures_dir / "06_confusion_matrices.png"
    fig.tight_layout()
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    created_paths.append(p6)

    # 7. Top Model Coefficients (Explainability)
    coefs = pd.DataFrame(metadata["model"]["feature_coefficients"]).head(12)
    coefs = coefs.sort_values("coefficient")
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    colors = [ALERT_RED if c > 0 else SAFE_GREEN for c in coefs["coefficient"]]
    ax.barh(coefs["feature"], coefs["coefficient"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("CreditGuard AI — Top Logistic Regression Coefficients (Log-Odds)", fontweight="bold")
    ax.set_xlabel("Standardized Coefficient (+ increases fraud risk)")
    p7 = figures_dir / "07_feature_coefficients.png"
    fig.tight_layout()
    fig.savefig(p7, dpi=150)
    plt.close(fig)
    created_paths.append(p7)

    return created_paths


if __name__ == "__main__":
    paths = generate_all_figures()
    for p in paths:
        print(f"Saved figure: {p}")
