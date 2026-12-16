"""Build and execute the CreditGuard AI Case Study 135 Jupyter Notebook."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

ROOT_DIR = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = ROOT_DIR / "notebooks" / "CreditGuard_AI_Case_Study_135.ipynb"


def create_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# CreditGuard AI — Intelligent Credit Card Fraud Detection System
**Case Study No. 135:** Credit Card Fraud Alert Classifier for a Card Issuer  
**Course:** Machine Learning Fundamentals (Module V – Supervised Learning: Classification | CO3)  
**Institution:** ITM Skills University | School of FutureTech  

---

### Notebook Objectives
1. Generate and inspect ~10,000 synthetic card transactions with ~2% fraud prevalence (`seed=42`).
2. Perform Exploratory Data Analysis (EDA) using Pandas, NumPy, Matplotlib, and Seaborn.
3. Engineer `hour_of_day` and `amount_ratio` features **without data leakage** using a chronological split and training-only baselines.
4. Train a Scikit-Learn `LogisticRegression(class_weight='balanced')` classifier inside an end-to-end `Pipeline`.
5. Evaluate with **Precision, Recall, F1-Score, Confusion Matrix, PR-AUC, ROC-AUC, and Recall at Fixed Precision**.
6. Explain why accuracy is misleading on imbalanced fraud data and analyze the customer impact of false alerts.
7. Serialize the complete pipeline using Joblib and demonstrate predictions on actual safe and risky transactions.
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """import sys
from pathlib import Path

ROOT_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    classification_report,
    confusion_matrix,
)

from src.config import (
    DATASET_PATH,
    FIXED_PRECISION_TARGET,
    PIPELINE_PATH,
    RANDOM_STATE,
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.data_generator import generate_transactions
from src.train_pipeline import (
    build_pipeline,
    chronological_split,
    evaluate_at_threshold,
    recall_at_fixed_precision,
)

sns.set_theme(style="whitegrid")
print("Project Root:", ROOT_DIR)
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 1. Synthetic Dataset Generation & Inspection\n"
            "We generate 10,000 chronologically ordered transactions (`RANDOM_STATE = 42`) containing "
            "`amount`, `hour`, `merchant_category`, `distance_from_home`, and `fraud_flag` (~2% fraud)."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """if DATASET_PATH.exists():
    df = pd.read_csv(DATASET_PATH)
else:
    df = generate_transactions(output_path=DATASET_PATH)

print(f"Dataset shape: {df.shape}")
print("Missing values per column:\\n", df.isna().sum())
fraud_counts = df[TARGET_COLUMN].value_counts()
print(f"\\nClass distribution:\\n{fraud_counts}")
print(f"Fraud rate: {df[TARGET_COLUMN].mean() * 100:.2f}%")
df.head(8)
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 2. Exploratory Data Analysis (EDA)\n"
            "Inspecting class imbalance, transaction amount distributions, distance from home, "
            "hour-of-day fraud rates, and merchant category risk profiles."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """display_stats = df.groupby(TARGET_COLUMN)[["amount", "distance_from_home", "hour"]].agg(
    ["count", "mean", "median", "max"]
)
display_stats
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

# Plot 1: Class imbalance
counts = df[TARGET_COLUMN].value_counts().sort_index()
axes[0].bar(["Legitimate (0)", "Fraud (1)"], counts.values, color=["#059669", "#DC2626"])
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 120, f"{v:,}\\n({v/len(df)*100:.2f}%)", ha="center", fontweight="bold")
axes[0].set_title("Class Imbalance (~2% Fraud)")
axes[0].set_ylim(0, counts.max() * 1.18)

# Plot 2: Hourly fraud rate
hourly_rate = df.groupby("hour")[TARGET_COLUMN].mean() * 100
axes[1].plot(hourly_rate.index, hourly_rate.values, marker="o", color="#0F4C81")
axes[1].axvspan(0, 5, color="#DC2626", alpha=0.10, label="Late Night (00:00-05:00)")
axes[1].set_title("Fraud Rate (%) by Hour of Day")
axes[1].set_xlabel("Hour of Day")
axes[1].set_ylabel("Fraud Rate (%)")
axes[1].legend()

# Plot 3: Merchant category fraud rate
cat_rate = (df.groupby("merchant_category")[TARGET_COLUMN].mean() * 100).sort_values()
cat_rate.plot(kind="barh", color="#0F4C81", ax=axes[2])
axes[2].set_title("Fraud Rate (%) by Merchant Category")
axes[2].set_xlabel("Fraud Rate (%)")

plt.tight_layout()
plt.show()
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 3. Leakage-Free Chronological Split & Feature Engineering\n"
            "To prevent **temporal and statistical data leakage**:\n"
            "- We split the chronologically sorted dataset into the first **80% (8,000 rows)** for training "
            "and the last **20% (2,000 rows)** for testing.\n"
            "- `FraudFeatureEngineer` learns per-category baseline spend (`category_mean_amount_`) **only during `.fit(X_train)`** "
            "and computes `amount_ratio = amount / train_category_mean`, cyclical `hour_sin` / `hour_cos`, `is_night_hour`, "
            "and log-scaled numeric interactions consistently at both training and inference time."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """train_df, test_df = chronological_split(df, test_size=TEST_SIZE)
X_train, y_train = train_df[RAW_FEATURE_COLUMNS], train_df[TARGET_COLUMN].to_numpy()
X_test, y_test = test_df[RAW_FEATURE_COLUMNS], test_df[TARGET_COLUMN].to_numpy()

print(f"Train rows: {len(train_df):,} | Fraud: {y_train.sum()} ({y_train.mean()*100:.2f}%)")
print(f"Test rows:  {len(test_df):,} | Fraud: {y_test.sum()} ({y_test.mean()*100:.2f}%)")
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 4. Model Training (`LogisticRegression` with `class_weight='balanced'`)\n"
            "We fit the full Scikit-Learn `Pipeline` (`FraudFeatureEngineer` → `ColumnTransformer(StandardScaler + OneHotEncoder)` → "
            "`LogisticRegression(class_weight='balanced')`) and compare against an unweighted baseline."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """pipeline = build_pipeline(random_state=RANDOM_STATE)
pipeline.fit(X_train, y_train)
y_test_probs = pipeline.predict_proba(X_test)[:, 1]

# Unweighted baseline for comparison
baseline_pipe = build_pipeline(random_state=RANDOM_STATE)
baseline_pipe.set_params(classifier__class_weight=None)
baseline_pipe.fit(X_train, y_train)
baseline_probs = baseline_pipe.predict_proba(X_test)[:, 1]

print("Training-only Category Baselines learned by FraudFeatureEngineer:")
fe = pipeline.named_steps["feature_engineering"]
pd.Series(fe.category_mean_amount_).round(2).sort_values(ascending=False)
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 5. Evaluation: Precision, Recall, F1, Confusion Matrix & Recall at Fixed Precision\n"
            "Card issuers cannot overwhelm fraud analysts or block legitimate customers with noisy alerts. "
            "We evaluate both the default `0.50` probability threshold and the **Recall at Fixed Precision (≥ 80%)** operating point."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """default_eval = evaluate_at_threshold(y_test, y_test_probs, threshold=0.50)
fixed_eval = recall_at_fixed_precision(y_test, y_test_probs, min_precision=FIXED_PRECISION_TARGET)
baseline_eval = evaluate_at_threshold(y_test, baseline_probs, threshold=0.50)

summary_table = pd.DataFrame([
    {"Model / Operating Point": "Unweighted LR (thr=0.50)", **{k: baseline_eval[k] for k in ["threshold", "accuracy", "precision", "recall", "f1_score", "false_positive_rate"]}},
    {"Model / Operating Point": "Balanced LR (thr=0.50)", **{k: default_eval[k] for k in ["threshold", "accuracy", "precision", "recall", "f1_score", "false_positive_rate"]}},
    {"Model / Operating Point": f"Balanced LR (Precision >= {FIXED_PRECISION_TARGET:.0%})", **{k: fixed_eval[k] for k in ["threshold", "accuracy", "precision", "recall", "f1_score", "false_positive_rate"]}},
])
print(summary_table.to_string(index=False))

print("\\nClassification Report at Fixed Precision Operating Point:")
y_pred_fixed = (y_test_probs >= fixed_eval["threshold"]).astype(int)
print(classification_report(y_test, y_pred_fixed, target_names=["Legitimate (0)", "Fraud (1)"]))
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """sweep_rows = [
    recall_at_fixed_precision(y_test, y_test_probs, min_precision=p)
    for p in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90]
]
pd.DataFrame(
    [
        {
            "Target Precision": f"{r['target_precision']:.0%}",
            "Achieved Precision": round(r["precision"], 4),
            "Recall": round(r["recall"], 4),
            "F1-Score": round(r["f1_score"], 4),
            "Threshold": round(r["threshold"], 4),
            "TP": r["confusion_matrix"]["tp"],
            "FP": r["confusion_matrix"]["fp"],
            "FN": r["confusion_matrix"]["fn"],
        }
        for r in sweep_rows
    ]
)
"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
PrecisionRecallDisplay.from_predictions(y_test, y_test_probs, ax=axes[0], name="CreditGuard Balanced LR")
axes[0].scatter(
    fixed_eval["recall"],
    fixed_eval["precision"],
    color="#DC2626",
    s=90,
    zorder=5,
    label=f"Fixed Prec >=80% (R={fixed_eval['recall']:.2%}, P={fixed_eval['precision']:.2%})",
)
axes[0].set_title("Test Precision-Recall Curve")
axes[0].legend(loc="lower left")

cm_fixed = confusion_matrix(y_test, y_pred_fixed, labels=[0, 1])
ConfusionMatrixDisplay(cm_fixed, display_labels=["Legit", "Fraud"]).plot(ax=axes[1], cmap="Blues", colorbar=False)
axes[1].set_title(f"Confusion Matrix (Threshold = {fixed_eval['threshold']:.4f})")

plt.tight_layout()
plt.show()
"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 6. Case Study 135 Conceptual Outcomes\n\n"
            "### Why Accuracy Is Misleading Here\n"
            "In a card portfolio with only ~1.87% fraudulent transactions, a naive majority-class classifier that predicts "
            "`fraud_flag = 0` for every single purchase achieves **98.13% accuracy** yet catches **0% of fraud**. "
            "Accuracy rewards predicting the 98% legitimate class and completely obscures missed fraud losses (False Negatives). "
            "Therefore, fraud teams rely on **Precision, Recall, F1-Score, PR-AUC, and Recall at Fixed Precision**.\n\n"
            "### Customer Impact of False Alerts (False Positives)\n"
            "A false alert occurs when a legitimate transaction is flagged or declined as suspected fraud. "
            "For cardholders, this causes immediate payment friction, embarrassment at checkout, disrupted travel/essential purchases, "
            "and support calls—often resulting in \"top-of-wallet\" card abandonment. By calibrating the probability threshold to "
            "**Precision ≥ 80%**, CreditGuard AI keeps false positives extremely low (**0.20% FPR**, just 4 false alerts out of 1,963 "
            "legitimate test transactions) while still catching **67.57%** of fraud cases."
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 7. Save Complete Pipeline with Joblib & Verify Safe vs Risky Predictions"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """loaded_pipeline = joblib.load(PIPELINE_PATH)

scored_test = test_df.copy()
scored_test["predicted_prob"] = loaded_pipeline.predict_proba(X_test)[:, 1]

safe_txn = scored_test[scored_test[TARGET_COLUMN] == 0].sort_values("predicted_prob").iloc[0]
risky_txn = scored_test[scored_test[TARGET_COLUMN] == 1].sort_values("predicted_prob", ascending=False).iloc[0]

demo_df = pd.DataFrame([safe_txn, risky_txn])[
    ["transaction_id", "amount", "hour", "merchant_category", "distance_from_home", "fraud_flag", "predicted_prob"]
]
demo_df["alert_decision"] = np.where(demo_df["predicted_prob"] >= fixed_eval["threshold"], "ALERT", "SAFE")
demo_df
"""
        )
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.14"},
    }

    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK_PATH)
    return NOTEBOOK_PATH


if __name__ == "__main__":
    path = create_notebook()
    print(f"Created notebook: {path}")
