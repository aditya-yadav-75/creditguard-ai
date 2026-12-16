"""Training and evaluation pipeline for CreditGuard AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    DATASET_PATH,
    EVAL_REPORT_PATH,
    FIXED_PRECISION_TARGET,
    METADATA_PATH,
    PIPELINE_PATH,
    RANDOM_STATE,
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.data_generator import generate_transactions
from src.features import (
    CATEGORICAL_FEATURES,
    ENGINEERED_NUMERIC_FEATURES,
    FraudFeatureEngineer,
)


def build_pipeline(random_state: int = RANDOM_STATE) -> Pipeline:
    """Build the complete CreditGuard AI preprocessing + classification pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ENGINEERED_NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    pipeline = Pipeline(
        steps=[
            ("feature_engineering", FraudFeatureEngineer()),
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=random_state,
                ),
            ),
        ]
    )
    return pipeline


def evaluate_at_threshold(
    y_true: np.ndarray, y_probs: np.ndarray, threshold: float
) -> dict[str, Any]:
    """Compute classification metrics and confusion matrix at a probability threshold."""
    y_pred = (y_probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    return {
        "threshold": round(float(threshold), 6),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "false_positive_rate": round(float(fp / max(fp + tn, 1)), 4),
        "alert_rate": round(float((tp + fp) / max(len(y_true), 1)), 4),
    }


def recall_at_fixed_precision(
    y_true: np.ndarray, y_probs: np.ndarray, min_precision: float
) -> dict[str, Any]:
    """Find the operating threshold maximizing recall subject to precision >= min_precision."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
    # Exclude the last point where threshold is undefined (precision=1.0, recall=0.0)
    p_vals = precisions[:-1]
    r_vals = recalls[:-1]

    valid_idx = np.where((p_vals >= min_precision) & (r_vals > 0.0))[0]
    if len(valid_idx) == 0:
        best_idx = int(np.argmax(p_vals))
        achieved = False
    else:
        # Among thresholds achieving >= min_precision, pick the one with highest recall
        best_recall_in_valid = r_vals[valid_idx].max()
        candidates = valid_idx[r_vals[valid_idx] == best_recall_in_valid]
        best_idx = int(candidates[-1])
        achieved = True

    chosen_threshold = float(thresholds[best_idx])
    metrics = evaluate_at_threshold(y_true, y_probs, chosen_threshold)
    metrics["target_precision"] = float(min_precision)
    metrics["target_achieved"] = achieved
    return metrics


def chronological_split(
    df: pd.DataFrame, test_size: float = TEST_SIZE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split chronologically ordered transactions into train and test without leakage."""
    ordered = df.sort_values("timestamp").reset_index(drop=True)
    split_idx = int(len(ordered) * (1.0 - test_size))
    return ordered.iloc[:split_idx].copy(), ordered.iloc[split_idx:].copy()


def extract_feature_importance(pipeline: Pipeline) -> list[dict[str, float | str]]:
    """Extract standardized Logistic Regression coefficients for interpretability."""
    preprocessor = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]

    cat_encoder = preprocessor.named_transformers_["cat"]
    cat_names = list(cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES))
    feature_names = list(ENGINEERED_NUMERIC_FEATURES) + cat_names
    coefs = clf.coef_[0]

    items = [
        {"feature": name, "coefficient": round(float(coef), 4)}
        for name, coef in zip(feature_names, coefs)
    ]
    items.sort(key=lambda item: abs(float(item["coefficient"])), reverse=True)
    return items


def train_and_evaluate(
    dataset_path: Path = DATASET_PATH,
    pipeline_path: Path = PIPELINE_PATH,
    metadata_path: Path = METADATA_PATH,
    eval_report_path: Path = EVAL_REPORT_PATH,
) -> dict[str, Any]:
    """Run full CreditGuard AI training, evaluation, and artifact serialization."""
    if not dataset_path.exists():
        df = generate_transactions(output_path=dataset_path)
    else:
        df = pd.read_csv(dataset_path)

    train_df, test_df = chronological_split(df, test_size=TEST_SIZE)

    X_train = train_df[RAW_FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN].to_numpy()
    X_test = test_df[RAW_FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN].to_numpy()

    pipeline = build_pipeline(random_state=RANDOM_STATE)
    pipeline.fit(X_train, y_train)

    y_test_probs = pipeline.predict_proba(X_test)[:, 1]
    y_train_probs = pipeline.predict_proba(X_train)[:, 1]

    # Compare against an unweighted LogisticRegression baseline for justification
    unweighted_pipeline = build_pipeline(random_state=RANDOM_STATE)
    unweighted_pipeline.set_params(classifier__class_weight=None)
    unweighted_pipeline.fit(X_train, y_train)
    unweighted_probs = unweighted_pipeline.predict_proba(X_test)[:, 1]

    default_metrics = evaluate_at_threshold(y_test, y_test_probs, threshold=0.50)
    fixed_prec_metrics = recall_at_fixed_precision(
        y_test, y_test_probs, min_precision=FIXED_PRECISION_TARGET
    )

    precision_sweep = [
        recall_at_fixed_precision(y_test, y_test_probs, min_precision=p)
        for p in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90]
    ]

    unweighted_default = evaluate_at_threshold(y_test, unweighted_probs, threshold=0.50)

    roc_auc = round(float(roc_auc_score(y_test, y_test_probs)), 4)
    pr_auc = round(float(average_precision_score(y_test, y_test_probs)), 4)
    train_pr_auc = round(float(average_precision_score(y_train, y_train_probs)), 4)

    # Save complete preprocessing + model pipeline
    pipeline_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, pipeline_path)

    feature_engineer: FraudFeatureEngineer = pipeline.named_steps["feature_engineering"]
    feature_importances = extract_feature_importance(pipeline)

    # Select actual safe and risky test-set examples scored by the saved pipeline
    scored_test = test_df.copy()
    scored_test["fraud_probability"] = y_test_probs
    safe_candidates = scored_test[scored_test[TARGET_COLUMN] == 0]
    risky_candidates = scored_test[scored_test[TARGET_COLUMN] == 1]
    safe_row = safe_candidates.sort_values("fraud_probability", ascending=True).iloc[0]
    risky_row = risky_candidates.sort_values("fraud_probability", ascending=False).iloc[0]

    report: dict[str, Any] = {
        "project": "CreditGuard AI",
        "tagline": "Intelligent Credit Card Fraud Detection System",
        "dataset": {
            "total_transactions": int(len(df)),
            "total_fraud": int(df[TARGET_COLUMN].sum()),
            "overall_fraud_rate_pct": round(float(df[TARGET_COLUMN].mean() * 100), 2),
            "train_transactions": int(len(train_df)),
            "train_fraud": int(y_train.sum()),
            "train_fraud_rate_pct": round(float(y_train.mean() * 100), 2),
            "test_transactions": int(len(test_df)),
            "test_fraud": int(y_test.sum()),
            "test_fraud_rate_pct": round(float(y_test.mean() * 100), 2),
            "split_strategy": "Chronological 80/20 split (zero temporal or test-set leakage)",
        },
        "model": {
            "algorithm": "LogisticRegression(class_weight='balanced', max_iter=1000)",
            "roc_auc": roc_auc,
            "pr_auc_test": pr_auc,
            "pr_auc_train": train_pr_auc,
            "default_threshold_0_50": default_metrics,
            "fixed_precision_operating_point": fixed_prec_metrics,
            "recall_at_fixed_precision_table": precision_sweep,
            "unweighted_baseline_0_50": unweighted_default,
            "category_mean_amounts_train": {
                k: round(v, 2) for k, v in feature_engineer.category_mean_amount_.items()
            },
            "feature_coefficients": feature_importances,
        },
        "demo_predictions": {
            "safe_example": {
                "transaction_id": str(safe_row["transaction_id"]),
                "amount": float(safe_row["amount"]),
                "hour": int(safe_row["hour"]),
                "merchant_category": str(safe_row["merchant_category"]),
                "distance_from_home": float(safe_row["distance_from_home"]),
                "actual_fraud_flag": int(safe_row["fraud_flag"]),
                "predicted_fraud_probability": round(float(safe_row["fraud_probability"]), 4),
            },
            "risky_example": {
                "transaction_id": str(risky_row["transaction_id"]),
                "amount": float(risky_row["amount"]),
                "hour": int(risky_row["hour"]),
                "merchant_category": str(risky_row["merchant_category"]),
                "distance_from_home": float(risky_row["distance_from_home"]),
                "actual_fraud_flag": int(risky_row["fraud_flag"]),
                "predicted_fraud_probability": round(float(risky_row["fraud_probability"]), 4),
            },
        },
    }

    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    eval_report_path.parent.mkdir(parents=True, exist_ok=True)
    eval_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


if __name__ == "__main__":
    summary = train_and_evaluate()
    print(json.dumps(summary["model"]["fixed_precision_operating_point"], indent=2))
