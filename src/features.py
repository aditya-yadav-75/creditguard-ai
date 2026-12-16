"""Leakage-free feature engineering transformer for CreditGuard AI."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ENGINEERED_NUMERIC_FEATURES = [
    "amount",
    "distance_from_home",
    "hour_of_day",
    "amount_ratio",
    "log_amount",
    "log_distance",
    "log_amount_ratio",
    "hour_sin",
    "hour_cos",
    "is_night_hour",
    "night_x_log_distance",
    "ratio_x_log_distance",
]

CATEGORICAL_FEATURES = ["merchant_category"]


class FraudFeatureEngineer(BaseEstimator, TransformerMixin):
    """Engineer hour-of-day and amount-ratio features without data leakage.

    During ``fit(X_train)``, this transformer learns per-category baseline
    transaction amounts (and a global fallback) strictly from the training data.
    During ``transform(X)``, it derives time-of-day encodings and the
    ``amount_ratio`` feature using only those training-learned baselines,
    ensuring zero test-set leakage and full train-serve consistency.
    """

    def __init__(self) -> None:
        self.category_mean_amount_: dict[str, float] = {}
        self.global_mean_amount_: float = 1.0

    def fit(self, X: pd.DataFrame, y=None) -> "FraudFeatureEngineer":
        df = self._coerce_dataframe(X)
        self.global_mean_amount_ = float(max(df["amount"].mean(), 1.0))
        grouped = df.groupby("merchant_category")["amount"].mean()
        self.category_mean_amount_ = {
            str(cat): float(max(val, 1.0)) for cat, val in grouped.items()
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self._coerce_dataframe(X).copy()

        # Hour-of-day extraction from explicit hour column or timestamp history
        if "hour" in df.columns and not df["hour"].isna().all():
            hour_of_day = pd.to_numeric(df["hour"], errors="coerce").fillna(12).astype(float) % 24.0
        elif "timestamp" in df.columns:
            parsed_ts = pd.to_datetime(df["timestamp"], errors="coerce")
            hour_of_day = parsed_ts.dt.hour.fillna(12).astype(float)
        else:
            hour_of_day = pd.Series(12.0, index=df.index)

        amount = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0).clip(lower=0.0)
        distance = (
            pd.to_numeric(df["distance_from_home"], errors="coerce")
            .fillna(0.0)
            .clip(lower=0.0)
        )
        categories = df["merchant_category"].astype(str)

        baseline_amounts = categories.map(self.category_mean_amount_).fillna(
            self.global_mean_amount_
        )
        amount_ratio = amount / baseline_amounts.clip(lower=1.0)

        log_amount = np.log1p(amount)
        log_distance = np.log1p(distance)
        log_amount_ratio = np.log1p(amount_ratio)

        radians = 2.0 * np.pi * hour_of_day / 24.0
        hour_sin = np.sin(radians)
        hour_cos = np.cos(radians)
        is_night_hour = ((hour_of_day >= 23.0) | (hour_of_day <= 5.0)).astype(float)

        result = pd.DataFrame(
            {
                "amount": amount,
                "distance_from_home": distance,
                "hour_of_day": hour_of_day,
                "amount_ratio": amount_ratio,
                "log_amount": log_amount,
                "log_distance": log_distance,
                "log_amount_ratio": log_amount_ratio,
                "hour_sin": hour_sin,
                "hour_cos": hour_cos,
                "is_night_hour": is_night_hour,
                "night_x_log_distance": is_night_hour * log_distance,
                "ratio_x_log_distance": log_amount_ratio * log_distance,
                "merchant_category": categories,
            },
            index=df.index,
        )
        return result

    @staticmethod
    def _coerce_dataframe(X: pd.DataFrame) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        raise TypeError("FraudFeatureEngineer expects a pandas DataFrame input.")
