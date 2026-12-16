"""Synthetic credit card transaction dataset generator for CreditGuard AI."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import (
    CATEGORY_PROFILES,
    DATASET_PATH,
    MERCHANT_CATEGORIES,
    N_TRANSACTIONS,
    RANDOM_STATE,
    TARGET_FRAUD_RATE,
)


def generate_transactions(
    n_transactions: int = N_TRANSACTIONS,
    target_fraud_rate: float = TARGET_FRAUD_RATE,
    seed: int = RANDOM_STATE,
    output_path: Path | None = DATASET_PATH,
) -> pd.DataFrame:
    """Generate a realistic synthetic dataset of credit card transactions.

    Generates ~10,000 chronologically ordered transactions with ~2% fraud:
    - Legitimate transactions (~98%) follow typical category spend, daytime/evening
      hours, and mostly local distances, with realistic occasional travel/high-spend outliers.
    - Fraudulent transactions (~2%) exhibit elevated amount ratios, greater distance from
      home, and higher late-night / high-risk merchant incidence, with realistic overlap.
    """
    rng = np.random.default_rng(seed)

    is_fraud = (rng.random(n_transactions) < target_fraud_rate).astype(int)
    n_fraud = int(is_fraud.sum())
    n_legit = n_transactions - n_fraud

    # Chronological timestamps across 30 days
    start_dt = datetime(2026, 1, 1, 0, 0, 0)
    day_offsets = np.sort(rng.integers(0, 30, size=n_transactions))
    minute_offsets = rng.integers(0, 60, size=n_transactions)
    second_offsets = rng.integers(0, 60, size=n_transactions)

    # Category sampling weights: legitimate vs fraudulent
    legit_cat_weights = np.array([0.23, 0.15, 0.19, 0.15, 0.08, 0.09, 0.06, 0.05])
    legit_cat_weights /= legit_cat_weights.sum()

    fraud_cat_weights = np.array([0.04, 0.03, 0.06, 0.12, 0.07, 0.24, 0.24, 0.20])
    fraud_cat_weights /= fraud_cat_weights.sum()

    categories = np.empty(n_transactions, dtype=object)
    categories[is_fraud == 0] = rng.choice(
        MERCHANT_CATEGORIES, size=n_legit, p=legit_cat_weights
    )
    categories[is_fraud == 1] = rng.choice(
        MERCHANT_CATEGORIES, size=n_fraud, p=fraud_cat_weights
    )

    # Hour-of-day distributions: legit peaks daytime/evening; fraud skewed late-night/early-AM
    legit_hour_probs = np.array([
        0.012, 0.008, 0.006, 0.005, 0.006, 0.012,
        0.025, 0.040, 0.055, 0.063, 0.066, 0.070,
        0.074, 0.072, 0.068, 0.065, 0.063, 0.064,
        0.068, 0.065, 0.056, 0.044, 0.033, 0.020,
    ])
    legit_hour_probs /= legit_hour_probs.sum()

    fraud_hour_probs = np.array([
        0.105, 0.115, 0.115, 0.105, 0.085, 0.055,
        0.025, 0.020, 0.018, 0.018, 0.018, 0.020,
        0.022, 0.020, 0.020, 0.022, 0.022, 0.024,
        0.025, 0.025, 0.025, 0.028, 0.032, 0.036,
    ])
    fraud_hour_probs /= fraud_hour_probs.sum()

    hours = np.empty(n_transactions, dtype=int)
    hours[is_fraud == 0] = rng.choice(np.arange(24), size=n_legit, p=legit_hour_probs)
    hours[is_fraud == 1] = rng.choice(np.arange(24), size=n_fraud, p=fraud_hour_probs)

    timestamps = [
        (
            start_dt
            + timedelta(
                days=int(d),
                hours=int(h),
                minutes=int(m),
                seconds=int(s),
            )
        ).strftime("%Y-%m-%d %H:%M:%S")
        for d, h, m, s in zip(day_offsets, hours, minute_offsets, second_offsets)
    ]

    # Sample transaction amounts per category
    amounts = np.empty(n_transactions, dtype=float)
    for cat, prof in CATEGORY_PROFILES.items():
        legit_mask = (categories == cat) & (is_fraud == 0)
        fraud_mask = (categories == cat) & (is_fraud == 1)

        if legit_mask.any():
            amounts[legit_mask] = rng.lognormal(
                mean=np.log(prof["median_amt"]),
                sigma=prof["sigma"],
                size=int(legit_mask.sum()),
            )
        if fraud_mask.any():
            # Fraudsters spend higher relative to category baseline, with realistic overlap
            fraud_multipliers = rng.lognormal(mean=np.log(3.6), sigma=0.65, size=int(fraud_mask.sum()))
            amounts[fraud_mask] = prof["median_amt"] * fraud_multipliers

    # Realistic occasional legitimate high-spend outliers (~1.5% of legit)
    legit_spike = (is_fraud == 0) & (rng.random(n_transactions) < 0.015)
    amounts[legit_spike] *= rng.uniform(2.5, 5.0, size=int(legit_spike.sum()))
    amounts = np.round(np.clip(amounts, 2.00, 12500.00), 2)

    # Distance from home (km)
    distances = np.empty(n_transactions, dtype=float)
    legit_dist = rng.exponential(scale=7.5, size=n_legit)
    legit_travel = (categories[is_fraud == 0] == "Travel & Lodging") | (rng.random(n_legit) < 0.03)
    legit_dist[legit_travel] += rng.exponential(scale=45.0, size=int(legit_travel.sum()))
    distances[is_fraud == 0] = legit_dist

    # Fraudulent distances: mostly anomalous/distant, with ~20% local card-skimming cases
    fraud_dist = rng.lognormal(mean=np.log(95.0), sigma=0.85, size=n_fraud)
    local_fraud = rng.random(n_fraud) < 0.18
    fraud_dist[local_fraud] = rng.exponential(scale=12.0, size=int(local_fraud.sum()))
    distances[is_fraud == 1] = fraud_dist
    distances = np.round(np.clip(distances, 0.1, 1500.0), 2)

    df = pd.DataFrame(
        {
            "transaction_id": [f"TXN-{i + 1:05d}" for i in range(n_transactions)],
            "timestamp": timestamps,
            "amount": amounts,
            "hour": hours,
            "merchant_category": categories,
            "distance_from_home": distances,
            "fraud_flag": is_fraud,
        }
    )

    df = df.sort_values("timestamp").reset_index(drop=True)
    df["transaction_id"] = [f"TXN-{i + 1:05d}" for i in range(len(df))]

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)

    return df


if __name__ == "__main__":
    generated = generate_transactions()
    fraud_count = int(generated["fraud_flag"].sum())
    print(
        f"Generated {len(generated):,} transactions | "
        f"Fraud cases: {fraud_count} ({fraud_count / len(generated) * 100:.2f}%)"
    )
