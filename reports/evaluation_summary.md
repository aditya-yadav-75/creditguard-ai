# CreditGuard AI — Model Evaluation & Case Study Report

**Official Project Name:** CreditGuard AI  
**Tagline:** Intelligent Credit Card Fraud Detection System  
**Case Study:** Case Study No. 135 – Machine Learning Fundamentals (Module V – Supervised Learning: Classification | CO3)  
**Institution:** ITM Skills University | School of FutureTech  

---

## 1. Dataset & Chronological Split (Zero Data Leakage)

- **Source:** Synthetic transaction dataset (`data/creditguard_transactions.csv`) generated deterministically with `RANDOM_STATE = 42`.
- **Total Volume:** `10,000` transactions (`187` fraudulent = `1.87%`, `9,813` legitimate = `98.13%`).
- **Split Strategy:** Chronological 80/20 split sorted by `timestamp`:
  - **Training Set:** `8,000` transactions (`150` fraud = `1.88%`)
  - **Held-Out Test Set:** `2,000` transactions (`37` fraud = `1.85%`)
- **Leakage Prevention:** `FraudFeatureEngineer` computes per-category baseline transaction amounts (`category_mean_amount_`) **exclusively during `.fit(X_train)`**. Test transactions and single-transaction inference inputs are scaled against those training-set baselines without ever touching test-set statistics or target labels.

---

## 2. Engineered Features (Training-Only Baselines)

| Engineered Feature | Formula / Description | Purpose |
| :--- | :--- | :--- |
| `hour_of_day` | Hour extracted from transaction `hour` / `timestamp` (0–23) | Captures temporal fraud risk windows |
| `hour_sin`, `hour_cos` | Cyclical encoding (`sin(2π·hour/24)`, `cos(2π·hour/24)`) | Preserves circular continuity between 23:00 and 00:00 |
| `is_night_hour` | Binary indicator for `23:00–05:59` | Flags elevated late-night fraud risk |
| `amount_ratio` | `amount / train_category_mean_amount[merchant_category]` | Normalizes spend against category baseline |
| `log_amount`, `log_distance`, `log_amount_ratio` | `log(1 + x)` transforms | Compresses heavy-tailed monetary and spatial distributions |
| `night_x_log_distance`, `ratio_x_log_distance` | Interaction terms | Captures combined temporal/monetary + spatial anomalies |

---

## 3. Held-Out Test Set Evaluation Results

**Model Pipeline:** `FraudFeatureEngineer` → `ColumnTransformer(StandardScaler, OneHotEncoder)` → `LogisticRegression(class_weight='balanced', max_iter=1000)`  
**Test ROC-AUC:** `0.9934` | **Test PR-AUC:** `0.8181` (Train PR-AUC: `0.8179`)

| Configuration | Threshold | Accuracy | Precision | Recall | F1-Score | TN | FP | FN | TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Unweighted Logistic Regression (`class_weight=None`) | `0.5000` | 98.90% | 75.86% | 59.46% | 0.6667 | 1956 | 7 | 15 | 22 |
| Balanced Logistic Regression (`class_weight='balanced'`) | `0.5000` | 96.00% | 30.97% | 94.59% | 0.4667 | 1885 | 78 | 2 | 35 |
| **CreditGuard AI Operating Point (Precision ≥ 80%)** | **`0.9887`** | **99.20%** | **86.21%** | **67.57%** | **0.7576** | **1959** | **4** | **12** | **25** |

### Recall at Fixed Precision Sweep

| Target Precision | Achieved Precision | Recall | F1-Score | Threshold | TP | FP | FN |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 50% | 51.56% | 89.19% | 0.6535 | 0.8227 | 33 | 31 | 4 |
| 60% | 66.67% | 81.08% | 0.7317 | 0.9498 | 30 | 15 | 7 |
| 70% | 70.00% | 75.68% | 0.7273 | 0.9681 | 28 | 12 | 9 |
| 75% | 76.47% | 70.27% | 0.7324 | 0.9843 | 26 | 8 | 11 |
| **80%** | **86.21%** | **67.57%** | **0.7576** | **0.9887** | **25** | **4** | **12** |
| 85% | 86.21% | 67.57% | 0.7576 | 0.9887 | 25 | 4 | 12 |
| 90% | 90.00% | 48.65% | 0.6316 | 0.9985 | 18 | 2 | 19 |

---

## 4. Case Study 135 Conceptual Justifications

### Why Accuracy Is Misleading Here
With only `1.87%` fraudulent transactions, a trivial classifier that labels **every** transaction as Legitimate (`0`) achieves **`98.13%` accuracy** while detecting **`0%` of fraud**. Accuracy is dominated by the majority class and masks missed fraud losses. Card issuers must evaluate **Precision, Recall, F1-Score, PR-AUC, and Recall at Fixed Precision** to measure real fraud capture versus analyst workload.

### Customer Impact of False Alerts (False Positives)
A false positive occurs when a genuine customer purchase triggers a fraud decline or lock. High false-alert rates cause checkout embarrassment, stranded travelers, customer service escalation, and permanent "top-of-wallet" churn. Notice that `class_weight='balanced'` at a naive `0.50` threshold generates `78` false positives (`3.97%` FPR) on `1,963` legitimate test transactions. By calibrating the alert threshold to **`0.9887` (Fixed Precision ≥ 80%)**, CreditGuard AI reduces false alerts to just **`4` cases (`0.20%` FPR)** while capturing **`67.57%`** of fraud—outperforming the unweighted baseline on both precision (`86.21%` vs `75.86%`) and recall (`67.57%` vs `59.46%`).

---

## 5. Verified Demonstration Predictions (Saved Joblib Pipeline)

| Scenario | Transaction ID | Amount | Hour | Merchant Category | Distance | Actual Label | Predicted Prob | Decision (@ 0.9887) |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **Safe Transaction** | `TXN-08133` | `$5.36` | `13:00` | `Grocery` | `2.89 km` | `0` (Legit) | `0.00%` | **SAFE (`st.success`)** |
| **Risky Transaction** | `TXN-09656` | `$509.53` | `00:00` | `Entertainment` | `198.60 km` | `1` (Fraud) | `100.00%` | **ALERT (`st.error`)** |
