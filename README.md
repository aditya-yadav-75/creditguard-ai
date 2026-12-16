# CreditGuard AI
### *Intelligent Credit Card Fraud Detection System*

**Case Study No. 135 – Machine Learning Fundamentals (Module V – Supervised Learning: Classification | CO3)**  
**ITM Skills University | School of FutureTech**

- **Live Public Application:** [https://creditguard-ai-135.streamlit.app/](https://creditguard-ai-135.streamlit.app/)
- **Source Repository (Private):** [https://github.com/aditya-yadav-75/creditguard-ai](https://github.com/aditya-yadav-75/creditguard-ai)

---

## 1. Project Introduction & Problem Statement
Card issuers process thousands of transactions daily in which fraudulent charges make up roughly 2% of total volume. Reviewing every transaction manually is infeasible, while blocking genuine purchases frustrates cardholders. **CreditGuard AI** is an end-to-end machine learning fraud alert classifier that scores each transaction in real time, calibrates decision thresholds via **Recall at Fixed Precision**, and surfaces actionable alerts through a Dark/Light-themed **Streamlit** application.

---

## 2. Case Study Objectives
1. Generate a deterministic synthetic dataset of `10,000` transactions (`~2%` fraud, fixed `seed=42`) with `amount`, `hour`, `merchant_category`, `distance_from_home`, and `fraud_flag`.
2. Perform data preprocessing and Exploratory Data Analysis (EDA) using Pandas, NumPy, Matplotlib, and Seaborn.
3. Engineer `hour_of_day` and `amount_ratio` features without data leakage using a chronological split and training-only baselines.
4. Train Scikit-Learn `LogisticRegression(class_weight='balanced')` inside an end-to-end `Pipeline`.
5. Evaluate with Precision, Recall, F1-Score, ROC-AUC, PR-AUC, Confusion Matrix, and **Recall at Fixed Precision (≥ 80%)**.
6. Persist the full preprocessing + classification pipeline using Joblib and deploy a multi-page Streamlit application ready for Streamlit Community Cloud.

---

## 3. Technology Stack
- **Language:** Python `3.14` (`3.11+` compatible)
- **Data & EDA:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `altair`
- **Machine Learning:** `scikit-learn`, `joblib`
- **Web Application:** `streamlit` (`1.68.0`)
- **Notebook & Testing:** `jupyter` / `nbformat` / `nbconvert`, `pytest`

---

## 4. Dataset & Leakage-Free Feature Engineering
- **File:** [data/creditguard_transactions.csv](data/creditguard_transactions.csv) (`10,000` rows, `187` frauds = `1.87%`, `0` missing values, `0` duplicates, sorted chronologically).
- **Split Strategy:** Chronological `80/20` split (`8,000` train with `150` fraud = `1.88%`; `2,000` held-out test with `37` fraud = `1.85%`).
- **Engineered Features (`src/features.py`):**
  - `FraudFeatureEngineer` learns `category_mean_amount_` strictly during `.fit(X_train)`—never inspecting `X_test` or target labels.
  - Derives `amount_ratio = amount / train_category_mean`, `hour_of_day`, cyclical `hour_sin` / `hour_cos`, `is_night_hour` (`23:00–05:59`), `log_amount`, `log_distance`, `log_amount_ratio`, and interaction features (`night_x_log_distance`, `ratio_x_log_distance`), followed by `StandardScaler` and `OneHotEncoder`.

---

## 5. Evaluation Results (Held-Out Test Set: 2,000 Transactions)

| Operating Configuration | Threshold | Accuracy | Precision | Recall | F1-Score | TP | FP | FN | TN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Unweighted Logistic Regression (`0.50`) | `0.5000` | 98.90% | 75.86% | 59.46% | 0.6667 | 22 | 7 | 15 | 1956 |
| Balanced LR (`class_weight='balanced'`, `0.50`) | `0.5000` | 96.00% | 30.97% | 94.59% | 0.4667 | 35 | 78 | 2 | 1885 |
| **CreditGuard AI (Fixed Precision ≥ 80%)** | **`0.9887`** | **99.20%** | **86.21%** | **67.57%** | **0.7576** | **25** | **4** | **12** | **1959** |

- **Test ROC-AUC:** `0.9934` | **Test PR-AUC:** `0.8181` (Train PR-AUC: `0.8179`)
- **Why Accuracy Is Misleading:** Predicting every transaction as legitimate yields `98.13%` accuracy with `0%` fraud recall.
- **Customer Impact of False Alerts:** Calibrating to `threshold = 0.9887` reduces false positives from `78` (`3.97%` FPR) down to `4` (`0.20%` FPR) while catching `67.57%` of fraud.

---

## 6. Project Structure

```text
CreditGuard-AI/
├── .streamlit/config.toml                   # Streamlit server & theme configuration
├── assets/logos/                            # Custom creditguard SVG wordmarks & PNG favicon
├── data/creditguard_transactions.csv        # 10,000 synthetic transactions (seed=42)
├── docs/                                    # Deployment guide & viva presentation notes
├── models/                                  # Saved Joblib pipeline & model_metadata.json
├── notebooks/CreditGuard_AI_Case_Study_135.ipynb # Executed end-to-end Jupyter Notebook
├── reports/                                 # Evaluation JSON/Markdown, EDA figures & demo evidence
├── src/                                     # Data generator, feature engineering, training & UI package
├── tests/test_creditguard.py                # Automated ML, leakage, logo & multi-theme UI tests
├── app.py                                   # CreditGuard AI Streamlit application
├── requirements.txt
└── README.md
```

---

## 7. Installation & Execution Commands

```bash
# 1. Navigate to project root
cd CreditGuard-AI

# 2. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install free dependencies
pip install -r requirements.txt

# 4. (Optional) Regenerate dataset, train pipeline & generate EDA figures
python -m src.data_generator
python -m src.train_pipeline
python -m src.eda

# 5. Run automated tests
pytest -v

# 6. Launch the Streamlit application
streamlit run app.py
```

---

## 8. Streamlit Application Usage
- **Dashboard:** Portfolio KPIs, 30-day transaction activity, category/hour risk charts, recent transactions, and flagged alerts.
- **Transaction Analyzer:** Enter `amount`, `hour`, `merchant_category`, and `distance_from_home` (or load Safe/Risky test examples) to inspect fraud probability, threshold comparison, `SAFE` / `FRAUD ALERT` decision, and risk drivers.
- **Transaction History:** Filter by merchant category, alert/label status, minimum risk, and Transaction ID; sort, paginate, inspect row details, score uploaded CSVs, or export filtered CSVs.
- **Fraud Analytics & Model Performance:** Interactive EDA breakdowns, dark/light confusion matrices, PR/ROC curves, classification reports, and fixed-precision sweeps.
- **Settings, Documentation & About Project:** Switch **Dark Mode / Light Mode**, adjust alert threshold policy with live test-set validation, inspect system diagnostics & dynamic runtime versions, and review Case Study 135 documentation.

---

## 9. Limitations & Ethical Disclaimer
- **Educational Prototype:** CreditGuard AI is an academic fraud-detection prototype built for Case Study No. 135; its alert decisions do not represent real-world bank authorization or card network rules.
- **Synthetic Data:** Transactions are synthetically generated (`seed=42`) to mirror card-issuer patterns (~2% fraud) rather than proprietary production cardholder logs.
- **Linear Decision Boundary:** `LogisticRegression` provides strong interpretability and calibration, though complex non-linear fraud rings in production portfolios typically benefit from ensemble or sequence models alongside cardholder velocity features.

---

## 10. Live Deployment (Streamlit Community Cloud)
CreditGuard AI is deployed on **Streamlit Community Cloud** with `app.py` as the entry point:
- **Public App URL:** [https://creditguard-ai-135.streamlit.app/](https://creditguard-ai-135.streamlit.app/)
- **Repository:** `aditya-yadav-75/creditguard-ai` (`Private`)
- **Branch:** `main`
- **Main file path:** `app.py`
- **Python runtime (Cloud):** `3.12` (`Python 3.12.16`, local dev `Python 3.14.0`)
- **Dependencies:** Installed automatically from [requirements.txt](requirements.txt) (`streamlit>=1.68.0`, `scikit-learn>=1.10.0,<1.11.0`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `altair`, `joblib`, `pillow`).

See [docs/DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md) for GitHub setup, exact deployment steps, troubleshooting, and redeploying updates.
