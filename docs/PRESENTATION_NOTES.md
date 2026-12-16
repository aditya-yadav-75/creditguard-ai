# CreditGuard AI — Presentation & Viva Demonstration Notes

**Project Name:** CreditGuard AI — *Intelligent Credit Card Fraud Detection System*  
**Case Study No. 135** | **Machine Learning Fundamentals (Module V – Supervised Learning: Classification | CO3)**  
**ITM Skills University | School of FutureTech**

---

## 1. Problem Framing (30-Second Pitch)
A card issuer processes thousands of transactions daily where less than 2% are fraudulent. Reviewing every transaction manually is impossible, and blocking legitimate transactions frustrates cardholders. **CreditGuard AI** scores each incoming transaction in real time using a leakage-free Scikit-Learn pipeline and triggers fraud alerts only when risk crosses a precision-calibrated threshold.

---

## 2. Key Technical Highlights
1. **Synthetic Dataset (`10,000` rows, `1.87%` fraud, `seed=42`):** Features `amount`, `hour`, `merchant_category`, `distance_from_home`, and `fraud_flag`.
2. **Zero-Leakage Feature Engineering:**
   - Chronological 80/20 split (`8,000` train / `2,000` test).
   - `FraudFeatureEngineer` learns category average spend (`category_mean_amount_`) **strictly from training data** to compute `amount_ratio`, plus cyclical `hour_sin`/`hour_cos` and `is_night_hour`.
3. **Class Imbalance Handling:**
   - `LogisticRegression(class_weight='balanced')` penalizes missed fraud cases inversely proportional to class frequency.
   - Threshold calibration via **Recall at Fixed Precision (≥ 80%)** converts raw model scores into an actionable alert queue (`86.21%` precision, `67.57%` recall, `0.20%` false positive rate).
4. **End-to-End Joblib Pipeline + Streamlit Deployment:**
   - Single `models/creditguard_pipeline.joblib` bundles feature engineering, scaling, one-hot encoding, and classification.
   - Interactive Streamlit UI uses `st.number_input` (amount, time, distance), `st.selectbox` (merchant category), and `st.success` / `st.error` for alert decisions.

---

## 3. Live Demo Walkthrough Script
1. Open the **Live Fraud Scorer** tab in CreditGuard AI.
2. Click **🟢 Load Safe Example** (`$5.36`, `13:00`, `Grocery`, `2.89 km`):
   - Model predicts `0.00%` fraud probability → **`st.success`: TRANSACTION SAFE — APPROVE**.
3. Click **🔴 Load Risky Example** (`$509.53`, `00:00`, `Entertainment`, `198.60 km`):
   - Model predicts `100.00%` fraud probability → **`st.error`: FRAUD ALERT TRIGGERED — FLAG FOR REVIEW**.
4. Switch to **Evaluation & Justification** to show Precision-Recall curve, Confusion Matrices, Why Accuracy Is Misleading, and Customer Impact of False Alerts.
