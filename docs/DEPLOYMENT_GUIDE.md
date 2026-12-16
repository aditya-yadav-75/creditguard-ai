# CreditGuard AI — Streamlit Community Cloud Deployment Guide

Deploy **CreditGuard AI** (*Intelligent Credit Card Fraud Detection System*) at zero cost using **GitHub** and **Streamlit Community Cloud**.

---

## 1. Prerequisites
- A free GitHub account (<https://github.com>)
- A free Streamlit Community Cloud account (<https://share.streamlit.io>) connected to your GitHub account

---

## 2. Repository Structure & Required Files
Ensure the repository root (`CreditGuard-AI/`) contains:

```text
CreditGuard-AI/
├── .streamlit/config.toml                   # Theme & headless server settings
├── .gitignore                               # Excludes .venv, __pycache__, .pytest_cache, secrets
├── app.py                                   # Streamlit Community Cloud entry point
├── requirements.txt                         # Linux/Cloud-compatible Python dependencies
├── assets/logos/                            # Custom creditguard SVG wordmarks & favicon
├── data/creditguard_transactions.csv        # 10,000 synthetic transactions (~0.60 MB)
├── docs/DEPLOYMENT_GUIDE.md                 # Deployment instructions
├── models/
│   ├── creditguard_pipeline.joblib          # Pre-trained Scikit-learn pipeline
│   └── model_metadata.json                  # Evaluation metrics & thresholds
├── notebooks/CreditGuard_AI_Case_Study_135.ipynb
├── reports/                                 # Evaluation JSON/Markdown, figures & demo evidence
├── src/                                     # ML pipeline, data generator, feature engineering & UI
├── tests/test_creditguard.py
└── README.md
```

- All file paths resolve relative to `ROOT_DIR` (`Path(__file__).resolve().parent`), ensuring full Linux compatibility with zero hardcoded local directories.
- Every file is well below GitHub's `50 MB` warning and `100 MB` hard limit (largest file is `data/creditguard_transactions.csv` at `~604 KB`).

---

## 3. GitHub Preparation
From inside `CreditGuard-AI/`:

```bash
# Verify clean status (.venv/, __pycache__/, .pytest_cache/ are ignored)
git status

# Stage and commit all project deliverables
git add .
git commit -m "Prepare CreditGuard AI for Streamlit Community Cloud deployment"

# Create a new empty repository named CreditGuard-AI on GitHub, then push:
git branch -M main
git remote add origin https://github.com/<your-username>/CreditGuard-AI.git
git push -u origin main
```

---

## 4. Streamlit Community Cloud Deployment Settings
1. Sign in to <https://share.streamlit.io> with your GitHub account.
2. Click **Create app** → **Deploy a public app from GitHub** (or **Yup, I have an app**).
3. Enter these exact deployment settings:
   - **Repository:** `<your-username>/CreditGuard-AI`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **Advanced settings → Python version:** **`3.12`** or **`3.13`** *(recommended on Streamlit Community Cloud Linux containers; local development used Python `3.14.0`, and `requirements.txt` supports `3.11+`)*
4. Leave **Secrets** blank (CreditGuard AI uses zero paid APIs or credentials).
5. Click **Deploy!**.

Streamlit Community Cloud installs `requirements.txt` automatically:
```text
pandas>=2.2.0,<4.0.0
numpy>=1.26.0,<3.0.0
scikit-learn>=1.10.0,<1.11.0
matplotlib>=3.8.0,<4.0.0
seaborn>=0.13.0,<1.0.0
joblib>=1.4.0,<2.0.0
streamlit>=1.68.0,<2.0.0
altair>=5.0.0,<7.0.0
pillow>=10.0.0
```

---

## 5. Updating the Deployed Application
Streamlit Community Cloud watches your `main` branch automatically:

```bash
git add .
git commit -m "Describe your update"
git push origin main
```

Any push to `main` triggers an automatic rebuild and redeploy within 1–2 minutes.

---

## 6. Troubleshooting
- **Joblib / Scikit-learn version mismatch on cold start:** `app.py` wraps `joblib.load()` in a defensive fallback—if unpickling fails across environments, `load_artifacts()` automatically retrains the deterministic (`seed=42`) pipeline and caches it in memory.
- **Dependency installation errors:** Verify **Python version** in Streamlit Cloud **Advanced settings** is set to `3.12` or `3.13` (not `3.8`/`3.9`), then click **Manage app → Reboot app**.
- **Stale cached data or artifacts:** In the deployed app menu (`⋮`), select **Clear cache** or reboot the app from the Streamlit Community Cloud dashboard.
- **Custom CSS styling looks unstyled:** Ensure `streamlit>=1.68.0` is installed from `requirements.txt` so React Aria DOM selectors match.
