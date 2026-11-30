# Real Estate Investment Advisor: Predicting Property Profitability & Future Value

An end-to-end Machine Learning & Streamlit application that assists real estate investors and homebuyers by:
1. **Classifying** whether a property is a **"Good Investment"** (Classification with confidence score).
2. **Forecasting** the **estimated property price after 5 years** (Regression with projected return & CAGR).
3. **Exploring** location-wise market trends, heatmaps, and 20 structured EDA insights.
4. **Tracking** model experiments and metrics via **MLflow** (with automatic offline local-run fallback).

## Project Structure

```text
Real Estate Investment Advisor/
├── app.py                          # Interactive Streamlit dashboard
├── requirements.txt                # Python dependencies
├── README.md                       # Quickstart & overview
├── docs/
│   └── PROJECT_DOCUMENTATION.md    # Methodology, Findings, & Use Cases
├── data/
│   ├── india_housing_prices.csv    # Raw dataset (23 PDF schema columns)
│   └── cleaned_housing_prices.csv  # Cleaned & feature-engineered dataset
├── src/
│   ├── __init__.py
│   ├── data_generator.py           # Generates synthetic india_housing_prices.csv if absent
│   ├── preprocessing.py            # Cleaning, imputation, outlier capping, feature engineering
│   ├── eda.py                      # 20-question EDA + 6 saved visual charts
│   └── train.py                    # Classification & Regression training + MLflow tracking
├── models/
│   ├── best_classifier.joblib      # Best trained classification pipeline
│   ├── best_regressor.joblib       # Best trained regression pipeline
│   └── model_comparison.json       # Model metrics & feature importances
├── outputs/
│   ├── eda_report.md               # Summarized EDA findings
│   ├── eda_summary.json            # Structured answers to all 20 EDA questions
│   └── charts/                     # Saved PNG visualizations
└── mlruns/                         # MLflow / local experiment tracking logs
```

## Quickstart

```bash
# 1. (Optional) Install full dependencies including xgboost & mlflow
pip install -r requirements.txt

# 2. Generate dataset (skip if you already placed your own data/india_housing_prices.csv)
python src/data_generator.py

# 3. Preprocess & engineer features
python src/preprocessing.py

# 4. Run Exploratory Data Analysis (20 questions + charts)
python src/eda.py

# 5. Train models & log experiments
python src/train.py

# 6. Launch Streamlit dashboard
streamlit run app.py
```

> **Note on Dataset**: Because `india_housing_prices.csv` was not provided locally, `src/data_generator.py` generated a realistic 5,025-row sample dataset matching all 23 columns in the project specification. You can replace `data/india_housing_prices.csv` with your own CSV at any time and re-run steps 3–5.
