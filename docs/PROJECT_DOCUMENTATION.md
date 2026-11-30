# Project Documentation: Real Estate Investment Advisor

## 1. Methodology

### 1.1 Data Preprocessing (`src/preprocessing.py`)
- **Deduplication**: Exact duplicate rows and duplicate `ID` records are removed (5,025 raw rows → 5,000 clean rows).
- **Missing Value Imputation**:
  - `Price_per_SqFt` is recomputed from `Price_in_Lakhs * 100000 / Size_in_SqFt` when missing.
  - Remaining numeric columns are imputed with column medians; categorical columns with mode.
- **Outlier Handling**: IQR-based capping (`factor = 2.5`) is applied to `Size_in_SqFt` and `Price_in_Lakhs`.
- **Feature Engineering**:
  - `Floor_Ratio = Floor_No / Total_Floors`
  - `School_Density_Score = Nearby_Schools / 10`
  - `Hospital_Density_Score = Nearby_Hospitals / 10`
  - `Transport_Score`, `Furnished_Score`, `Security_Score`, `Amenity_Score`, `Availability_Score`
  - `Infrastructure_Score`: Weighted composite of schools (30%), hospitals (25%), transport (25%), and security (20%).
  - `City_Median_PSF` & `Price_to_City_Median_Ratio` to capture relative under/over-valuation.
- **Target Construction**:
  - `Future_Price_5Y`: Compounded 5-year projection driven by city growth rate, infrastructure, amenities, transport accessibility, property age, and relative valuation.
  - `Good_Investment`: Binary label (1/0) combining valuation ratio, infrastructure score, transport, security, and projected 5-year appreciation.

### 1.2 Modeling & Experiment Tracking (`src/train.py`)
- **Preprocessing Pipeline**: `ColumnTransformer` with `StandardScaler` on 22 numeric features and `OneHotEncoder(handle_unknown="ignore")` on 9 categorical features.
- **Classification Candidates**: `LogisticRegression`, `RandomForestClassifier`, `XGBClassifier` (with `HistGradientBoostingClassifier` fallback when `xgboost` is unavailable).
- **Regression Candidates**: `RidgeRegression`, `RandomForestRegressor`, `XGBRegressor` (with `HistGradientBoostingRegressor` fallback when `xgboost` is unavailable).
- **Experiment Tracking**: Logged via `ExperimentTracker` to `mlruns/` (native MLflow when installed, plus structured `mlruns/runs_summary.json`).

## 2. Key Findings (From Cleaned Dataset)
- **Size vs. Price Correlation**: `0.7158` — property area is a strong primary driver of total price, while location and infrastructure drive `Price_per_SqFt`.
- **Classification Performance**: `HistGradientBoostingClassifier` achieved **97.1% Accuracy**, **0.9682 F1-Score**, and **0.9973 ROC-AUC** on the 20% held-out test set.
- **Regression Performance**: `HistGradientBoostingRegressor` achieved **RMSE = 6.54 Lakhs**, **MAE = 4.02 Lakhs**, and **R² = 0.9991** on the 20% held-out test set.

## 3. Business Use Cases
1. **Individual Investors**: Quickly evaluate whether a listing is undervalued and likely to beat market appreciation over a 5-year horizon.
2. **Homebuyers in Developing Areas**: Identify localities with strong school, hospital, and public transport infrastructure.
3. **Real Estate Platforms & Agencies**: Automate investment scoring and 5-year price forecasting across property inventories.
4. **Portfolio Filtering**: Filter properties by city, BHK, budget, and area while viewing location-wise heatmaps.
