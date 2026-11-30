"""Data preprocessing, feature engineering, and target construction for Real Estate Investment Advisor."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

CURRENT_YEAR = 2026

TRANSPORT_MAP = {"Low": 1, "Medium": 2, "High": 3}
FURNISHED_MAP = {"Unfurnished": 0, "Semi-Furnished": 1, "Semi": 1, "Fully Furnished": 2, "Fully": 2}
AVAILABILITY_MAP = {"Available": 2, "Under Construction": 1, "Sold": 0}

CITY_GROWTH_RATES = {
    "Mumbai": 0.085,
    "Pune": 0.095,
    "Bengaluru": 0.105,
    "Mysuru": 0.080,
    "New Delhi": 0.075,
    "Gurugram": 0.098,
    "Hyderabad": 0.102,
    "Chennai": 0.082,
    "Ahmedabad": 0.088,
    "Kolkata": 0.072,
}


def _score_security(val: object) -> int:
    if pd.isna(val):
        return 1
    text = str(val).lower()
    if "none" in text or not text.strip():
        return 0
    score = 0
    if "guard" in text:
        score += 1
    if "cctv" in text:
        score += 1
    if "gated" in text:
        score += 1
    return max(score, 1)


def _score_amenities(val: object) -> int:
    if pd.isna(val):
        return 0
    text = str(val).strip()
    if not text or text.lower() == "none":
        return 0
    return len([item.strip() for item in text.split(",") if item.strip()])


def _cap_outliers_iqr(series: pd.Series, factor: float = 2.5) -> pd.Series:
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return series
    lower = max(series.min(), q1 - factor * iqr)
    upper = q3 + factor * iqr
    return series.clip(lower=lower, upper=upper)


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw housing data, engineer domain features, and compute target variables."""
    df = df.copy()

    # 1. Remove exact duplicates and duplicate IDs
    df = df.drop_duplicates()
    if "ID" in df.columns:
        df = df.drop_duplicates(subset=["ID"], keep="first")

    # 2. Impute missing values
    numeric_cols = [
        "BHK",
        "Size_in_SqFt",
        "Price_in_Lakhs",
        "Price_per_SqFt",
        "Year_Built",
        "Floor_No",
        "Total_Floors",
        "Age_of_Property",
        "Nearby_Schools",
        "Nearby_Hospitals",
        "Parking_Space",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            if col == "Price_per_SqFt":
                missing_psf = df[col].isna() & df["Price_in_Lakhs"].notna() & df["Size_in_SqFt"].gt(0)
                df.loc[missing_psf, col] = (df.loc[missing_psf, "Price_in_Lakhs"] * 100000.0) / df.loc[
                    missing_psf, "Size_in_SqFt"
                ]
            df[col] = df[col].fillna(df[col].median())

    categorical_cols = [
        "State",
        "City",
        "Locality",
        "Property_Type",
        "Furnished_Status",
        "Public_Transport_Accessibility",
        "Security",
        "Amenities",
        "Facing",
        "Owner_Type",
        "Availability_Status",
    ]
    for col in categorical_cols:
        if col in df.columns:
            mode_val = df[col].mode(dropna=True)
            fill_val = mode_val.iloc[0] if not mode_val.empty else "Unknown"
            df[col] = df[col].fillna(fill_val).astype(str).str.strip()

    # 3. Recompute / normalize key numeric fields & cap extreme outliers
    df["Size_in_SqFt"] = _cap_outliers_iqr(df["Size_in_SqFt"]).round(0).astype(int)
    df["Price_in_Lakhs"] = _cap_outliers_iqr(df["Price_in_Lakhs"]).round(2)
    df["Price_per_SqFt"] = ((df["Price_in_Lakhs"] * 100000.0) / df["Size_in_SqFt"].clip(lower=100)).round(2)
    df["Age_of_Property"] = (CURRENT_YEAR - df["Year_Built"]).clip(lower=0)

    # 4. Feature engineering
    df["Floor_Ratio"] = (df["Floor_No"] / df["Total_Floors"].clip(lower=1)).clip(0.0, 1.0).round(3)
    df["School_Density_Score"] = (df["Nearby_Schools"] / 10.0).clip(0.0, 1.0).round(3)
    df["Hospital_Density_Score"] = (df["Nearby_Hospitals"] / 10.0).clip(0.0, 1.0).round(3)
    df["Transport_Score"] = df["Public_Transport_Accessibility"].map(TRANSPORT_MAP).fillna(2).astype(int)
    df["Furnished_Score"] = df["Furnished_Status"].map(FURNISHED_MAP).fillna(1).astype(int)
    df["Security_Score"] = df["Security"].apply(_score_security).astype(int)
    df["Amenity_Score"] = df["Amenities"].apply(_score_amenities).astype(int)
    df["Availability_Score"] = df["Availability_Status"].map(AVAILABILITY_MAP).fillna(1).astype(int)

    df["Infrastructure_Score"] = (
        0.30 * df["School_Density_Score"]
        + 0.25 * df["Hospital_Density_Score"]
        + 0.25 * (df["Transport_Score"] / 3.0)
        + 0.20 * (df["Security_Score"] / 3.0)
    ).round(4)

    city_median_psf = df.groupby("City")["Price_per_SqFt"].transform("median")
    df["City_Median_PSF"] = city_median_psf.round(2)
    df["Price_to_City_Median_Ratio"] = (df["Price_per_SqFt"] / city_median_psf.clip(lower=1)).round(4)

    # 5. Domain-driven target variables (if not already present in raw dataset)
    if "Future_Price_5Y" not in df.columns:
        base_growth = df["City"].map(CITY_GROWTH_RATES).fillna(0.085)
        annual_rate = (
            base_growth
            + 0.018 * df["Infrastructure_Score"]
            + 0.004 * df["Amenity_Score"].clip(upper=5)
            + 0.005 * (df["Transport_Score"] - 1)
            - 0.0012 * df["Age_of_Property"].clip(upper=30)
            + 0.010 * (1.0 - df["Price_to_City_Median_Ratio"].clip(0.6, 1.4))
        ).clip(lower=0.03, upper=0.18)
        df["Annual_Appreciation_Rate"] = annual_rate.round(4)
        df["Future_Price_5Y"] = (df["Price_in_Lakhs"] * ((1.0 + annual_rate) ** 5)).round(2)

    if "Good_Investment" not in df.columns:
        # Good investment: strong projected 5Y return (>= 50% cumulative) OR undervalued with solid infra
        projected_return_5y = (df["Future_Price_5Y"] - df["Price_in_Lakhs"]) / df["Price_in_Lakhs"].clip(lower=1)
        df["Projected_5Y_Return_Pct"] = (projected_return_5y * 100.0).round(2)
        rule_score = (
            (df["Price_to_City_Median_Ratio"] <= 1.00).astype(int)
            + (df["Infrastructure_Score"] >= 0.58).astype(int)
            + (df["Transport_Score"] >= 2).astype(int)
            + (df["Security_Score"] >= 2).astype(int)
            + (projected_return_5y >= 0.56).astype(int)
        )
        df["Good_Investment"] = (rule_score >= 4).astype(int)
    else:
        df["Projected_5Y_Return_Pct"] = (
            ((df["Future_Price_5Y"] - df["Price_in_Lakhs"]) / df["Price_in_Lakhs"].clip(lower=1)) * 100.0
        ).round(2)

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess india_housing_prices.csv")
    parser.add_argument("--input", type=Path, default=Path("data/india_housing_prices.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/cleaned_housing_prices.csv"))
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input dataset not found: {args.input}. Run src/data_generator.py first.")

    raw_df = pd.read_csv(args.input)
    cleaned_df = preprocess_data(raw_df)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(args.output, index=False)

    print(f"Preprocessed {len(raw_df)} raw rows -> {len(cleaned_df)} clean rows.")
    print(f"Good Investment distribution:\n{cleaned_df['Good_Investment'].value_counts().to_dict()}")
    print(f"Saved cleaned dataset to {args.output}")


if __name__ == "__main__":
    main()
