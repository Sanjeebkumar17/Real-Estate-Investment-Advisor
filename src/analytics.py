"""Analytics helpers: local explainability, EMI/ROI calculator, geo-coordinates, batch scoring, and PDF export."""

from __future__ import annotations

import io
from typing import Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from src.preprocessing import preprocess_data
from src.train import CATEGORICAL_FEATURES, NUMERIC_FEATURES

CITY_COORDINATES: dict[str, tuple[float, float]] = {
    "Mumbai": (19.0760, 72.8777),
    "Pune": (18.5204, 73.8567),
    "Bengaluru": (12.9716, 77.5946),
    "Mysuru": (12.2958, 76.6394),
    "New Delhi": (28.6139, 77.2090),
    "Gurugram": (28.4595, 77.0266),
    "Hyderabad": (17.3850, 78.4867),
    "Chennai": (13.0827, 80.2707),
    "Ahmedabad": (23.0225, 72.5714),
    "Kolkata": (22.5726, 88.3639),
}


def compute_baseline_row(df: pd.DataFrame) -> pd.DataFrame:
    """Compute a single-row median/mode baseline across the dataset for local explainability."""
    baseline: dict[str, Any] = {}
    for col in NUMERIC_FEATURES:
        baseline[col] = float(df[col].median())
    for col in CATEGORICAL_FEATURES:
        mode_val = df[col].mode(dropna=True)
        baseline[col] = str(mode_val.iloc[0]) if not mode_val.empty else "Unknown"
    return pd.DataFrame([baseline])[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def explain_prediction_local(
    cls_model: Any,
    reg_model: Any,
    input_df: pd.DataFrame,
    reference_df: pd.DataFrame,
) -> pd.DataFrame:
    """Measure how each key property feature shifts probability and 5Y price vs. market baseline."""
    baseline = compute_baseline_row(reference_df)
    base_prob = float(cls_model.predict_proba(baseline)[0][1]) if hasattr(cls_model, "predict_proba") else float(cls_model.predict(baseline)[0])
    base_price = float(reg_model.predict(baseline)[0])

    feature_groups = [
        ("Location (State/City/Locality)", ["State", "City", "Locality", "City_Median_PSF"]),
        ("Price & Valuation Ratio", ["Price_in_Lakhs", "Price_per_SqFt", "Price_to_City_Median_Ratio"]),
        ("Size & Configuration (BHK/SqFt)", ["BHK", "Size_in_SqFt"]),
        ("Property Age & Year Built", ["Year_Built", "Age_of_Property"]),
        ("Infrastructure Score", ["Infrastructure_Score", "School_Density_Score", "Hospital_Density_Score", "Nearby_Schools", "Nearby_Hospitals"]),
        ("Public Transport Access", ["Public_Transport_Accessibility", "Transport_Score"]),
        ("Security & Amenities", ["Security_Score", "Amenity_Score", "Parking_Space"]),
        ("Furnishing & Property Type", ["Property_Type", "Furnished_Status", "Furnished_Score"]),
    ]

    rows = []
    for label, cols in feature_groups:
        perturbed = baseline.copy()
        for col in cols:
            if col in input_df.columns and col in perturbed.columns:
                perturbed[col] = input_df[col].iloc[0]
        prob = float(cls_model.predict_proba(perturbed)[0][1]) if hasattr(cls_model, "predict_proba") else float(cls_model.predict(perturbed)[0])
        price = float(reg_model.predict(perturbed)[0])
        rows.append(
            {
                "Factor": label,
                "Investment_Prob_Shift_Pct": round((prob - base_prob) * 100.0, 2),
                "Price_5Y_Shift_Lakhs": round(price - base_price, 2),
            }
        )

    exp_df = pd.DataFrame(rows)
    exp_df["Abs_Prob_Shift"] = exp_df["Investment_Prob_Shift_Pct"].abs()
    return exp_df.sort_values("Abs_Prob_Shift", ascending=False).drop(columns=["Abs_Prob_Shift"]).reset_index(drop=True)


def calculate_financial_metrics(
    price_lakhs: float,
    predicted_5y_lakhs: float,
    down_payment_pct: float = 20.0,
    annual_interest_pct: float = 8.5,
    tenure_years: int = 20,
    monthly_rent_inr: float = 30000.0,
) -> dict[str, float]:
    """Compute EMI, rental yield, 5-year cash flow, and total ROI."""
    price_inr = price_lakhs * 100000.0
    down_payment_inr = price_inr * (down_payment_pct / 100.0)
    loan_inr = max(0.0, price_inr - down_payment_inr)

    monthly_rate = (annual_interest_pct / 100.0) / 12.0
    n_months = max(1, tenure_years * 12)
    if loan_inr == 0:
        emi_inr = 0.0
    elif monthly_rate == 0:
        emi_inr = loan_inr / n_months
    else:
        factor = (1.0 + monthly_rate) ** n_months
        emi_inr = loan_inr * monthly_rate * factor / (factor - 1.0)

    annual_rent_inr = monthly_rent_inr * 12.0
    gross_rental_yield_pct = (annual_rent_inr / max(price_inr, 1.0)) * 100.0
    monthly_cash_flow_inr = monthly_rent_inr - emi_inr

    # 5-year wealth calculation
    total_emi_5y_inr = emi_inr * min(60, n_months)
    total_rent_5y_inr = monthly_rent_inr * 60.0
    appreciation_inr = (predicted_5y_lakhs - price_lakhs) * 100000.0

    # Remaining loan balance after 60 months
    if loan_inr == 0 or monthly_rate == 0:
        rem_balance_5y = max(0.0, loan_inr - total_emi_5y_inr)
    else:
        k = min(60, n_months)
        rem_balance_5y = loan_inr * (((1 + monthly_rate) ** n_months - (1 + monthly_rate) ** k) / ((1 + monthly_rate) ** n_months - 1))

    principal_paid_5y = loan_inr - rem_balance_5y
    interest_paid_5y = max(0.0, total_emi_5y_inr - principal_paid_5y)
    net_wealth_gain_lakhs = (appreciation_inr + total_rent_5y_inr - interest_paid_5y) / 100000.0
    cash_invested_lakhs = max(1.0, down_payment_inr / 100000.0)
    total_roi_5y_pct = (net_wealth_gain_lakhs / cash_invested_lakhs) * 100.0

    return {
        "loan_amount_lakhs": round(loan_inr / 100000.0, 2),
        "down_payment_lakhs": round(down_payment_inr / 100000.0, 2),
        "monthly_emi_inr": round(emi_inr, 0),
        "monthly_cash_flow_inr": round(monthly_cash_flow_inr, 0),
        "gross_rental_yield_pct": round(gross_rental_yield_pct, 2),
        "net_wealth_gain_5y_lakhs": round(net_wealth_gain_lakhs, 2),
        "total_roi_on_equity_5y_pct": round(total_roi_5y_pct, 1),
    }


def add_geo_coordinates(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Attach deterministic city/locality lat/lon coordinates for interactive map rendering."""
    geo_df = df.copy()
    rng = np.random.default_rng(seed)

    # Deterministic small offset per locality so localities in the same city don't overlap
    localities = sorted(geo_df["Locality"].astype(str).unique())
    loc_offsets = {
        loc: (float(rng.uniform(-0.045, 0.045)), float(rng.uniform(-0.045, 0.045)))
        for loc in localities
    }

    lats, lons = [], []
    for city, loc in zip(geo_df["City"].astype(str), geo_df["Locality"].astype(str)):
        base_lat, base_lon = CITY_COORDINATES.get(city, (20.5937, 78.9629))
        d_lat, d_lon = loc_offsets.get(loc, (0.0, 0.0))
        lats.append(round(base_lat + d_lat, 5))
        lons.append(round(base_lon + d_lon, 5))

    geo_df["lat"] = lats
    geo_df["lon"] = lons
    return geo_df


def score_batch_dataframe(raw_df: pd.DataFrame, cls_model: Any, reg_model: Any) -> pd.DataFrame:
    """Preprocess an uploaded CSV dataframe and append ML predictions."""
    processed = preprocess_data(raw_df)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = processed[feature_cols]

    preds_cls = cls_model.predict(X)
    probs_cls = cls_model.predict_proba(X)[:, 1] if hasattr(cls_model, "predict_proba") else preds_cls.astype(float)
    preds_reg = reg_model.predict(X)

    scored = processed.copy()
    scored["Predicted_Good_Investment"] = preds_cls.astype(int)
    scored["Investment_Confidence_Pct"] = np.round(probs_cls * 100.0, 2)
    scored["Predicted_Future_Price_5Y"] = np.round(preds_reg, 2)
    scored["Predicted_5Y_Return_Pct"] = np.round(
        ((scored["Predicted_Future_Price_5Y"] - scored["Price_in_Lakhs"]) / scored["Price_in_Lakhs"].clip(lower=1.0)) * 100.0,
        2,
    )
    return scored


def generate_investment_pdf(
    property_summary: dict[str, Any],
    prediction_summary: dict[str, Any],
    financial_summary: dict[str, Any],
    local_explanation: pd.DataFrame,
) -> bytes:
    """Render a clean 1-page PDF Investment Memo using matplotlib PdfPages."""
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        fig = plt.figure(figsize=(8.5, 11))
        fig.patch.set_facecolor("white")

        # Title & Header
        fig.text(0.07, 0.94, "REAL ESTATE INVESTMENT ADVISOR — INVESTMENT MEMO", fontsize=14, fontweight="bold", color="#1a365d")
        fig.text(
            0.07,
            0.915,
            f"{property_summary['Property_Type']} | {property_summary['BHK']} BHK | {property_summary['Locality']}, {property_summary['City']}, {property_summary['State']}",
            fontsize=10.5,
            color="#4a5568",
        )

        # Property & AI Prediction Summary Box
        summary_lines = [
            f"Current Price: Rs {property_summary['Price_in_Lakhs']:.2f} Lakhs   |   Size: {property_summary['Size_in_SqFt']} SqFt   |   Year Built: {property_summary['Year_Built']}",
            f"Investment Verdict: {prediction_summary['verdict']}   |   Model Confidence: {prediction_summary['confidence_pct']:.1f}%",
            f"Estimated 5-Year Price: Rs {prediction_summary['future_price_5y']:.2f} Lakhs   |   5Y Return: {prediction_summary['gain_pct']:.1f}% (CAGR: {prediction_summary['cagr_pct']:.2f}%)",
        ]
        fig.text(
            0.07,
            0.84,
            "\n".join(summary_lines),
            fontsize=9.5,
            bbox={"boxstyle": "round,pad=0.6", "facecolor": "#edf2f7", "edgecolor": "#cbd5e0"},
        )

        # Financial & ROI Box
        fin_lines = [
            f"Down Payment: Rs {financial_summary['down_payment_lakhs']:.2f} L   |   Loan Amount: Rs {financial_summary['loan_amount_lakhs']:.2f} L",
            f"Estimated Monthly EMI: Rs {financial_summary['monthly_emi_inr']:,.0f}   |   Monthly Cash Flow: Rs {financial_summary['monthly_cash_flow_inr']:,.0f}",
            f"Gross Rental Yield: {financial_summary['gross_rental_yield_pct']:.2f}%   |   5Y Net Wealth Gain: Rs {financial_summary['net_wealth_gain_5y_lakhs']:.2f} L (ROI: {financial_summary['total_roi_on_equity_5y_pct']:.1f}%)",
        ]
        fig.text(
            0.07,
            0.73,
            "\n".join(fin_lines),
            fontsize=9.5,
            bbox={"boxstyle": "round,pad=0.6", "facecolor": "#f0fff4", "edgecolor": "#9ae6b4"},
        )

        # Local Explainability Bar Chart
        ax = fig.add_axes([0.33, 0.25, 0.60, 0.40])
        exp_sorted = local_explanation.sort_values("Investment_Prob_Shift_Pct")
        colors = ["#38a169" if v >= 0 else "#e53e3e" for v in exp_sorted["Investment_Prob_Shift_Pct"]]
        ax.barh(exp_sorted["Factor"], exp_sorted["Investment_Prob_Shift_Pct"], color=colors)
        ax.axvline(0, color="#4a5568", linewidth=0.9)
        ax.set_title("Local Explainability: Factor Impact on Investment Score (%)", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Probability Shift vs. Market Baseline (%)")
        ax.tick_params(axis="y", labelsize=8.5)

        fig.text(0.07, 0.05, "Generated by Real Estate Investment Advisor (MLflow + Scikit-Learn / Streamlit)", fontsize=8, color="#718096")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    buf.seek(0)
    return buf.getvalue()
