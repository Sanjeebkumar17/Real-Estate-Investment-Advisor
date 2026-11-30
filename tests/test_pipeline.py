"""Automated unit tests for data generation, preprocessing, analytics, and model inference."""

from __future__ import annotations

import unittest
from pathlib import Path
import joblib
import pandas as pd

from src.analytics import (
    add_geo_coordinates,
    calculate_financial_metrics,
    explain_prediction_local,
    generate_investment_pdf,
    score_batch_dataframe,
)
from src.data_generator import generate_dataset
from src.preprocessing import preprocess_data
from src.train import CATEGORICAL_FEATURES, NUMERIC_FEATURES


class TestRealEstatePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_df = generate_dataset(n_rows=120, seed=7)
        cls.clean_df = preprocess_data(cls.raw_df)
        cls.cls_model = joblib.load(Path("models/best_classifier.joblib"))
        cls.reg_model = joblib.load(Path("models/best_regressor.joblib"))

    def test_preprocessing_removes_duplicates_and_nulls(self) -> None:
        self.assertGreater(len(self.raw_df), len(self.clean_df))
        self.assertEqual(int(self.clean_df.isna().sum().sum()), 0)
        for col in ["Infrastructure_Score", "Price_to_City_Median_Ratio", "Future_Price_5Y", "Good_Investment"]:
            self.assertIn(col, self.clean_df.columns)
        self.assertTrue(set(self.clean_df["Good_Investment"].unique()).issubset({0, 1}))

    def test_financial_calculator(self) -> None:
        fin = calculate_financial_metrics(
            price_lakhs=100.0,
            predicted_5y_lakhs=160.0,
            down_payment_pct=20.0,
            annual_interest_pct=8.5,
            tenure_years=20,
            monthly_rent_inr=30000.0,
        )
        self.assertAlmostEqual(fin["down_payment_lakhs"], 20.0)
        self.assertAlmostEqual(fin["loan_amount_lakhs"], 80.0)
        self.assertGreater(fin["monthly_emi_inr"], 60000.0)
        self.assertAlmostEqual(fin["gross_rental_yield_pct"], 3.6, places=1)

    def test_geo_coordinates(self) -> None:
        geo = add_geo_coordinates(self.clean_df.head(20))
        self.assertIn("lat", geo.columns)
        self.assertIn("lon", geo.columns)
        self.assertTrue(geo["lat"].between(6.0, 38.0).all())
        self.assertTrue(geo["lon"].between(68.0, 98.0).all())

    def test_batch_scoring_and_explainability(self) -> None:
        scored = score_batch_dataframe(self.raw_df.head(15), self.cls_model, self.reg_model)
        self.assertIn("Predicted_Good_Investment", scored.columns)
        self.assertIn("Investment_Confidence_Pct", scored.columns)
        self.assertIn("Predicted_Future_Price_5Y", scored.columns)
        self.assertTrue(scored["Investment_Confidence_Pct"].between(0.0, 100.0).all())

        sample_row = self.clean_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].iloc[[0]]
        exp_df = explain_prediction_local(self.cls_model, self.reg_model, sample_row, self.clean_df)
        self.assertEqual(list(exp_df.columns), ["Factor", "Investment_Prob_Shift_Pct", "Price_5Y_Shift_Lakhs"])
        self.assertEqual(len(exp_df), 8)

    def test_pdf_export_bytes(self) -> None:
        sample_row = self.clean_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].iloc[[0]]
        exp_df = explain_prediction_local(self.cls_model, self.reg_model, sample_row, self.clean_df)
        fin = calculate_financial_metrics(100.0, 155.0)
        pdf_bytes = generate_investment_pdf(
            property_summary={
                "State": "Karnataka",
                "City": "Bengaluru",
                "Locality": "Whitefield",
                "Property_Type": "Apartment",
                "BHK": 3,
                "Size_in_SqFt": 1500,
                "Price_in_Lakhs": 100.0,
                "Year_Built": 2020,
            },
            prediction_summary={
                "verdict": "Good Investment",
                "confidence_pct": 92.5,
                "future_price_5y": 155.0,
                "gain_pct": 55.0,
                "cagr_pct": 9.16,
            },
            financial_summary=fin,
            local_explanation=exp_df,
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertGreater(len(pdf_bytes), 2000)


if __name__ == "__main__":
    unittest.main()
