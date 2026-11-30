"""Exploratory Data Analysis (EDA) script covering all 20 PDF questions and key investment insights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd


sns.set_theme(style="whitegrid", palette="viridis")


def _save_fig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_eda(df: pd.DataFrame, output_dir: Path) -> dict:
    """Compute answers to all 20 EDA questions and generate visual charts."""
    charts_dir = output_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    summary: dict = {}

    # 1-5: Price & Size Analysis
    summary["q1_price_distribution"] = df["Price_in_Lakhs"].describe().round(2).to_dict()
    summary["q2_size_distribution"] = df["Size_in_SqFt"].describe().round(2).to_dict()
    summary["q3_psf_by_property_type"] = (
        df.groupby("Property_Type")["Price_per_SqFt"].agg(["mean", "median", "count"]).round(2).to_dict("index")
    )
    summary["q4_size_price_correlation"] = round(float(df["Size_in_SqFt"].corr(df["Price_in_Lakhs"])), 4)

    q1_psf, q3_psf = df["Price_per_SqFt"].quantile([0.25, 0.75])
    iqr_psf = q3_psf - q1_psf
    psf_outliers = int(((df["Price_per_SqFt"] < q1_psf - 1.5 * iqr_psf) | (df["Price_per_SqFt"] > q3_psf + 1.5 * iqr_psf)).sum())

    q1_sz, q3_sz = df["Size_in_SqFt"].quantile([0.25, 0.75])
    iqr_sz = q3_sz - q1_sz
    sz_outliers = int(((df["Size_in_SqFt"] < q1_sz - 1.5 * iqr_sz) | (df["Size_in_SqFt"] > q3_sz + 1.5 * iqr_sz)).sum())
    summary["q5_outliers"] = {"price_per_sqft_outliers": psf_outliers, "size_sqft_outliers": sz_outliers}

    # Chart 1: Price & Size distributions
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(df["Price_in_Lakhs"], bins=40, kde=True, ax=axes[0], color="#1f77b4")
    axes[0].set_title("Q1: Distribution of Property Prices (Lakhs)")
    sns.histplot(df["Size_in_SqFt"], bins=40, kde=True, ax=axes[1], color="#2ca02c")
    axes[1].set_title("Q2: Distribution of Property Sizes (SqFt)")
    _save_fig(fig, charts_dir / "01_price_size_distributions.png")

    # Chart 2: Price per SqFt by Property Type & Size vs Price
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.boxplot(data=df, x="Property_Type", y="Price_per_SqFt", ax=axes[0])
    axes[0].set_title("Q3: Price per SqFt by Property Type")
    axes[0].tick_params(axis="x", rotation=20)
    sample_df = df.sample(min(1500, len(df)), random_state=42)
    sns.scatterplot(data=sample_df, x="Size_in_SqFt", y="Price_in_Lakhs", hue="Property_Type", alpha=0.55, ax=axes[1])
    axes[1].set_title(f"Q4: Size vs Price (r = {summary['q4_size_price_correlation']})")
    _save_fig(fig, charts_dir / "02_psf_by_type_and_size_vs_price.png")

    # 6-10: Location-based Analysis
    summary["q6_avg_psf_by_state"] = df.groupby("State")["Price_per_SqFt"].mean().round(2).sort_values(ascending=False).to_dict()
    summary["q7_avg_price_by_city"] = df.groupby("City")["Price_in_Lakhs"].mean().round(2).sort_values(ascending=False).to_dict()
    summary["q8_median_age_by_locality_top10"] = (
        df.groupby("Locality")["Age_of_Property"].median().round(1).sort_values(ascending=False).head(10).to_dict()
    )
    summary["q9_bhk_by_city"] = pd.crosstab(df["City"], df["BHK"]).to_dict()
    top5_localities = (
        df.groupby("Locality")["Price_per_SqFt"].mean().sort_values(ascending=False).head(5).round(2).to_dict()
    )
    summary["q10_top5_expensive_localities_psf"] = top5_localities

    # Chart 3: State & City Price Trends
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    state_psf = df.groupby("State")["Price_per_SqFt"].mean().sort_values()
    state_psf.plot(kind="barh", ax=axes[0], color="#4c72b0")
    axes[0].set_title("Q6: Average Price per SqFt by State")
    axes[0].set_xlabel("Avg Price per SqFt (INR)")

    city_price = df.groupby("City")["Price_in_Lakhs"].mean().sort_values()
    city_price.plot(kind="barh", ax=axes[1], color="#dd8452")
    axes[1].set_title("Q7: Average Property Price by City (Lakhs)")
    axes[1].set_xlabel("Avg Price (Lakhs)")
    _save_fig(fig, charts_dir / "03_location_state_city_prices.png")

    # Chart 4: Top 5 Expensive Localities & BHK distribution
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    pd.Series(top5_localities).sort_values().plot(kind="barh", ax=axes[0], color="#8172b3")
    axes[0].set_title("Q10: Top 5 Most Expensive Localities (Avg PSF)")
    bhk_ct = pd.crosstab(df["City"], df["BHK"])
    bhk_ct.plot(kind="bar", stacked=True, ax=axes[1], colormap="tab10")
    axes[1].set_title("Q9: BHK Distribution Across Cities")
    axes[1].tick_params(axis="x", rotation=30)
    _save_fig(fig, charts_dir / "04_top5_localities_and_bhk_city.png")

    # 11-15: Feature Relationship & Correlation
    num_cols = [
        "BHK",
        "Size_in_SqFt",
        "Price_in_Lakhs",
        "Price_per_SqFt",
        "Age_of_Property",
        "Nearby_Schools",
        "Nearby_Hospitals",
        "Parking_Space",
        "Infrastructure_Score",
        "Future_Price_5Y",
        "Good_Investment",
    ]
    corr_matrix = df[num_cols].corr().round(3)
    summary["q11_numeric_correlations_with_price_psf"] = corr_matrix["Price_per_SqFt"].to_dict()
    summary["q12_schools_psf_corr"] = round(float(df["Nearby_Schools"].corr(df["Price_per_SqFt"])), 4)
    summary["q13_hospitals_psf_corr"] = round(float(df["Nearby_Hospitals"].corr(df["Price_per_SqFt"])), 4)
    summary["q14_price_by_furnished"] = df.groupby("Furnished_Status")["Price_in_Lakhs"].mean().round(2).to_dict()
    summary["q15_psf_by_facing"] = df.groupby("Facing")["Price_per_SqFt"].mean().round(2).to_dict()

    # Chart 5: Correlation Heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Q11: Numeric Feature Correlation Heatmap")
    _save_fig(fig, charts_dir / "05_correlation_heatmap.png")

    # 16-20: Investment / Amenities / Ownership Analysis
    summary["q16_count_by_owner_type"] = df["Owner_Type"].value_counts().to_dict()
    summary["q17_count_by_availability"] = df["Availability_Status"].value_counts().to_dict()
    summary["q18_price_by_parking"] = df.groupby("Parking_Space")["Price_in_Lakhs"].mean().round(2).to_dict()
    summary["q19_psf_by_amenity_score"] = df.groupby("Amenity_Score")["Price_per_SqFt"].mean().round(2).to_dict()
    summary["q20_transport_vs_investment"] = (
        df.groupby("Public_Transport_Accessibility")
        .agg(
            avg_psf=("Price_per_SqFt", "mean"),
            good_investment_rate=("Good_Investment", "mean"),
            avg_5y_return_pct=("Projected_5Y_Return_Pct", "mean"),
        )
        .round(3)
        .to_dict("index")
    )

    # Chart 6: Infrastructure, Transport & Investment Potential
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.boxplot(data=df, x="Public_Transport_Accessibility", y="Projected_5Y_Return_Pct", ax=axes[0])
    axes[0].set_title("Q20: Public Transport vs Projected 5Y Return (%)")
    sns.boxplot(data=df, x="Good_Investment", y="Infrastructure_Score", ax=axes[1])
    axes[1].set_title("Infrastructure Score vs Good Investment (0=No, 1=Yes)")
    _save_fig(fig, charts_dir / "06_transport_and_infra_investment.png")

    # Save JSON summary and Markdown report
    (output_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# Exploratory Data Analysis (EDA) Report",
        "",
        f"Total cleaned records analyzed: **{len(df):,}**",
        "",
        "## 1–5: Price & Size Analysis",
        f"- **Q1 Mean / Median Price**: ₹{summary['q1_price_distribution']['mean']}L / ₹{summary['q1_price_distribution']['50%']}L",
        f"- **Q2 Mean / Median Size**: {summary['q2_size_distribution']['mean']} SqFt / {summary['q2_size_distribution']['50%']} SqFt",
        f"- **Q4 Size vs Price Correlation**: `{summary['q4_size_price_correlation']}`",
        f"- **Q5 Outliers (IQR)**: {psf_outliers} in Price/SqFt, {sz_outliers} in Size_in_SqFt",
        "",
        "## 6–10: Location-based Analysis",
        f"- **Q6 Top State by Avg PSF**: {next(iter(summary['q6_avg_psf_by_state'].items()))}",
        f"- **Q7 Top City by Avg Price**: {next(iter(summary['q7_avg_price_by_city'].items()))}",
        f"- **Q10 Top 5 Expensive Localities (PSF)**: {summary['q10_top5_expensive_localities_psf']}",
        "",
        "## 11–15: Feature Relationships",
        f"- **Q12 Nearby Schools vs PSF Corr**: `{summary['q12_schools_psf_corr']}`",
        f"- **Q13 Nearby Hospitals vs PSF Corr**: `{summary['q13_hospitals_psf_corr']}`",
        f"- **Q14 Avg Price by Furnished Status**: {summary['q14_price_by_furnished']}",
        "",
        "## 16–20: Investment, Amenities & Ownership",
        f"- **Q16 Owner Type Counts**: {summary['q16_count_by_owner_type']}",
        f"- **Q17 Availability Status Counts**: {summary['q17_count_by_availability']}",
        f"- **Q18 Avg Price by Parking Space**: {summary['q18_price_by_parking']}",
        f"- **Q20 Transport vs Investment**: {summary['q20_transport_vs_investment']}",
    ]
    (output_dir / "eda_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EDA on cleaned housing dataset")
    parser.add_argument("--input", type=Path, default=Path("data/cleaned_housing_prices.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    summary = run_eda(df, args.output_dir)
    print(f"EDA complete. Generated {len(list((args.output_dir / 'charts').glob('*.png')))} charts and eda_report.md.")
    print(f"Size vs Price correlation: {summary['q4_size_price_correlation']}")


if __name__ == "__main__":
    main()
