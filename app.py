"""Streamlit Dashboard for Real Estate Investment Advisor."""

from __future__ import annotations

import json
from pathlib import Path
import altair as alt
import joblib
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

from src.analytics import (
    add_geo_coordinates,
    calculate_financial_metrics,
    explain_prediction_local,
    generate_investment_pdf,
    score_batch_dataframe,
)
from src.preprocessing import (
    AVAILABILITY_MAP,
    CURRENT_YEAR,
    FURNISHED_MAP,
    TRANSPORT_MAP,
    _score_amenities,
    _score_security,
)
from src.train import CATEGORICAL_FEATURES, NUMERIC_FEATURES

st.set_page_config(
    page_title="Real Estate Investment Advisor",
    page_icon="🏠",
    layout="wide",
)

DATA_PATH = Path("data/cleaned_housing_prices.csv")
MODELS_DIR = Path("models")
CHARTS_DIR = Path("outputs/charts")
MLRUNS_PATH = Path("mlruns/runs_summary.json")


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_models():
    cls_model = joblib.load(MODELS_DIR / "best_classifier.joblib")
    reg_model = joblib.load(MODELS_DIR / "best_regressor.joblib")
    comparison = json.loads((MODELS_DIR / "model_comparison.json").read_text(encoding="utf-8"))
    return cls_model, reg_model, comparison


def build_feature_row(
    df: pd.DataFrame,
    state: str,
    city: str,
    locality: str,
    property_type: str,
    bhk: int,
    size_sqft: int,
    price_lakhs: float,
    year_built: int,
    furnished_status: str,
    floor_no: int,
    total_floors: int,
    nearby_schools: int,
    nearby_hospitals: int,
    transport: str,
    parking: int,
    security: str,
    amenities: str,
    facing: str,
    owner_type: str,
    availability: str,
) -> pd.DataFrame:
    psf = (price_lakhs * 100000.0) / max(size_sqft, 100)
    age = max(0, CURRENT_YEAR - year_built)
    floor_ratio = min(1.0, max(0.0, floor_no / max(total_floors, 1)))
    school_score = min(1.0, max(0.0, nearby_schools / 10.0))
    hospital_score = min(1.0, max(0.0, nearby_hospitals / 10.0))
    transport_score = TRANSPORT_MAP.get(transport, 2)
    furnished_score = FURNISHED_MAP.get(furnished_status, 1)
    security_score = _score_security(security)
    amenity_score = _score_amenities(amenities)
    availability_score = AVAILABILITY_MAP.get(availability, 1)
    infra_score = (
        0.30 * school_score
        + 0.25 * hospital_score
        + 0.25 * (transport_score / 3.0)
        + 0.20 * (security_score / 3.0)
    )
    city_df = df[df["City"] == city]
    city_median_psf = float(city_df["Price_per_SqFt"].median()) if not city_df.empty else float(df["Price_per_SqFt"].median())
    price_ratio = psf / max(city_median_psf, 1.0)

    row = {
        "BHK": bhk,
        "Size_in_SqFt": size_sqft,
        "Price_in_Lakhs": price_lakhs,
        "Price_per_SqFt": psf,
        "Year_Built": year_built,
        "Floor_No": floor_no,
        "Total_Floors": total_floors,
        "Age_of_Property": age,
        "Nearby_Schools": nearby_schools,
        "Nearby_Hospitals": nearby_hospitals,
        "Parking_Space": parking,
        "Floor_Ratio": floor_ratio,
        "School_Density_Score": school_score,
        "Hospital_Density_Score": hospital_score,
        "Transport_Score": transport_score,
        "Furnished_Score": furnished_score,
        "Security_Score": security_score,
        "Amenity_Score": amenity_score,
        "Availability_Score": availability_score,
        "Infrastructure_Score": infra_score,
        "City_Median_PSF": city_median_psf,
        "Price_to_City_Median_Ratio": price_ratio,
        "State": state,
        "City": city,
        "Locality": locality,
        "Property_Type": property_type,
        "Furnished_Status": furnished_status,
        "Public_Transport_Accessibility": transport,
        "Facing": facing,
        "Owner_Type": owner_type,
        "Availability_Status": availability,
    }
    return pd.DataFrame([row])[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def main() -> None:
    st.title("🏠 Real Estate Investment Advisor")
    st.caption("AI Investment Classification, 5-Year Value Forecasting, Local Explainability, ROI & Batch Scoring")

    if not DATA_PATH.exists() or not (MODELS_DIR / "best_classifier.joblib").exists():
        st.error("Dataset or trained models not found. Please run `python src/data_generator.py`, `python src/preprocessing.py`, and `python src/train.py` first.")
        return

    df = load_data()
    cls_model, reg_model, comparison = load_models()

    if "saved_comparisons" not in st.session_state:
        st.session_state["saved_comparisons"] = []

    # Sidebar global filters
    st.sidebar.header("🔎 Property Filter Controls")
    selected_cities = st.sidebar.multiselect("City", sorted(df["City"].unique()), default=sorted(df["City"].unique()))
    selected_types = st.sidebar.multiselect("Property Type", sorted(df["Property_Type"].unique()), default=sorted(df["Property_Type"].unique()))
    bhk_range = st.sidebar.slider("BHK", int(df["BHK"].min()), int(df["BHK"].max()), (int(df["BHK"].min()), int(df["BHK"].max())))
    price_range = st.sidebar.slider(
        "Current Price (Lakhs)",
        float(df["Price_in_Lakhs"].min()),
        float(df["Price_in_Lakhs"].max()),
        (float(df["Price_in_Lakhs"].min()), float(df["Price_in_Lakhs"].max())),
    )
    size_range = st.sidebar.slider(
        "Area (SqFt)",
        int(df["Size_in_SqFt"].min()),
        int(df["Size_in_SqFt"].max()),
        (int(df["Size_in_SqFt"].min()), int(df["Size_in_SqFt"].max())),
    )

    filtered_df = df[
        df["City"].isin(selected_cities)
        & df["Property_Type"].isin(selected_types)
        & df["BHK"].between(bhk_range[0], bhk_range[1])
        & df["Price_in_Lakhs"].between(price_range[0], price_range[1])
        & df["Size_in_SqFt"].between(size_range[0], size_range[1])
    ]

    tab_predict, tab_compare, tab_explore, tab_insights, tab_batch, tab_models = st.tabs(
        [
            "🎯 Investment Predictor",
            f"⚖️ Compare ({len(st.session_state['saved_comparisons'])})",
            "🏘️ Filtered Properties",
            "📊 Market, Map & EDA",
            "📤 Batch Scoring",
            "🧪 Models & MLflow",
        ]
    )

    # --- TAB 1: Investment Predictor + Explainability + ROI/EMI + PDF Export ---
    with tab_predict:
        st.subheader("Enter Property & Financing Details")
        col1, col2, col3 = st.columns(3)

        with col1:
            state = st.selectbox("State", sorted(df["State"].unique()))
            cities_in_state = sorted(df[df["State"] == state]["City"].unique())
            city = st.selectbox("City", cities_in_state)
            locs_in_city = sorted(df[df["City"] == city]["Locality"].unique())
            locality = st.selectbox("Locality", locs_in_city)
            property_type = st.selectbox("Property Type", sorted(df["Property_Type"].unique()))
            bhk = st.number_input("BHK", min_value=1, max_value=10, value=3)
            size_sqft = st.number_input("Size (SqFt)", min_value=300, max_value=15000, value=1450, step=50)

        with col2:
            price_lakhs = st.number_input("Current Price (Lakhs)", min_value=5.0, max_value=5000.0, value=120.0, step=5.0)
            year_built = st.slider("Year Built", min_value=1980, max_value=CURRENT_YEAR, value=2020)
            furnished_status = st.selectbox("Furnished Status", sorted(df["Furnished_Status"].unique()))
            total_floors = st.number_input("Total Floors", min_value=1, max_value=60, value=12)
            floor_no = st.number_input("Floor No", min_value=0, max_value=int(total_floors), value=min(5, int(total_floors)))
            facing = st.selectbox("Facing", sorted(df["Facing"].unique()))

        with col3:
            nearby_schools = st.slider("Nearby Schools (Count/Rating)", 0, 10, 6)
            nearby_hospitals = st.slider("Nearby Hospitals", 0, 10, 5)
            transport = st.selectbox("Public Transport Accessibility", ["High", "Medium", "Low"])
            parking = st.selectbox("Parking Spaces", [0, 1, 2, 3], index=1)
            security = st.selectbox("Security", sorted(df["Security"].unique()))
            amenities = st.selectbox("Amenities", sorted(df["Amenities"].unique()))
            owner_type = st.selectbox("Owner Type", sorted(df["Owner_Type"].unique()))
            availability = st.selectbox("Availability Status", sorted(df["Availability_Status"].unique()))

        with st.expander("💰 Loan, EMI & Rental Yield Parameters", expanded=True):
            f1, f2, f3, f4 = st.columns(4)
            down_payment_pct = f1.slider("Down Payment (%)", 10, 80, 20)
            interest_rate_pct = f2.number_input("Loan Interest Rate (% p.a.)", min_value=5.0, max_value=15.0, value=8.5, step=0.25)
            tenure_years = f3.slider("Loan Tenure (Years)", 5, 30, 20)
            monthly_rent_inr = f4.number_input("Expected Monthly Rent (₹)", min_value=0, max_value=500000, value=32000, step=2000)

        if st.button("Predict Investment Potential & 5-Year Value", type="primary", use_container_width=True):
            input_df = build_feature_row(
                df, state, city, locality, property_type, bhk, size_sqft, price_lakhs, year_built,
                furnished_status, floor_no, total_floors, nearby_schools, nearby_hospitals,
                transport, parking, security, amenities, facing, owner_type, availability,
            )
            pred_cls = int(cls_model.predict(input_df)[0])
            pred_prob = float(cls_model.predict_proba(input_df)[0][1]) if hasattr(cls_model, "predict_proba") else float(pred_cls)
            pred_5y = float(reg_model.predict(input_df)[0])
            gain_lakhs = pred_5y - price_lakhs
            gain_pct = (gain_lakhs / max(price_lakhs, 1.0)) * 100.0
            cagr = ((max(pred_5y, 1.0) / max(price_lakhs, 1.0)) ** (1.0 / 5.0) - 1.0) * 100.0

            fin = calculate_financial_metrics(
                price_lakhs=price_lakhs,
                predicted_5y_lakhs=pred_5y,
                down_payment_pct=down_payment_pct,
                annual_interest_pct=interest_rate_pct,
                tenure_years=tenure_years,
                monthly_rent_inr=float(monthly_rent_inr),
            )
            local_exp = explain_prediction_local(cls_model, reg_model, input_df, df)

            st.session_state["last_prediction"] = {
                "property": {
                    "State": state,
                    "City": city,
                    "Locality": locality,
                    "Property_Type": property_type,
                    "BHK": bhk,
                    "Size_in_SqFt": size_sqft,
                    "Price_in_Lakhs": price_lakhs,
                    "Price_per_SqFt": round((price_lakhs * 100000.0) / max(size_sqft, 100), 2),
                    "Year_Built": year_built,
                    "Infrastructure_Score": round(float(input_df["Infrastructure_Score"].iloc[0]), 3),
                },
                "prediction": {
                    "verdict": "Good Investment" if pred_cls == 1 else "Caution / Hold",
                    "confidence_pct": round(pred_prob * 100.0, 1),
                    "future_price_5y": round(pred_5y, 2),
                    "gain_lakhs": round(gain_lakhs, 2),
                    "gain_pct": round(gain_pct, 1),
                    "cagr_pct": round(cagr, 2),
                },
                "financial": fin,
                "local_exp": local_exp,
            }

        if "last_prediction" in st.session_state:
            lp = st.session_state["last_prediction"]
            p = lp["property"]
            pr = lp["prediction"]
            fin = lp["financial"]
            local_exp = lp["local_exp"]

            st.divider()
            m1, m2, m3, m4 = st.columns(4)
            verdict_label = f"✅ {pr['verdict']}" if pr["verdict"] == "Good Investment" else f"⚠️ {pr['verdict']}"
            m1.metric("Investment Verdict", verdict_label)
            m2.metric("Model Confidence", f"{pr['confidence_pct']:.1f}%")
            m3.metric("Estimated Price (5 Years)", f"₹{pr['future_price_5y']:.2f} L", delta=f"+₹{pr['gain_lakhs']:.2f} L")
            m4.metric("Projected 5Y Return / CAGR", f"{pr['gain_pct']:.1f}%", delta=f"{pr['cagr_pct']:.2f}% / yr")

            st.markdown("#### 💰 ROI, EMI & Rental Yield Breakdown")
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Monthly EMI", f"₹{fin['monthly_emi_inr']:,.0f}", delta=f"Loan ₹{fin['loan_amount_lakhs']:.1f} L")
            r2.metric("Monthly Cash Flow", f"₹{fin['monthly_cash_flow_inr']:,.0f}", delta="Rent - EMI")
            r3.metric("Gross Rental Yield", f"{fin['gross_rental_yield_pct']:.2f}% / yr")
            r4.metric("5Y Net Wealth Gain (ROI)", f"₹{fin['net_wealth_gain_5y_lakhs']:.2f} L", delta=f"{fin['total_roi_on_equity_5y_pct']:.1f}% on equity")

            # Action buttons: Save to Compare & Download PDF Memo
            act1, act2 = st.columns(2)
            with act1:
                if st.button("➕ Save Property to Side-by-Side Comparison", use_container_width=True):
                    entry = {
                        "Label": f"{p['BHK']}BHK {p['Property_Type']} ({p['Locality']}, {p['City']})",
                        "Current Price (L)": p["Price_in_Lakhs"],
                        "Size (SqFt)": p["Size_in_SqFt"],
                        "Price/SqFt (₹)": p["Price_per_SqFt"],
                        "Infra Score": p["Infrastructure_Score"],
                        "Verdict": pr["verdict"],
                        "Confidence (%)": pr["confidence_pct"],
                        "5Y Forecast (L)": pr["future_price_5y"],
                        "5Y Return (%)": pr["gain_pct"],
                        "CAGR (%)": pr["cagr_pct"],
                        "Monthly EMI (₹)": fin["monthly_emi_inr"],
                        "Rental Yield (%)": fin["gross_rental_yield_pct"],
                    }
                    if len(st.session_state["saved_comparisons"]) >= 4:
                        st.warning("Comparison list is full (max 4). Clear one in the Compare tab first.")
                    else:
                        st.session_state["saved_comparisons"].append(entry)
                        st.success("Added to Compare tab!")

            with act2:
                pdf_bytes = generate_investment_pdf(p, pr, fin, local_exp)
                st.download_button(
                    label="📄 Download Investment Memo (PDF)",
                    data=pdf_bytes,
                    file_name=f"investment_memo_{p['City'].lower().replace(' ', '_')}_{p['BHK']}bhk.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )

            st.markdown("#### 🔍 Local Explainability: Why This Property Scored This Way")
            exp_c1, exp_c2 = st.columns([1.3, 1])
            with exp_c1:
                local_chart = (
                    alt.Chart(local_exp)
                    .mark_bar()
                    .encode(
                        x=alt.X("Investment_Prob_Shift_Pct:Q", title="Investment Probability Shift vs. Baseline (%)"),
                        y=alt.Y("Factor:N", sort="-x"),
                        color=alt.condition(
                            alt.datum.Investment_Prob_Shift_Pct >= 0,
                            alt.value("#2ca02c"),
                            alt.value("#d62728"),
                        ),
                        tooltip=["Factor", "Investment_Prob_Shift_Pct", "Price_5Y_Shift_Lakhs"],
                    )
                    .properties(height=300)
                )
                st.altair_chart(local_chart, use_container_width=True)
            with exp_c2:
                st.dataframe(local_exp, use_container_width=True, height=300)

            st.markdown("#### 🌐 Global Model Feature Importances")
            fi_col1, fi_col2 = st.columns(2)
            with fi_col1:
                cls_fi = pd.DataFrame(comparison.get("classifier_feature_importance", []))
                if not cls_fi.empty:
                    chart_cls = (
                        alt.Chart(cls_fi.head(10))
                        .mark_bar(color="#2ca02c")
                        .encode(x="importance:Q", y=alt.Y("feature:N", sort="-x"))
                        .properties(title="Classification Drivers (Good Investment)", height=280)
                    )
                    st.altair_chart(chart_cls, use_container_width=True)
            with fi_col2:
                reg_fi = pd.DataFrame(comparison.get("regressor_feature_importance", []))
                if not reg_fi.empty:
                    chart_reg = (
                        alt.Chart(reg_fi.head(10))
                        .mark_bar(color="#1f77b4")
                        .encode(x="importance:Q", y=alt.Y("feature:N", sort="-x"))
                        .properties(title="Regression Drivers (5-Year Price)", height=280)
                    )
                    st.altair_chart(chart_reg, use_container_width=True)

    # --- TAB 2: Side-by-Side Property Comparison ---
    with tab_compare:
        st.subheader("⚖️ Side-by-Side Property Comparison")
        saved = st.session_state["saved_comparisons"]
        if not saved:
            st.info("No properties saved yet. Use **'➕ Save Property to Side-by-Side Comparison'** in the Investment Predictor tab.")
        else:
            if st.button("🗑️ Clear Comparison List"):
                st.session_state["saved_comparisons"] = []
                st.rerun()

            comp_df = pd.DataFrame(saved).set_index("Label").T
            st.dataframe(comp_df, use_container_width=True)

            chart_df = pd.DataFrame(saved)
            c_left, c_right = st.columns(2)
            with c_left:
                bar_price = (
                    alt.Chart(chart_df)
                    .mark_bar()
                    .encode(
                        x=alt.X("Label:N", title="Property"),
                        y=alt.Y("5Y Forecast (L):Q", title="5-Year Forecast (Lakhs)"),
                        color="Verdict:N",
                        tooltip=["Label", "Current Price (L)", "5Y Forecast (L)", "5Y Return (%)"],
                    )
                    .properties(title="5-Year Projected Value Comparison", height=320)
                )
                st.altair_chart(bar_price, use_container_width=True)
            with c_right:
                bar_conf = (
                    alt.Chart(chart_df)
                    .mark_bar(color="#4c72b0")
                    .encode(
                        x=alt.X("Label:N", title="Property"),
                        y=alt.Y("Confidence (%):Q", title="Investment Confidence (%)"),
                        tooltip=["Label", "Confidence (%)", "Infra Score", "Rental Yield (%)"],
                    )
                    .properties(title="Investment Confidence Comparison", height=320)
                )
                st.altair_chart(bar_conf, use_container_width=True)

    # --- TAB 3: Filtered Properties ---
    with tab_explore:
        st.subheader(f"Filtered Properties ({len(filtered_df):,} matching listings)")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Avg Current Price", f"₹{filtered_df['Price_in_Lakhs'].mean():.2f} L" if len(filtered_df) else "N/A")
        k2.metric("Avg Price / SqFt", f"₹{filtered_df['Price_per_SqFt'].mean():,.0f}" if len(filtered_df) else "N/A")
        k3.metric("Avg 5Y Projected Price", f"₹{filtered_df['Future_Price_5Y'].mean():.2f} L" if len(filtered_df) else "N/A")
        k4.metric("Good Investment %", f"{filtered_df['Good_Investment'].mean() * 100:.1f}%" if len(filtered_df) else "N/A")

        display_cols = [
            "ID", "State", "City", "Locality", "Property_Type", "BHK", "Size_in_SqFt",
            "Price_in_Lakhs", "Price_per_SqFt", "Infrastructure_Score", "Future_Price_5Y",
            "Projected_5Y_Return_Pct", "Good_Investment",
        ]
        st.dataframe(filtered_df[display_cols].head(300), use_container_width=True)

    # --- TAB 4: Market, Interactive Map & EDA Insights ---
    with tab_insights:
        st.subheader("🗺️ Interactive Geo-Map of Investment Hotspots")
        if len(filtered_df) > 0:
            geo_df = add_geo_coordinates(filtered_df)
            loc_agg = (
                geo_df.groupby(["City", "Locality", "lat", "lon"], as_index=False)
                .agg(
                    Listings=("ID", "count"),
                    Avg_PSF=("Price_per_SqFt", "mean"),
                    Good_Invest_Pct=("Good_Investment", "mean"),
                    Avg_5Y_Return=("Projected_5Y_Return_Pct", "mean"),
                )
            )
            loc_agg["Good_Invest_Pct"] = (loc_agg["Good_Invest_Pct"] * 100.0).round(1)
            loc_agg["Avg_PSF"] = loc_agg["Avg_PSF"].round(0)
            loc_agg["Avg_5Y_Return"] = loc_agg["Avg_5Y_Return"].round(1)
            loc_agg["radius"] = np.clip(loc_agg["Listings"] * 120, 4000, 35000)
            loc_agg["color_r"] = (255 * (1.0 - loc_agg["Good_Invest_Pct"] / 100.0)).astype(int)
            loc_agg["color_g"] = (220 * (loc_agg["Good_Invest_Pct"] / 100.0)).astype(int)

            layer = pdk.Layer(
                "ScatterplotLayer",
                data=loc_agg,
                get_position="[lon, lat]",
                get_radius="radius",
                get_fill_color="[color_r, color_g, 80, 175]",
                pickable=True,
            )
            view_state = pdk.ViewState(latitude=20.5937, longitude=78.9629, zoom=4.2, pitch=0)
            st.pydeck_chart(
                pdk.Deck(
                    layers=[layer],
                    initial_view_state=view_state,
                    tooltip={"text": "{Locality}, {City}\nListings: {Listings}\nAvg PSF: ₹{Avg_PSF}\nGood Investment: {Good_Invest_Pct}%\nAvg 5Y Return: {Avg_5Y_Return}%"},
                )
            )

        st.divider()
        st.subheader("Location-wise Heatmaps & Market Trends")
        if len(filtered_df) > 0:
            c1, c2 = st.columns(2)
            with c1:
                city_summary = (
                    filtered_df.groupby("City", as_index=False)
                    .agg(Avg_PSF=("Price_per_SqFt", "mean"), Avg_5Y_Return=("Projected_5Y_Return_Pct", "mean"))
                )
                bar_city = (
                    alt.Chart(city_summary)
                    .mark_bar()
                    .encode(
                        x=alt.X("Avg_PSF:Q", title="Average Price per SqFt (INR)"),
                        y=alt.Y("City:N", sort="-x"),
                        color=alt.Color("Avg_5Y_Return:Q", scale=alt.Scale(scheme="viridis"), title="5Y Return %"),
                        tooltip=["City", "Avg_PSF", "Avg_5Y_Return"],
                    )
                    .properties(title="City-wise Avg Price/SqFt & 5-Year Return", height=350)
                )
                st.altair_chart(bar_city, use_container_width=True)

            with c2:
                heat_df = (
                    filtered_df.groupby(["City", "Property_Type"], as_index=False)["Price_per_SqFt"]
                    .mean()
                    .round(0)
                )
                heatmap = (
                    alt.Chart(heat_df)
                    .mark_rect()
                    .encode(
                        x="Property_Type:N",
                        y="City:N",
                        color=alt.Color("Price_per_SqFt:Q", scale=alt.Scale(scheme="orangered"), title="Avg PSF"),
                        tooltip=["City", "Property_Type", "Price_per_SqFt"],
                    )
                    .properties(title="Heatmap: City × Property Type (Avg Price/SqFt)", height=350)
                )
                st.altair_chart(heatmap, use_container_width=True)

        st.divider()
        st.subheader("Generated EDA Charts (20-Question Analysis)")
        chart_files = sorted(CHARTS_DIR.glob("*.png"))
        if chart_files:
            for i in range(0, len(chart_files), 2):
                cols = st.columns(2)
                for j, col in enumerate(cols):
                    if i + j < len(chart_files):
                        col.image(str(chart_files[i + j]), caption=chart_files[i + j].stem, use_container_width=True)
        else:
            st.info("Run `python src/eda.py` to generate static EDA charts.")

    # --- TAB 5: CSV Upload & Batch Scoring ---
    with tab_batch:
        st.subheader("📤 Batch Property Scoring (CSV Upload)")
        st.write("Upload a CSV file matching the `india_housing_prices.csv` schema to score multiple properties at once.")

        sample_raw = pd.read_csv("data/india_housing_prices.csv").head(25)
        st.download_button(
            "⬇️ Download Sample Input CSV (25 rows)",
            data=sample_raw.to_csv(index=False).encode("utf-8"),
            file_name="sample_properties_batch.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("Upload Property CSV", type=["csv"])
        if uploaded is not None:
            try:
                batch_raw = pd.read_csv(uploaded)
                scored_df = score_batch_dataframe(batch_raw, cls_model, reg_model)
                st.success(f"Scored {len(scored_df):,} properties successfully!")

                b1, b2, b3 = st.columns(3)
                b1.metric("Properties Scored", f"{len(scored_df):,}")
                b2.metric("Recommended (Good Investment)", f"{int(scored_df['Predicted_Good_Investment'].sum()):,}")
                b3.metric("Avg Predicted 5Y Return", f"{scored_df['Predicted_5Y_Return_Pct'].mean():.1f}%")

                preview_cols = [
                    c for c in [
                        "ID", "City", "Locality", "Property_Type", "BHK", "Size_in_SqFt",
                        "Price_in_Lakhs", "Predicted_Good_Investment", "Investment_Confidence_Pct",
                        "Predicted_Future_Price_5Y", "Predicted_5Y_Return_Pct",
                    ] if c in scored_df.columns
                ]
                st.dataframe(scored_df[preview_cols], use_container_width=True)
                st.download_button(
                    "⬇️ Download Scored CSV",
                    data=scored_df.to_csv(index=False).encode("utf-8"),
                    file_name="scored_housing_investments.csv",
                    mime="text/csv",
                    type="primary",
                )
            except Exception as exc:
                st.error(f"Could not score uploaded CSV: {exc}")

    # --- TAB 6: Models & MLflow ---
    with tab_models:
        st.subheader("Model Performance Comparison & MLflow Tracking")
        st.write(
            f"**Best Classifier:** `{comparison['best_classifier']}` | "
            f"**Best Regressor:** `{comparison['best_regressor']}` | "
            f"**XGBoost Active:** `{comparison['xgboost_available']}` | "
            f"**Native MLflow Active:** `{comparison['mlflow_available']}`"
        )

        col_cls, col_reg = st.columns(2)
        with col_cls:
            st.markdown("##### Classification Models (`Good_Investment`)")
            cls_df = pd.DataFrame(comparison["classification_models"]).T
            st.dataframe(cls_df, use_container_width=True)
        with col_reg:
            st.markdown("##### Regression Models (`Future_Price_5Y`)")
            reg_df = pd.DataFrame(comparison["regression_models"]).T
            st.dataframe(reg_df, use_container_width=True)

        if MLRUNS_PATH.exists():
            st.markdown("##### Logged Experiment Runs (`mlruns/runs_summary.json`)")
            runs_df = pd.json_normalize(json.loads(MLRUNS_PATH.read_text(encoding="utf-8")))
            st.dataframe(runs_df, use_container_width=True)


if __name__ == "__main__":
    main()
