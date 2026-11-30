# Exploratory Data Analysis (EDA) Report

Total cleaned records analyzed: **5,000**

## 1–5: Price & Size Analysis
- **Q1 Mean / Median Price**: ₹204.89L / ₹163.2L
- **Q2 Mean / Median Size**: 1808.78 SqFt / 1753.0 SqFt
- **Q4 Size vs Price Correlation**: `0.7158`
- **Q5 Outliers (IQR)**: 253 in Price/SqFt, 78 in Size_in_SqFt

## 6–10: Location-based Analysis
- **Q6 Top State by Avg PSF**: ('Maharashtra', 15393.26)
- **Q7 Top City by Avg Price**: ('Mumbai', 387.16)
- **Q10 Top 5 Expensive Localities (PSF)**: {'Malad': 24515.91, 'Thane West': 22266.26, 'Powai': 21644.41, 'Bandra': 19623.75, 'Janakpuri': 18931.85}

## 11–15: Feature Relationships
- **Q12 Nearby Schools vs PSF Corr**: `0.0408`
- **Q13 Nearby Hospitals vs PSF Corr**: `0.006`
- **Q14 Avg Price by Furnished Status**: {'Fully Furnished': 221.1, 'Semi-Furnished': 206.34, 'Unfurnished': 192.02}

## 16–20: Investment, Amenities & Ownership
- **Q16 Owner Type Counts**: {'Individual': 2140, 'Builder': 1809, 'Agent': 1051}
- **Q17 Availability Status Counts**: {'Available': 2612, 'Under Construction': 1632, 'Sold': 756}
- **Q18 Avg Price by Parking Space**: {0.0: 198.38, 1.0: 205.87, 2.0: 209.81, 3.0: 191.32}
- **Q20 Transport vs Investment**: {'High': {'avg_psf': 11918.703, 'good_investment_rate': 0.619, 'avg_5y_return_pct': 63.911}, 'Low': {'avg_psf': 10087.063, 'good_investment_rate': 0.075, 'avg_5y_return_pct': 55.842}, 'Medium': {'avg_psf': 10781.16, 'good_investment_rate': 0.521, 'avg_5y_return_pct': 59.828}}