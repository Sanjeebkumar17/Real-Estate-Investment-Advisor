"""Generate a realistic synthetic india_housing_prices.csv matching the PDF schema.

If data/india_housing_prices.csv already exists, this script leaves it intact
unless --force is passed.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

CURRENT_YEAR = 2026

LOCATION_CATALOG = {
    "Maharashtra": {
        "Mumbai": {
            "base_psf": 18500,
            "localities": ["Andheri West", "Bandra", "Powai", "Thane West", "Malad"],
        },
        "Pune": {
            "base_psf": 8200,
            "localities": ["Hinjewadi", "Kothrud", "Baner", "Wakad", "Viman Nagar"],
        },
    },
    "Karnataka": {
        "Bengaluru": {
            "base_psf": 9500,
            "localities": ["Whitefield", "Indiranagar", "Koramangala", "Electronic City", "HSR Layout"],
        },
        "Mysuru": {
            "base_psf": 4800,
            "localities": ["Vijayanagar", "Gokulam", "Saraswathipuram", "Hebbal", "Jayalakshmipuram"],
        },
    },
    "Delhi NCR": {
        "New Delhi": {
            "base_psf": 14500,
            "localities": ["Dwarka", "Saket", "Rohini", "Vasant Kunj", "Janakpuri"],
        },
        "Gurugram": {
            "base_psf": 10200,
            "localities": ["DLF Phase 3", "Sohna Road", "Golf Course Road", "Sector 56", "MG Road"],
        },
    },
    "Telangana": {
        "Hyderabad": {
            "base_psf": 7600,
            "localities": ["Gachibowli", "Madhapur", "Kondapur", "Banjara Hills", "Kukatpally"],
        },
    },
    "Tamil Nadu": {
        "Chennai": {
            "base_psf": 7400,
            "localities": ["OMR", "Adyar", "Velachery", "Anna Nagar", "Porur"],
        },
    },
    "Gujarat": {
        "Ahmedabad": {
            "base_psf": 5400,
            "localities": ["SG Highway", "Bopal", "Prahlad Nagar", "Satellite", "Gota"],
        },
    },
    "West Bengal": {
        "Kolkata": {
            "base_psf": 5900,
            "localities": ["Salt Lake", "New Town", "Ballygunge", "Rajarhat", "Tollygunge"],
        },
    },
}

PROPERTY_TYPES = ["Apartment", "Villa", "Independent House", "Penthouse", "Studio"]
FURNISHED_STATUSES = ["Unfurnished", "Semi-Furnished", "Fully Furnished"]
TRANSPORT_LEVELS = ["Low", "Medium", "High"]
SECURITY_OPTIONS = ["None", "Guard", "CCTV, Guard", "Gated, CCTV, Guard"]
AMENITIES_OPTIONS = [
    "None",
    "Gym",
    "Gym, Park",
    "Gym, Pool, Clubhouse",
    "Gym, Pool, Clubhouse, Park, Power Backup",
]
FACING_OPTIONS = ["North", "East", "North-East", "South", "West", "South-West"]
OWNER_TYPES = ["Individual", "Builder", "Agent"]
AVAILABILITY_STATUSES = ["Available", "Under Construction", "Sold"]


def generate_dataset(n_rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic dataset with realistic correlations, some missing values, and duplicates."""
    rng = np.random.default_rng(seed)

    states = list(LOCATION_CATALOG.keys())
    records: list[dict] = []

    for i in range(1, n_rows + 1):
        state = rng.choice(states, p=[0.22, 0.20, 0.18, 0.14, 0.11, 0.08, 0.07])
        cities = list(LOCATION_CATALOG[state].keys())
        city = rng.choice(cities)
        city_info = LOCATION_CATALOG[state][city]
        locality = rng.choice(city_info["localities"])
        loc_multiplier = 1.0 + (city_info["localities"].index(locality) - 2) * 0.08

        prop_type = rng.choice(PROPERTY_TYPES, p=[0.55, 0.15, 0.18, 0.05, 0.07])
        if prop_type == "Studio":
            bhk = 1
            size = int(rng.integers(380, 680))
        elif prop_type == "Apartment":
            bhk = int(rng.choice([1, 2, 3, 4], p=[0.15, 0.45, 0.30, 0.10]))
            size = int(bhk * rng.integers(480, 620) + rng.integers(100, 300))
        elif prop_type == "Penthouse":
            bhk = int(rng.choice([3, 4, 5], p=[0.30, 0.50, 0.20]))
            size = int(bhk * rng.integers(680, 880))
        else:
            bhk = int(rng.choice([2, 3, 4, 5], p=[0.15, 0.40, 0.32, 0.13]))
            size = int(bhk * rng.integers(600, 820))

        year_built = int(rng.integers(1995, CURRENT_YEAR + 1))
        age = CURRENT_YEAR - year_built

        furnished = rng.choice(FURNISHED_STATUSES, p=[0.35, 0.42, 0.23])
        total_floors = 1 if prop_type in ("Villa", "Independent House") else int(rng.integers(3, 32))
        floor_no = 0 if total_floors == 1 else int(rng.integers(0, total_floors + 1))

        nearby_schools = int(rng.integers(1, 11))
        nearby_hospitals = int(rng.integers(1, 9))
        transport = rng.choice(TRANSPORT_LEVELS, p=[0.22, 0.43, 0.35])
        parking = int(rng.choice([0, 1, 2, 3], p=[0.15, 0.50, 0.28, 0.07]))
        security = rng.choice(SECURITY_OPTIONS, p=[0.10, 0.22, 0.33, 0.35])
        amenities = rng.choice(AMENITIES_OPTIONS, p=[0.12, 0.18, 0.24, 0.28, 0.18])
        facing = rng.choice(FACING_OPTIONS, p=[0.24, 0.24, 0.18, 0.12, 0.12, 0.10])
        owner_type = rng.choice(OWNER_TYPES, p=[0.42, 0.36, 0.22])
        availability = rng.choice(AVAILABILITY_STATUSES, p=[0.52, 0.32, 0.16])

        # Realistic price per sqft model
        type_mult = {
            "Apartment": 1.00,
            "Villa": 1.25,
            "Independent House": 1.12,
            "Penthouse": 1.38,
            "Studio": 0.94,
        }[prop_type]
        furn_mult = {"Unfurnished": 0.95, "Semi-Furnished": 1.02, "Fully Furnished": 1.12}[furnished]
        trans_mult = {"Low": 0.93, "Medium": 1.00, "High": 1.10}[transport]
        sec_mult = {
            "None": 0.94,
            "Guard": 0.98,
            "CCTV, Guard": 1.03,
            "Gated, CCTV, Guard": 1.08,
        }[security]
        amen_mult = 1.0 + 0.025 * (0 if amenities == "None" else len(amenities.split(",")))
        age_mult = max(0.75, 1.04 - age * 0.008)
        infra_boost = 1.0 + 0.008 * nearby_schools + 0.009 * nearby_hospitals

        psf = (
            city_info["base_psf"]
            * loc_multiplier
            * type_mult
            * furn_mult
            * trans_mult
            * sec_mult
            * amen_mult
            * age_mult
            * infra_boost
            * rng.normal(1.0, 0.07)
        )
        psf = max(2200.0, round(float(psf), 2))
        price_lakhs = round((psf * size) / 100000.0, 2)

        records.append(
            {
                "ID": f"PROP_{i:05d}",
                "State": state,
                "City": city,
                "Locality": locality,
                "Property_Type": prop_type,
                "BHK": bhk,
                "Size_in_SqFt": size,
                "Price_in_Lakhs": price_lakhs,
                "Price_per_SqFt": psf,
                "Year_Built": year_built,
                "Furnished_Status": furnished,
                "Floor_No": floor_no,
                "Total_Floors": total_floors,
                "Age_of_Property": age,
                "Nearby_Schools": nearby_schools,
                "Nearby_Hospitals": nearby_hospitals,
                "Public_Transport_Accessibility": transport,
                "Parking_Space": parking,
                "Security": security,
                "Amenities": amenities,
                "Facing": facing,
                "Owner_Type": owner_type,
                "Availability_Status": availability,
            }
        )

    df = pd.DataFrame(records)

    # Inject ~1.5% realistic missing values in select columns so preprocessing is exercised
    for col in ["Furnished_Status", "Nearby_Schools", "Nearby_Hospitals", "Parking_Space", "Facing", "Price_per_SqFt"]:
        mask = rng.random(len(df)) < 0.015
        df.loc[mask, col] = np.nan

    # Inject a few duplicate rows
    dup_indices = rng.choice(df.index, size=25, replace=False)
    df = pd.concat([df, df.loc[dup_indices]], ignore_index=True)

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic india_housing_prices.csv")
    parser.add_argument("--output", type=Path, default=Path("data/india_housing_prices.csv"))
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and not args.force:
        print(f"Dataset already exists at {args.output}. Skipping generation (use --force to overwrite).")
        return

    df = generate_dataset(n_rows=args.rows)
    df.to_csv(args.output, index=False)
    print(f"Generated dataset with {len(df)} rows and {len(df.columns)} columns at {args.output}")


if __name__ == "__main__":
    main()
