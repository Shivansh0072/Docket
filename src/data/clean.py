from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw/nyc311_2024.parquet")
OUT = Path("data/processed/clean.parquet")

# Rough bounding box of New York City
LAT_MIN, LAT_MAX = 40.4, 41.0
LON_MIN, LON_MAX = -74.3, -73.6


def clean(df):
    n0 = len(df)
    print(f"Start: {n0:,} rows")

    # 1. Remove duplicate IDs
    df = df.drop_duplicates(subset="unique_key").copy()
    print(f"After removing duplicate IDs: {len(df):,}")

    # 2. Convert text to real dates and numbers
    df["created_date"] = pd.to_datetime(df["created_date"], errors="coerce")
    df["closed_date"] = pd.to_datetime(df["closed_date"], errors="coerce")
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")

    # 3. Rows without a created date are unusable
    df = df.dropna(subset=["created_date"])

    # 4. Resolution time in hours (only for rows with a close date)
    df["resolution_hours"] = (
        df["closed_date"] - df["created_date"]
    ).dt.total_seconds() / 3600

    # Negative times are bad timestamps: treat as missing
    bad = df["resolution_hours"] < 0
    print(f"Negative resolution times set to missing: {bad.sum():,}")
    df.loc[bad, "resolution_hours"] = np.nan

    # 5. Coordinates outside NYC are invalid: set to missing
    outside = ~(
        df["latitude"].between(LAT_MIN, LAT_MAX)
        & df["longitude"].between(LON_MIN, LON_MAX)
    )
    outside &= df["latitude"].notna()
    print(f"Coordinates outside NYC set to missing: {outside.sum():,}")
    df.loc[outside, ["latitude", "longitude"]] = np.nan

    # 6. Fill missing text fields with "Unknown"
    for col in ["descriptor", "location_type", "incident_zip"]:
        df[col] = df[col].fillna("Unknown")

    # 7. Tidy text columns
    for col in ["complaint_type", "descriptor", "location_type", "borough"]:
        df[col] = df[col].str.strip()

    # 8. Time features known when the complaint is created (no leakage)
    df["created_hour"] = df["created_date"].dt.hour
    df["created_dow"] = df["created_date"].dt.day_of_week
    df["created_month"] = df["created_date"].dt.month

    # 9. Flag rows that can be used for resolution-time training
    df["has_target"] = (df["status"] == "Closed") & df["resolution_hours"].notna()
    print(f"Rows usable for resolution-time model: {df['has_target'].sum():,}")

    return df.reset_index(drop=True)


if __name__ == "__main__":
    df = pd.read_parquet(RAW)
    out = clean(df)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False)
    print(f"Saved {len(out):,} rows to {OUT}")