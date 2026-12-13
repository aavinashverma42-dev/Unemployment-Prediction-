"""Data ingestion, cleaning, validation, and feature engineering pipeline.

Reads the raw CodeAlpha Task 2 unemployment dataset, audits and repairs
structural issues (leading whitespace, blank rows, date formats), validates
domain bounds, engineers macroeconomic and temporal features, and writes
both the cleaned CSV and a structured JSON data quality report.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Unemployment_in_India.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "unemployment_cleaned.csv"
QUALITY_REPORT_PATH = PROJECT_ROOT / "reports" / "data_quality_report.json"

COLUMN_RENAME_MAP = {
    "Region": "region",
    "Date": "date",
    "Frequency": "frequency",
    "Estimated Unemployment Rate (%)": "unemployment_rate",
    "Estimated Employed": "employed",
    "Estimated Labour Participation Rate (%)": "labour_participation_rate",
    "Area": "area",
}

MACRO_ZONE_MAP = {
    "Andhra Pradesh": "South",
    "Karnataka": "South",
    "Kerala": "South",
    "Puducherry": "South",
    "Tamil Nadu": "South",
    "Telangana": "South",
    "Delhi": "North",
    "Chandigarh": "North",
    "Haryana": "North",
    "Himachal Pradesh": "North",
    "Jammu & Kashmir": "North",
    "Punjab": "North",
    "Rajasthan": "North",
    "Uttar Pradesh": "North",
    "Uttarakhand": "North",
    "Bihar": "East",
    "Jharkhand": "East",
    "Odisha": "East",
    "West Bengal": "East",
    "Goa": "West",
    "Gujarat": "West",
    "Maharashtra": "West",
    "Chhattisgarh": "Central",
    "Madhya Pradesh": "Central",
    "Assam": "North-East",
    "Meghalaya": "North-East",
    "Sikkim": "North-East",
    "Tripura": "North-East",
}


def classify_covid_phase(date_val: pd.Timestamp) -> str:
    """Map observation date to Indian pandemic timeline phases."""
    if date_val <= pd.Timestamp("2020-02-29"):
        return "Pre-Covid (May 2019-Feb 2020)"
    if date_val <= pd.Timestamp("2020-03-31"):
        return "Onset (Mar 2020)"
    if date_val <= pd.Timestamp("2020-05-31"):
        return "Lockdown Shock (Apr-May 2020)"
    return "Unlock Recovery (Jun 2020)"


def load_raw_data(raw_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV without modifying values."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at {raw_path}")
    return pd.read_csv(raw_path, skip_blank_lines=False)


def clean_and_engineer(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw dataset, validate schema, and engineer analytical features."""
    raw_rows = int(len(df_raw))
    raw_columns = list(df_raw.columns)

    # Identify columns with leading/trailing whitespace
    whitespace_columns = [col for col in raw_columns if col != col.strip()]

    df = df_raw.copy()
    df.columns = [col.strip() for col in df.columns]

    # Count completely empty rows (e.g., ',,,,,,')
    all_null_mask = df.isna().all(axis=1)
    blank_rows_removed = int(all_null_mask.sum())
    df = df.loc[~all_null_mask].copy()

    # Trim string columns and detect dirty whitespace in categorical fields
    string_cols = ["Region", "Date", "Frequency", "Area"]
    whitespace_value_fixes = {}
    for col in string_cols:
        series_str = df[col].astype(str)
        changed = int((series_str != series_str.str.strip()).sum())
        whitespace_value_fixes[col] = changed
        df[col] = series_str.str.strip()

    df = df.rename(columns=COLUMN_RENAME_MAP)

    # Parse date and numeric columns safely
    df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y", errors="raise")
    for num_col in ["unemployment_rate", "employed", "labour_participation_rate"]:
        df[num_col] = pd.to_numeric(df[num_col], errors="raise")

    # Check missing values and duplicates after dropping blank rows
    missing_after_blank_drop = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    partial_null_rows = int(df.isna().any(axis=1).sum())
    if partial_null_rows > 0:
        df = df.dropna().copy()

    duplicate_key_rows = int(df.duplicated(subset=["region", "date", "area"]).sum())
    if duplicate_key_rows > 0:
        df = df.drop_duplicates(subset=["region", "date", "area"]).copy()

    # Validate domain bounds
    if not ((df["unemployment_rate"] >= 0) & (df["unemployment_rate"] <= 100)).all():
        raise ValueError("unemployment_rate out of [0, 100] bounds.")
    if not (
        (df["labour_participation_rate"] >= 0)
        & (df["labour_participation_rate"] <= 100)
    ).all():
        raise ValueError("labour_participation_rate out of [0, 100] bounds.")
    if not (df["employed"] >= 0).all():
        raise ValueError("employed contains negative values.")

    # Sort chronologically within region and area
    df = df.sort_values(["area", "region", "date"]).reset_index(drop=True)

    # Temporal and seasonal features
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["month_name"] = df["date"].dt.strftime("%b")
    df["quarter"] = df["date"].dt.quarter
    df["year_month"] = df["date"].dt.strftime("%Y-%m")
    min_date = df["date"].min()
    df["month_index"] = (
        (df["date"].dt.year - min_date.year) * 12
        + (df["date"].dt.month - min_date.month)
    )
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0)

    # Pandemic timeline indicators
    df["covid_phase"] = df["date"].apply(classify_covid_phase)
    df["is_covid_era"] = (df["date"] >= pd.Timestamp("2020-03-01")).astype(int)
    df["is_lockdown_shock"] = (df["date"] >= pd.Timestamp("2020-04-01")).astype(int)

    # Macroeconomic structural features (row-level, zero cross-row leakage)
    employment_share = np.clip(1.0 - df["unemployment_rate"] / 100.0, 1e-6, 1.0)
    df["estimated_labour_force"] = np.round(df["employed"] / employment_share, 2)
    df["estimated_unemployed"] = np.round(
        df["estimated_labour_force"] - df["employed"], 2
    )
    lpr_share = np.clip(df["labour_participation_rate"] / 100.0, 1e-6, 1.0)
    df["estimated_working_age_pop"] = np.round(
        df["estimated_labour_force"] / lpr_share, 2
    )
    df["log_employed"] = np.log1p(df["employed"])
    df["macro_zone"] = df["region"].map(MACRO_ZONE_MAP).fillna("Other")

    # Coverage audit per region/area
    expected_months = int(df["year_month"].nunique())
    panel_counts = (
        df.groupby(["region", "area"])["year_month"]
        .nunique()
        .reset_index(name="months_observed")
    )
    incomplete_panels = panel_counts[panel_counts["months_observed"] < expected_months]

    quality_report: dict[str, Any] = {
        "raw_row_count": raw_rows,
        "raw_columns": raw_columns,
        "whitespace_header_columns": whitespace_columns,
        "blank_rows_removed": blank_rows_removed,
        "partial_null_rows_removed": partial_null_rows,
        "duplicate_rows_removed": duplicate_key_rows,
        "whitespace_value_fixes": whitespace_value_fixes,
        "missing_values_post_clean": missing_after_blank_drop,
        "clean_row_count": int(len(df)),
        "clean_column_count": int(df.shape[1]),
        "date_range": {
            "start": df["date"].min().strftime("%Y-%m-%d"),
            "end": df["date"].max().strftime("%Y-%m-%d"),
            "unique_months": expected_months,
        },
        "regions_count": int(df["region"].nunique()),
        "areas": sorted(df["area"].unique().tolist()),
        "area_counts": {k: int(v) for k, v in df["area"].value_counts().items()},
        "covid_phase_counts": {
            k: int(v) for k, v in df["covid_phase"].value_counts().items()
        },
        "incomplete_region_area_panels": incomplete_panels.to_dict(orient="records"),
    }
    return df, quality_report


def run_data_pipeline(
    raw_path: Path = RAW_DATA_PATH,
    processed_path: Path = PROCESSED_DATA_PATH,
    report_path: Path = QUALITY_REPORT_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute end-to-end ingestion, cleaning, validation, and persistence."""
    df_raw = load_raw_data(raw_path)
    df_clean, report = clean_and_engineer(df_raw)

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    df_out = df_clean.copy()
    df_out["date"] = df_out["date"].dt.strftime("%Y-%m-%d")
    df_out.to_csv(processed_path, index=False)

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return df_clean, report


if __name__ == "__main__":
    cleaned_df, audit = run_data_pipeline()
    print(f"Cleaned rows: {len(cleaned_df)} | Columns: {cleaned_df.shape[1]}")
    print(f"Blank rows removed: {audit['blank_rows_removed']}")
    print(f"Date range: {audit['date_range']['start']} to {audit['date_range']['end']}")
    print(f"Saved cleaned dataset to: {PROCESSED_DATA_PATH}")
