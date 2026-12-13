"""Automated test suite for data pipeline, EDA outputs, and ML models."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from src.data_pipeline import (
    PROCESSED_DATA_PATH,
    QUALITY_REPORT_PATH,
    RAW_DATA_PATH,
    run_data_pipeline,
)
from src.train_models import (
    FEATURE_COLUMNS,
    METRICS_PATH,
    MODEL_PATH,
    TARGET_COLUMN,
    predict_single_entry,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_raw_and_cleaned_data_integrity() -> None:
    assert RAW_DATA_PATH.exists(), "Raw CSV dataset is missing."
    df_clean, audit = run_data_pipeline()

    assert audit["blank_rows_removed"] == 28
    assert audit["clean_row_count"] == 740
    assert len(df_clean) == 740
    assert df_clean.isna().sum().sum() == 0
    assert df_clean.duplicated(subset=["region", "date", "area"]).sum() == 0
    assert set(df_clean["area"].unique()) == {"Rural", "Urban"}
    assert (df_clean["unemployment_rate"] >= 0).all()
    assert (df_clean["unemployment_rate"] <= 100).all()
    assert (df_clean["labour_participation_rate"] >= 0).all()
    assert (df_clean["labour_participation_rate"] <= 100).all()
    assert PROCESSED_DATA_PATH.exists()
    assert QUALITY_REPORT_PATH.exists()


def test_no_target_leakage_in_features() -> None:
    leaky_cols = {
        TARGET_COLUMN,
        "estimated_labour_force",
        "estimated_unemployed",
        "estimated_working_age_pop",
    }
    assert leaky_cols.isdisjoint(set(FEATURE_COLUMNS)), (
        "Target or algebraic target derivatives found in FEATURE_COLUMNS."
    )


def test_eda_figures_and_reports_exist() -> None:
    figures_dir = PROJECT_ROOT / "outputs" / "figures"
    expected_figures = [
        "01_national_covid_timeline.png",
        "02_covid_shock_distributions.png",
        "03_state_covid_impact_dumbbell.png",
        "04_state_month_heatmap.png",
        "05_seasonal_and_rural_urban_patterns.png",
        "06_lpr_employment_correlation.png",
        "07_macro_zone_and_volatility.png",
        "08_state_clustering_profiles.png",
        "09_model_benchmark_comparison.png",
        "10_model_diagnostics_and_importance.png",
    ]
    for fig_name in expected_figures:
        path = figures_dir / fig_name
        assert path.exists(), f"Missing expected figure: {fig_name}"
        assert path.stat().st_size > 10_000, f"Figure appears empty: {fig_name}"

    assert (PROJECT_ROOT / "reports" / "eda_summary.json").exists()
    assert (PROJECT_ROOT / "reports" / "policy_insights_report.md").exists()


def test_trained_model_and_data_entry_prediction() -> None:
    assert MODEL_PATH.exists(), "Saved model artifact missing."
    assert METRICS_PATH.exists(), "Model metrics JSON missing."

    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    assert metrics["best_model"]["r2"] > 0.50

    pipe = joblib.load(MODEL_PATH)
    df = pd.read_csv(PROCESSED_DATA_PATH)
    preds = pipe.predict(df[FEATURE_COLUMNS].head(5))
    assert len(preds) == 5

    # Verify single data-entry predictions for pre-covid vs lockdown
    pred_pre = predict_single_entry(
        region="Bihar",
        date_str="2019-11-30",
        area="Rural",
        employed=22445989.0,
        labour_participation_rate=37.51,
    )
    pred_lock = predict_single_entry(
        region="Bihar",
        date_str="2020-05-31",
        area="Rural",
        employed=14050319.0,
        labour_participation_rate=38.50,
    )
    assert 0.0 <= pred_pre <= 100.0
    assert 0.0 <= pred_lock <= 100.0
    assert pred_lock > pred_pre, "Model should capture Covid lockdown shock."


def test_streamlit_dashboard_renders_without_errors() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = PROJECT_ROOT / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception, f"Streamlit app raised exception: {at.exception}"

