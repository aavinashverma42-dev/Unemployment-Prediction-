"""Single-command orchestrator for CodeAlpha Task 2: Unemployment Analysis."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

from src.data_pipeline import run_data_pipeline
from src.eda_analysis import run_eda
from src.train_models import train_and_evaluate


def main() -> None:
    print("=" * 72)
    print("CodeAlpha Task 2: India Unemployment & COVID-19 Impact Analysis")
    print("=" * 72)

    print("\n[1/3] Running Data Ingestion, Cleaning & Validation Pipeline...")
    df_clean, audit = run_data_pipeline()
    print(
        f"  -> Cleaned {len(df_clean)} rows x {df_clean.shape[1]} cols "
        f"(removed {audit['blank_rows_removed']} blank rows)."
    )

    print("\n[2/3] Running EDA, Statistical Hypothesis Tests & Visualizations...")
    eda_summary = run_eda()
    cov = eda_summary["covid_impact"]
    print(
        f"  -> Pre-Covid Mean: {cov['pre_covid_mean']}% | Lockdown Mean: {cov['lockdown_mean']}% "
        f"(+{cov['percentage_point_surge']} pp, p={cov['mann_whitney_p_value']:.2e})"
    )

    print("\n[3/3] Training & Benchmarking Machine Learning Models...")
    ml_summary = train_and_evaluate()
    best = ml_summary["best_model"]
    print(
        f"  -> Best Model: {best['model']} | Test RMSE: {best['rmse']} pp | "
        f"MAE: {best['mae']} pp | R2: {best['r2']}"
    )

    print("\nAll artifacts generated successfully!")
    print("=" * 72)


if __name__ == "__main__":
    main()
