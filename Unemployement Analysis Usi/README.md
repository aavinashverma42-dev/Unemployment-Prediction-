# CodeAlpha_UnemploymentAnalysis — India Unemployment & COVID-19 Impact Intelligence

A production-structured Data Science & Machine Learning project completing **Task 2: Unemployment Analysis with Python** from the CodeAlpha Data Science Internship program using the provided Indian regional monthly unemployment dataset (`Unemployment_in_India.csv`).

## Project Architecture

```text
├── app/
│   └── streamlit_app.py                  # Interactive Plotly dashboard & Data Entry Prediction Studio
├── data/
│   ├── raw/
│   │   └── Unemployment_in_India.csv     # Original raw dataset (768 rows incl. blank separators)
│   └── processed/
│       └── unemployment_cleaned.csv      # Cleaned, validated, feature-engineered dataset (740 rows)
├── models/
│   ├── best_unemployment_model.joblib    # Saved scikit-learn Pipeline (fitted on train split only)
│   └── model_metrics.json                # Cross-validation, test metrics, 95% CIs, slice & temporal eval
├── notebooks/
│   └── Unemployment_Analysis_CodeAlpha.ipynb  # Complete storytelling notebook with inline figures
├── outputs/
│   └── figures/                          # 10 publication-quality (300 DPI) analytical & ML charts
├── reports/
│   ├── data_quality_report.json          # Raw-to-clean validation audit
│   ├── eda_summary.json                  # Statistical hypothesis tests & KPI summary
│   └── policy_insights_report.md         # Grounded economic & social policy recommendations
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py                  # Data cleaning, schema checks & feature engineering
│   ├── eda_analysis.py                   # Statistical tests, K-Means/PCA clustering & visualizations
│   └── train_models.py                   # Leakage-free ML benchmarking, diagnostics & inference
├── tests/
│   └── test_pipeline.py                  # Automated pytest verification suite
├── requirements.txt
├── run_all.py                            # Single-command end-to-end execution script
└── README.md
```

## Quickstart

### 1. Activate Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run Complete Pipeline (Cleaning + EDA + ML Training)
```powershell
python run_all.py
```

### 3. Run Automated Verification Tests
```powershell
pytest -v
```

### 4. Launch Interactive Dashboard & Data Entry Predictor
```powershell
streamlit run app/streamlit_app.py
```

## Key Capabilities
- **Automated Data Hygiene**: Audits and cleans leading whitespace in headers/strings, removes 28 blank separator rows, parses `DD-MM-YYYY` timestamps, and enforces `[0, 100]` domain bounds.
- **Pandemic Shock & Seasonal Analysis**: Quantifies Pre-Covid (May 2019–Feb 2020) vs. Lockdown Shock (Apr–May 2020) vs. Unlock 1.0 (Jun 2020) across Rural/Urban areas and 28 Indian States/UTs using Mann-Whitney U, Welch's *t*-test, ADF stationarity, and seasonal decomposition.
- **State Clustering**: Segments Indian states into labour-market archetypes via K-Means (Silhouette-optimized) and 2D PCA projection.
- **Leakage-Free ML Pipeline**: Benchmarks Naive Baseline, Ridge Regression, Random Forest, Extra Trees, Gradient Boosting, and HistGradient Boosting inside `sklearn.pipeline.Pipeline`, with 5-fold CV, 95% bootstrap confidence intervals, slice-based error analysis, permutation feature importance, and out-of-time validation.
- **Live Data Entry Studio**: Interactive Streamlit form allowing new regional labour entries to be scored in real time and logged cleanly.
