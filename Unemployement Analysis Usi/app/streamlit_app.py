"""Interactive Streamlit Dashboard & Data Entry Prediction Studio.

CodeAlpha Task 2: India Unemployment & COVID-19 Impact Analysis.
Run with:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pipeline import MACRO_ZONE_MAP, classify_covid_phase
from src.train_models import FEATURE_COLUMNS, predict_single_entry

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "unemployment_cleaned.csv"
USER_ENTRIES_PATH = PROJECT_ROOT / "data" / "processed" / "user_data_entries.csv"
METRICS_PATH = PROJECT_ROOT / "models" / "model_metrics.json"
EDA_SUMMARY_PATH = PROJECT_ROOT / "reports" / "eda_summary.json"
QUALITY_PATH = PROJECT_ROOT / "reports" / "data_quality_report.json"
POLICY_PATH = PROJECT_ROOT / "reports" / "policy_insights_report.md"

st.set_page_config(
    page_title="India Unemployment & COVID-19 Analytics | CodeAlpha",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(120deg, #1D3557 0%, #2A9D8F 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.25rem;
        box-shadow: 0 6px 20px rgba(29, 53, 87, 0.16);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.9rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .hero-banner p {
        margin: 0.45rem 0 0 0;
        opacity: 0.92;
        font-size: 1rem;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E6ECF2;
        border-left: 5px solid #2A9D8F;
        border-radius: 10px;
        padding: 0.95rem 1.15rem;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
    }
    .kpi-card.alert {
        border-left-color: #E63946;
    }
    .kpi-label {
        font-size: 0.82rem;
        color: #5C6B7A;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #1D3557;
        margin-top: 0.2rem;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #6C757D;
        margin-top: 0.15rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data
def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def render_kpi_card(label: str, value: str, sub: str, alert: bool = False) -> None:
    cls = "kpi-card alert" if alert else "kpi-card"
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    if not DATA_PATH.exists() or not METRICS_PATH.exists():
        st.error(
            "Processed data or model artifacts are missing. "
            "Run `python run_all.py` from the project root first."
        )
        st.stop()

    df = load_dataset()
    ml_metrics = load_json(METRICS_PATH)
    eda_summary = load_json(EDA_SUMMARY_PATH)
    quality_report = load_json(QUALITY_PATH)

    st.markdown(
        """
        <div class="hero-banner">
            <h1>India Unemployment &amp; COVID-19 Impact Intelligence</h1>
            <p>CodeAlpha Data Science Task 2 &bull; Exploratory Analytics, Pandemic Shock Modeling &amp; Live Data Entry Studio</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar Filters
    st.sidebar.header("Filter Scope")
    selected_areas = st.sidebar.multiselect(
        "Area Type",
        options=sorted(df["area"].unique().tolist()),
        default=sorted(df["area"].unique().tolist()),
    )
    selected_zones = st.sidebar.multiselect(
        "Macro-Zones",
        options=sorted(df["macro_zone"].unique().tolist()),
        default=sorted(df["macro_zone"].unique().tolist()),
    )
    available_regions = sorted(
        df[df["macro_zone"].isin(selected_zones)]["region"].unique().tolist()
    )
    selected_regions = st.sidebar.multiselect(
        "States / Union Territories",
        options=available_regions,
        default=available_regions,
    )
    min_d, max_d = df["date"].min().date(), df["date"].max().date()
    date_range = st.sidebar.date_input(
        "Observation Window", value=(min_d, max_d), min_value=min_d, max_value=max_d
    )

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_dt, end_dt = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    else:
        start_dt, end_dt = pd.Timestamp(min_d), pd.Timestamp(max_d)

    filtered = df[
        df["area"].isin(selected_areas)
        & df["region"].isin(selected_regions)
        & (df["date"] >= start_dt)
        & (df["date"] <= end_dt)
    ].copy()

    if filtered.empty:
        st.warning("No observations match the selected filters. Adjust sidebar filters.")
        st.stop()

    # KPI Row
    pre_mean = filtered.loc[
        filtered["covid_phase"] == "Pre-Covid (May 2019-Feb 2020)",
        "unemployment_rate",
    ].mean()
    lock_mean = filtered.loc[
        filtered["covid_phase"] == "Lockdown Shock (Apr-May 2020)",
        "unemployment_rate",
    ].mean()
    shock_delta = (
        lock_mean - pre_mean
        if pd.notna(pre_mean) and pd.notna(lock_mean)
        else np.nan
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Filtered Observations",
            f"{len(filtered):,}",
            f"{filtered['region'].nunique()} States/UTs selected",
        )
    with c2:
        render_kpi_card(
            "Mean Unemployment Rate",
            f"{filtered['unemployment_rate'].mean():.2f}%",
            f"Median: {filtered['unemployment_rate'].median():.2f}% | Max: {filtered['unemployment_rate'].max():.1f}%",
        )
    with c3:
        delta_txt = (
            f"+{shock_delta:.2f} pp vs Pre-Covid"
            if pd.notna(shock_delta)
            else "Select Apr-May 2020 for delta"
        )
        lock_txt = f"{lock_mean:.2f}%" if pd.notna(lock_mean) else "N/A"
        render_kpi_card(
            "Lockdown Shock Mean",
            lock_txt,
            delta_txt,
            alert=True,
        )
    with c4:
        best_m = ml_metrics["best_model"]
        render_kpi_card(
            f"Best ML Model ({best_m['model']})",
            f"R² = {best_m['r2']:.3f}",
            f"Test RMSE: {best_m['rmse']:.2f} pp | MAE: {best_m['mae']:.2f} pp",
        )

    st.write("")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "📈 Covid-19 Timeline & Trends",
            "🗺️ State & Rural-Urban Explorer",
            "🤖 ML Benchmarks & Diagnostics",
            "📝 Data Entry & Live Predictor",
            "🏛️ Policy Insights & Data Audit",
        ]
    )

    with tab1:
        monthly = (
            filtered.groupby(["date", "area"], as_index=False)
            .agg(
                unemployment_rate=("unemployment_rate", "mean"),
                labour_participation_rate=("labour_participation_rate", "mean"),
                employed=("employed", "sum"),
            )
            .sort_values("date")
        )
        fig_line = px.line(
            monthly,
            x="date",
            y="unemployment_rate",
            color="area",
            markers=True,
            color_discrete_map={"Rural": "#1D3557", "Urban": "#E63946"},
            title="Monthly Unemployment Rate Trajectory: Rural vs Urban",
            labels={
                "date": "Month",
                "unemployment_rate": "Mean Unemployment Rate (%)",
                "area": "Area",
            },
        )
        fig_line.add_vrect(
            x0="2020-03-24",
            x1="2020-05-31",
            fillcolor="#E63946",
            opacity=0.12,
            line_width=0,
            annotation_text="National Lockdown",
            annotation_position="top left",
        )
        fig_line.update_layout(hovermode="x unified", height=430)
        st.plotly_chart(fig_line, use_container_width=True)

        col_l, col_r = st.columns(2)
        with col_l:
            fig_lpr = px.scatter(
                filtered,
                x="labour_participation_rate",
                y="unemployment_rate",
                color="covid_phase",
                size="log_employed",
                hover_data=["region", "area", "year_month"],
                title="Labour Participation vs Unemployment by Pandemic Phase",
                labels={
                    "labour_participation_rate": "Labour Participation Rate (%)",
                    "unemployment_rate": "Unemployment Rate (%)",
                },
            )
            fig_lpr.update_layout(height=400)
            st.plotly_chart(fig_lpr, use_container_width=True)

        with col_r:
            month_season = (
                filtered.groupby(["month", "month_name"], as_index=False)[
                    "unemployment_rate"
                ]
                .mean()
                .sort_values("month")
            )
            fig_season = px.bar(
                month_season,
                x="month_name",
                y="unemployment_rate",
                color="unemployment_rate",
                color_continuous_scale="Tealrose",
                title="Calendar-Month Average Unemployment Pattern",
                labels={
                    "month_name": "Calendar Month",
                    "unemployment_rate": "Mean Unemployment Rate (%)",
                },
            )
            fig_season.update_layout(height=400)
            st.plotly_chart(fig_season, use_container_width=True)

    with tab2:
        pivot = filtered.pivot_table(
            index="region",
            columns="year_month",
            values="unemployment_rate",
            aggfunc="mean",
        )
        if not pivot.empty:
            pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]
            fig_heat = px.imshow(
                pivot,
                color_continuous_scale="YlOrRd",
                aspect="auto",
                title="State x Month Unemployment Rate (%) Heatmap",
                labels={"color": "Unemployment %", "x": "Month", "y": "State / UT"},
            )
            fig_heat.update_layout(height=580)
            st.plotly_chart(fig_heat, use_container_width=True)

        state_area = (
            filtered.groupby(["region", "area"], as_index=False)["unemployment_rate"]
            .mean()
            .sort_values("unemployment_rate", ascending=False)
        )
        fig_bar = px.bar(
            state_area,
            x="region",
            y="unemployment_rate",
            color="area",
            barmode="group",
            color_discrete_map={"Rural": "#1D3557", "Urban": "#E63946"},
            title="Mean Unemployment Rate by State & Area",
            labels={"region": "State / UT", "unemployment_rate": "Unemployment Rate (%)"},
        )
        fig_bar.update_layout(xaxis_tickangle=-40, height=430)
        st.plotly_chart(fig_bar, use_container_width=True)

    with tab3:
        st.subheader("Regression Model Benchmark (Held-Out 20% Stratified Test Set)")
        bench_df = pd.DataFrame(ml_metrics["all_models"])[
            [
                "model",
                "rmse",
                "mae",
                "medae",
                "r2",
                "cv_rmse_mean",
                "cv_r2_mean",
                "train_time_sec",
            ]
        ]
        st.dataframe(bench_df, use_container_width=True, hide_index=True)

        c_m1, c_m2 = st.columns(2)
        with c_m1:
            fig_bench = px.bar(
                bench_df.sort_values("rmse"),
                x="rmse",
                y="model",
                orientation="h",
                color="r2",
                color_continuous_scale="Viridis",
                title="Test RMSE by Candidate Model (Lower is Better)",
                labels={"rmse": "Test RMSE (pp)", "model": "Model"},
            )
            fig_bench.update_layout(height=380)
            st.plotly_chart(fig_bench, use_container_width=True)

        with c_m2:
            imp_df = pd.DataFrame(ml_metrics["feature_importance"]).head(10)
            fig_imp = px.bar(
                imp_df.sort_values("importance_mean"),
                x="importance_mean",
                y="feature",
                orientation="h",
                error_x="importance_std",
                color_discrete_sequence=["#2A9D8F"],
                title="Top 10 Features (Permutation Importance on Test Set)",
                labels={
                    "importance_mean": "R² Drop on Permutation",
                    "feature": "Input Feature",
                },
            )
            fig_imp.update_layout(height=380)
            st.plotly_chart(fig_imp, use_container_width=True)

        st.subheader("Slice-Based Error Analysis & Chronological Validation")
        s1, s2 = st.columns(2)
        with s1:
            phase_slice = pd.DataFrame(ml_metrics["slice_analysis"]["covid_phase"]).T
            phase_slice.index.name = "Covid Phase"
            st.write("**Error Breakdown by Pandemic Phase**")
            st.dataframe(phase_slice.reset_index(), use_container_width=True, hide_index=True)
        with s2:
            chron = ml_metrics["chronological_validation"]
            st.write(f"**Out-of-Time Check ({chron['split_description']})**")
            chron_df = pd.DataFrame(
                [
                    {"Model": "Persistence Baseline (Last Known Rate)", **chron["persistence_baseline"]},
                    {"Model": "ExtraTrees (Trained <= Apr 2020)", **chron["extratrees_temporal"]},
                ]
            )
            st.dataframe(chron_df, use_container_width=True, hide_index=True)

    with tab4:
        st.subheader("Data Entry & Live Unemployment Rate Predictor")
        st.write(
            "Enter regional labour market indicators matching the File 2 schema to "
            "predict the **Estimated Unemployment Rate (%)** using the trained model, "
            "and optionally log the entry to `data/processed/user_data_entries.csv`."
        )

        with st.form("data_entry_form"):
            f1, f2, f3 = st.columns(3)
            with f1:
                entry_region = st.selectbox(
                    "Region (State / UT)",
                    options=sorted(df["region"].unique().tolist()),
                    index=sorted(df["region"].unique().tolist()).index("Bihar"),
                )
                entry_area = st.radio("Area", options=["Rural", "Urban"], horizontal=True)
            with f2:
                entry_date = st.date_input(
                    "Reference Date", value=pd.Timestamp("2020-05-31").date()
                )
                entry_employed = st.number_input(
                    "Estimated Employed",
                    min_value=1000.0,
                    max_value=100_000_000.0,
                    value=14_050_319.0,
                    step=50_000.0,
                    format="%.2f",
                )
            with f3:
                entry_lpr = st.slider(
                    "Estimated Labour Participation Rate (%)",
                    min_value=10.0,
                    max_value=85.0,
                    value=38.50,
                    step=0.10,
                )
                save_entry = st.checkbox("Log this entry to user_data_entries.csv", value=True)

            submitted = st.form_submit_button("Predict & Record Entry", type="primary")

        if submitted:
            date_iso = pd.Timestamp(entry_date).strftime("%Y-%m-%d")
            predicted_rate = predict_single_entry(
                region=entry_region,
                date_str=date_iso,
                area=entry_area,
                employed=entry_employed,
                labour_participation_rate=entry_lpr,
            )

            hist_sub = df[(df["region"] == entry_region) & (df["area"] == entry_area)]
            hist_mean = hist_sub["unemployment_rate"].mean() if not hist_sub.empty else df["unemployment_rate"].mean()
            phase_label = classify_covid_phase(pd.Timestamp(entry_date))

            res_col1, res_col2, res_col3 = st.columns(3)
            with res_col1:
                render_kpi_card(
                    "Predicted Unemployment Rate",
                    f"{predicted_rate:.2f}%",
                    f"Phase: {phase_label}",
                    alert=predicted_rate > 15.0,
                )
            with res_col2:
                render_kpi_card(
                    f"{entry_region} ({entry_area}) Historical Avg",
                    f"{hist_mean:.2f}%",
                    f"Delta: {predicted_rate - hist_mean:+.2f} pp",
                )
            with res_col3:
                est_lf = entry_employed / max(1.0 - predicted_rate / 100.0, 1e-6)
                est_unemp_people = est_lf - entry_employed
                render_kpi_card(
                    "Implied Unemployed Workforce",
                    f"{est_unemp_people:,.0f}",
                    f"Est. Labour Force: {est_lf:,.0f}",
                )

            if save_entry:
                new_row = pd.DataFrame(
                    [
                        {
                            "region": entry_region,
                            "date": date_iso,
                            "area": entry_area,
                            "macro_zone": MACRO_ZONE_MAP.get(entry_region, "Other"),
                            "covid_phase": phase_label,
                            "estimated_employed": entry_employed,
                            "labour_participation_rate": entry_lpr,
                            "predicted_unemployment_rate": predicted_rate,
                        }
                    ]
                )
                if USER_ENTRIES_PATH.exists():
                    existing = pd.read_csv(USER_ENTRIES_PATH)
                    combined = pd.concat([existing, new_row], ignore_index=True)
                else:
                    combined = new_row
                combined.to_csv(USER_ENTRIES_PATH, index=False)
                st.success(f"Entry logged to `{USER_ENTRIES_PATH.name}`.")

        if USER_ENTRIES_PATH.exists():
            st.markdown("#### Logged User Data Entries")
            entries_df = pd.read_csv(USER_ENTRIES_PATH)
            st.dataframe(entries_df, use_container_width=True, hide_index=True)

        st.markdown("#### Cleaned File 2 Dataset Explorer")
        st.dataframe(
            filtered[
                [
                    "region",
                    "date",
                    "area",
                    "macro_zone",
                    "covid_phase",
                    "unemployment_rate",
                    "employed",
                    "labour_participation_rate",
                ]
            ].head(100),
            use_container_width=True,
            hide_index=True,
        )

    with tab5:
        col_pol, col_aud = st.columns([1.45, 1])
        with col_pol:
            if POLICY_PATH.exists():
                st.markdown(POLICY_PATH.read_text(encoding="utf-8"))
        with col_aud:
            st.subheader("Data Cleaning & Validation Audit")
            st.json(quality_report)
            st.subheader("Statistical Hypothesis Summary")
            st.json(eda_summary["covid_impact"])


if __name__ == "__main__":
    main()
