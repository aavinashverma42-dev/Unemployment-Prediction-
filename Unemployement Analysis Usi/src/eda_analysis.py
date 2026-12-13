"""Exploratory Data Analysis, statistical testing, clustering, and visualization.

Produces publication-quality charts answering all CodeAlpha Task 2 objectives:
- Data exploration & distribution analysis
- Covid-19 shock vs Pre-Covid & Unlock recovery analysis
- Seasonal & Rural/Urban structural patterns
- State clustering (PCA + K-Means via Silhouette score)
- Statistical hypothesis testing & actionable economic/social policy insights
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
if "matplotlib_inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "unemployment_cleaned.csv"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
EDA_SUMMARY_PATH = PROJECT_ROOT / "reports" / "eda_summary.json"
POLICY_REPORT_PATH = PROJECT_ROOT / "reports" / "policy_insights_report.md"

PALETTE = {
    "urban": "#E63946",
    "rural": "#1D3557",
    "national": "#2A9D8F",
    "pre_covid": "#457B9D",
    "onset": "#E9C46A",
    "lockdown": "#D62828",
    "recovery": "#2A9D8F",
    "accent": "#F4A261",
    "neutral": "#6C757D",
}

PHASE_ORDER = [
    "Pre-Covid (May 2019-Feb 2020)",
    "Onset (Mar 2020)",
    "Lockdown Shock (Apr-May 2020)",
    "Unlock Recovery (Jun 2020)",
]


def configure_plot_style() -> None:
    """Apply consistent, publication-grade Matplotlib/Seaborn styling."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FAFAFA",
            "axes.edgecolor": "#CCCCCC",
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E0E0E0",
            "grid.alpha": 0.35,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def load_clean_data(path: Path = PROCESSED_DATA_PATH) -> pd.DataFrame:
    """Load cleaned unemployment dataset with parsed dates."""
    if not path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found at {path}")
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def plot_national_timeline(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot national & Rural/Urban unemployment rate and LPR timeline."""
    monthly_all = (
        df.groupby("date")
        .agg(
            mean_unemp=("unemployment_rate", "mean"),
            q25=("unemployment_rate", lambda s: s.quantile(0.25)),
            q75=("unemployment_rate", lambda s: s.quantile(0.75)),
            mean_lpr=("labour_participation_rate", "mean"),
            total_employed_m=("employed", lambda s: s.sum() / 1e6),
        )
        .reset_index()
    )
    monthly_area = (
        df.groupby(["date", "area"])["unemployment_rate"].mean().unstack("area")
    )

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13, 8.5), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]}
    )

    # Top panel: Unemployment Rate
    ax1.axvspan(
        pd.Timestamp("2020-04-01"),
        pd.Timestamp("2020-06-05"),
        color="#FFCDD2",
        alpha=0.4,
        label="National Lockdown Window (Apr-May 2020)",
    )
    ax1.axvline(
        pd.Timestamp("2020-06-30"),
        color=PALETTE["recovery"],
        linestyle="--",
        linewidth=1.5,
        label="Unlock 1.0 Observation (Jun 2020)",
    )

    ax1.fill_between(
        monthly_all["date"],
        monthly_all["q25"],
        monthly_all["q75"],
        color=PALETTE["national"],
        alpha=0.14,
        label="State-Level IQR (25th-75th pct)",
    )
    ax1.plot(
        monthly_all["date"],
        monthly_all["mean_unemp"],
        color=PALETTE["national"],
        marker="o",
        linewidth=2.6,
        label="National Mean",
    )
    ax1.plot(
        monthly_area.index,
        monthly_area["Urban"],
        color=PALETTE["urban"],
        marker="s",
        linewidth=2.2,
        linestyle="-.",
        label="Urban Mean",
    )
    ax1.plot(
        monthly_area.index,
        monthly_area["Rural"],
        color=PALETTE["rural"],
        marker="^",
        linewidth=2.2,
        linestyle=":",
        label="Rural Mean",
    )

    peak_row = monthly_all.loc[monthly_all["mean_unemp"].idxmax()]
    ax1.annotate(
        f"Lockdown Peak\n{peak_row['mean_unemp']:.2f}% ({peak_row['date'].strftime('%b %Y')})",
        xy=(peak_row["date"], peak_row["mean_unemp"]),
        xytext=(peak_row["date"] - pd.Timedelta(days=95), peak_row["mean_unemp"] + 3.0),
        arrowprops={"arrowstyle": "->", "color": PALETTE["lockdown"], "lw": 1.4},
        fontsize=9.5,
        fontweight="bold",
        color=PALETTE["lockdown"],
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": PALETTE["lockdown"]},
    )

    ax1.set_title(
        "India Unemployment Rate & Labour Market Shock (May 2019 - Jun 2020)", pad=12
    )
    ax1.set_ylabel("Unemployment Rate (%)")
    ax1.legend(loc="upper left", ncol=2, fontsize=9)

    # Bottom panel: LPR and Total Employed
    ax2.axvspan(
        pd.Timestamp("2020-04-01"),
        pd.Timestamp("2020-06-05"),
        color="#FFCDD2",
        alpha=0.4,
    )
    l1 = ax2.plot(
        monthly_all["date"],
        monthly_all["mean_lpr"],
        color="#457B9D",
        marker="o",
        linewidth=2.4,
        label="Mean Labour Participation Rate (%)",
    )
    ax2.set_ylabel("Labour Participation Rate (%)", color="#457B9D")
    ax2.tick_params(axis="y", labelcolor="#457B9D")

    ax2_twin = ax2.twinx()
    l2 = ax2_twin.plot(
        monthly_all["date"],
        monthly_all["total_employed_m"],
        color="#F4A261",
        marker="D",
        linewidth=2.2,
        linestyle="--",
        label="Total Estimated Employed (Millions)",
    )
    ax2_twin.set_ylabel("Total Estimated Employed (Millions)", color="#C9701B")
    ax2_twin.tick_params(axis="y", labelcolor="#C9701B")
    ax2_twin.grid(False)

    lines = l1 + l2
    labels = [line.get_label() for line in lines]
    ax2.legend(lines, labels, loc="lower left", fontsize=9.5)
    ax2.set_title("Simultaneous Contraction in Labour Participation & Employment", pad=8)
    ax2.set_xticks(monthly_all["date"])
    ax2.set_xticklabels([d.strftime("%b\n%Y") for d in monthly_all["date"]])

    fig.tight_layout()
    out_path = out_dir / "01_national_covid_timeline.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_covid_shock_distributions(
    df: pd.DataFrame, out_dir: Path, p_value: float
) -> Path:
    """Compare unemployment distributions across pandemic phases and areas."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6))

    short_labels = {
        "Pre-Covid (May 2019-Feb 2020)": "Pre-Covid\n(May '19-Feb '20)",
        "Onset (Mar 2020)": "Onset\n(Mar '20)",
        "Lockdown Shock (Apr-May 2020)": "Lockdown\n(Apr-May '20)",
        "Unlock Recovery (Jun 2020)": "Unlock 1.0\n(Jun '20)",
    }
    plot_df = df.copy()
    plot_df["phase_short"] = plot_df["covid_phase"].map(short_labels)
    order_short = [short_labels[p] for p in PHASE_ORDER]
    phase_palette = [
        PALETTE["pre_covid"],
        PALETTE["onset"],
        PALETTE["lockdown"],
        PALETTE["recovery"],
    ]

    sns.boxplot(
        data=plot_df,
        x="phase_short",
        y="unemployment_rate",
        hue="phase_short",
        order=order_short,
        palette=phase_palette,
        legend=False,
        width=0.52,
        showfliers=False,
        ax=ax1,
    )
    sns.stripplot(
        data=plot_df,
        x="phase_short",
        y="unemployment_rate",
        order=order_short,
        color="#222222",
        alpha=0.28,
        size=3.5,
        jitter=0.2,
        ax=ax1,
    )
    ax1.set_title(
        f"Unemployment Distribution by Covid-19 Phase\n(Pre-Covid vs Lockdown Mann-Whitney p = {p_value:.2e})"
    )
    ax1.set_xlabel("")
    ax1.set_ylabel("Estimated Unemployment Rate (%)")

    # Right panel: Rural vs Urban grouped comparison by phase
    sns.barplot(
        data=plot_df,
        x="phase_short",
        y="unemployment_rate",
        hue="area",
        order=order_short,
        palette={"Rural": PALETTE["rural"], "Urban": PALETTE["urban"]},
        errorbar=("ci", 95),
        capsize=0.12,
        ax=ax2,
    )
    for container in ax2.containers:
        ax2.bar_label(container, fmt="%.1f%%", padding=3, fontsize=8.5)
    ax2.set_title("Mean Unemployment Rate (95% CI): Rural vs Urban")
    ax2.set_xlabel("")
    ax2.set_ylabel("Mean Unemployment Rate (%)")
    ax2.legend(title="Area")

    fig.tight_layout()
    out_path = out_dir / "02_covid_shock_distributions.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_state_dumbbell(df: pd.DataFrame, out_dir: Path) -> tuple[Path, pd.DataFrame]:
    """Dumbbell chart comparing Pre-Covid vs Lockdown mean unemployment by state."""
    pre = (
        df[df["covid_phase"] == "Pre-Covid (May 2019-Feb 2020)"]
        .groupby("region")["unemployment_rate"]
        .mean()
    )
    lock = (
        df[df["covid_phase"] == "Lockdown Shock (Apr-May 2020)"]
        .groupby("region")["unemployment_rate"]
        .mean()
    )
    unlock = (
        df[df["covid_phase"] == "Unlock Recovery (Jun 2020)"]
        .groupby("region")["unemployment_rate"]
        .mean()
    )

    state_summary = pd.DataFrame(
        {
            "pre_covid_mean": pre,
            "lockdown_mean": lock,
            "unlock_mean": unlock,
        }
    ).dropna(subset=["pre_covid_mean", "lockdown_mean"])
    state_summary["shock_delta"] = (
        state_summary["lockdown_mean"] - state_summary["pre_covid_mean"]
    )
    state_summary = state_summary.sort_values("shock_delta", ascending=True)

    fig, ax = plt.subplots(figsize=(12, 9.5))
    y_pos = np.arange(len(state_summary))

    ax.hlines(
        y=y_pos,
        xmin=state_summary["pre_covid_mean"],
        xmax=state_summary["lockdown_mean"],
        color="#ADB5BD",
        linewidth=2.4,
        alpha=0.85,
        zorder=1,
    )
    ax.scatter(
        state_summary["pre_covid_mean"],
        y_pos,
        color=PALETTE["pre_covid"],
        s=75,
        label="Pre-Covid Mean (May '19-Feb '20)",
        zorder=3,
    )
    ax.scatter(
        state_summary["lockdown_mean"],
        y_pos,
        color=PALETTE["lockdown"],
        s=85,
        label="Lockdown Mean (Apr-May '20)",
        zorder=3,
    )
    if state_summary["unlock_mean"].notna().any():
        ax.scatter(
            state_summary["unlock_mean"],
            y_pos,
            color=PALETTE["recovery"],
            marker="D",
            s=48,
            alpha=0.85,
            label="Unlock 1.0 (Jun '20)",
            zorder=4,
        )

    for idx, (_, row) in enumerate(state_summary.iterrows()):
        delta = row["shock_delta"]
        sign = "+" if delta >= 0 else ""
        x_text = (
            np.nanmax(
                [row["pre_covid_mean"], row["lockdown_mean"], row["unlock_mean"]]
            )
            + 0.9
        )
        ax.text(
            x_text,
            idx,
            f"{sign}{delta:.1f} pp",
            va="center",
            fontsize=8.5,
            color="#B00020" if delta > 10 else "#333333",
            fontweight="bold" if delta > 15 else "normal",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(state_summary.index)
    ax.set_xlim(-1, state_summary[["pre_covid_mean", "lockdown_mean"]].max().max() + 8)
    ax.set_xlabel("Estimated Unemployment Rate (%)")
    ax.set_title(
        "Covid-19 Lockdown Shock by State/UT (Sorted by Percentage-Point Surge)", pad=12
    )
    ax.legend(loc="lower right", fontsize=9.5)

    fig.tight_layout()
    out_path = out_dir / "03_state_covid_impact_dumbbell.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path, state_summary


def plot_state_month_heatmap(df: pd.DataFrame, out_dir: Path) -> Path:
    """Create annotated State x Month heatmap sorted by peak rate."""
    pivot = df.pivot_table(
        index="region",
        columns="year_month",
        values="unemployment_rate",
        aggfunc="mean",
    )
    pivot = pivot.loc[pivot.max(axis=1).sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(15.5, 10))
    sns.heatmap(
        pivot,
        cmap="YlOrRd",
        annot=True,
        fmt=".1f",
        linewidths=0.4,
        linecolor="#FFFFFF",
        cbar_kws={"label": "Mean Unemployment Rate (%)"},
        annot_kws={"size": 7.8},
        ax=ax,
    )
    # Mark boundary between Mar 2020 and Apr 2020
    cols = list(pivot.columns)
    if "2020-04" in cols:
        apr_idx = cols.index("2020-04")
        ax.axvline(apr_idx, color="#1D3557", linewidth=2.5, linestyle="--")

    ax.set_title(
        "State-by-Month Unemployment Rate (%) Heatmap (Dashed Line = Apr 2020 Lockdown Start)",
        pad=12,
    )
    ax.set_xlabel("Year-Month")
    ax.set_ylabel("State / Union Territory")
    plt.xticks(rotation=35, ha="right")

    fig.tight_layout()
    out_path = out_dir / "04_state_month_heatmap.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_seasonal_and_area_patterns(
    df: pd.DataFrame, out_dir: Path
) -> tuple[Path, dict[str, Any]]:
    """Analyze monthly seasonality (pre-Covid vs full) and Rural vs Urban gap."""
    month_order = [
        "Jan",
        "Feb",
        "Mar",
        "Apr",
        "May",
        "Jun",
        "Jul",
        "Aug",
        "Sep",
        "Oct",
        "Nov",
        "Dec",
    ]
    pre_df = df[df["covid_phase"] == "Pre-Covid (May 2019-Feb 2020)"]
    pre_season = pre_df.groupby("month_name")["unemployment_rate"].mean().reindex(
        month_order
    )
    full_season = df.groupby("month_name")["unemployment_rate"].mean().reindex(
        month_order
    )

    # Time-series decomposition & ADF stationarity on national monthly mean
    ts_national = df.groupby("date")["unemployment_rate"].mean().sort_index()
    adf_res = adfuller(ts_national.values, result_object=False)
    # With 14 monthly points, test period=6 semi-annual cycle for additive check
    decomp = seasonal_decompose(ts_national, model="additive", period=6)
    seasonal_amplitude = float(decomp.seasonal.max() - decomp.seasonal.min())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6))

    x_idx = np.arange(len(month_order))
    ax1.plot(
        x_idx,
        pre_season.values,
        marker="o",
        linewidth=2.3,
        color=PALETTE["pre_covid"],
        label="Pre-Covid Baseline (May 2019-Feb 2020)",
    )
    ax1.plot(
        x_idx,
        full_season.values,
        marker="s",
        linewidth=2.3,
        linestyle="--",
        color=PALETTE["lockdown"],
        label="Full Series Avg (Includes Apr-Jun 2020 Shock)",
    )
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(month_order)
    ax1.set_title(
        f"Calendar Month Pattern: Seasonal Baseline vs Pandemic Distortion\n"
        f"(National Series ADF p = {adf_res[1]:.3f})"
    )
    ax1.set_xlabel("Calendar Month")
    ax1.set_ylabel("Mean Unemployment Rate (%)")
    ax1.legend(loc="upper right", fontsize=9)

    # Right panel: Rural vs Urban state parity scatter
    area_state = (
        df.groupby(["region", "area"])["unemployment_rate"]
        .mean()
        .unstack("area")
        .dropna()
    )
    max_lim = max(area_state["Rural"].max(), area_state["Urban"].max()) + 3
    ax2.plot([0, max_lim], [0, max_lim], "--", color="#888888", label="Rural = Urban")
    ax2.scatter(
        area_state["Rural"],
        area_state["Urban"],
        s=85,
        color=PALETTE["national"],
        edgecolor="#1D3557",
        alpha=0.88,
    )
    # Label notable outliers / major states
    for region, row in area_state.iterrows():
        if abs(row["Urban"] - row["Rural"]) > 4.2 or row["Urban"] > 18 or row["Rural"] > 18:
            ax2.annotate(
                region,
                (row["Rural"], row["Urban"]),
                xytext=(5, 4),
                textcoords="offset points",
                fontsize=8.2,
            )

    ax2.set_xlim(0, max_lim)
    ax2.set_ylim(0, max_lim)
    ax2.set_xlabel("Mean Rural Unemployment Rate (%)")
    ax2.set_ylabel("Mean Urban Unemployment Rate (%)")
    ax2.set_title("Structural Area Gap: Urban vs Rural Unemployment by State")
    ax2.legend(loc="upper left")

    fig.tight_layout()
    out_path = out_dir / "05_seasonal_and_rural_urban_patterns.png"
    fig.savefig(out_path)
    plt.close(fig)

    season_stats = {
        "adf_statistic": float(adf_res[0]),
        "adf_p_value": float(adf_res[1]),
        "seasonal_amplitude_6m": seasonal_amplitude,
        "urban_higher_states_count": int((area_state["Urban"] > area_state["Rural"]).sum()),
        "rural_higher_states_count": int((area_state["Rural"] > area_state["Urban"]).sum()),
    }
    return out_path, season_stats


def plot_lpr_and_correlations(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot LPR vs Unemployment dynamics and correlation heatmap."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2))

    phase_colors = {
        "Pre-Covid (May 2019-Feb 2020)": PALETTE["pre_covid"],
        "Onset (Mar 2020)": PALETTE["onset"],
        "Lockdown Shock (Apr-May 2020)": PALETTE["lockdown"],
        "Unlock Recovery (Jun 2020)": PALETTE["recovery"],
    }
    for phase in PHASE_ORDER:
        sub = df[df["covid_phase"] == phase]
        ax1.scatter(
            sub["labour_participation_rate"],
            sub["unemployment_rate"],
            c=phase_colors[phase],
            s=sub["log_employed"] * 5.0,
            alpha=0.58,
            edgecolors="white",
            linewidth=0.4,
            label=phase,
        )
    ax1.set_title("Labour Participation Rate vs Unemployment Rate by Covid Phase")
    ax1.set_xlabel("Estimated Labour Participation Rate (%)")
    ax1.set_ylabel("Estimated Unemployment Rate (%)")
    ax1.legend(loc="upper right", fontsize=8.5, markerscale=0.8)

    corr_cols = [
        "unemployment_rate",
        "labour_participation_rate",
        "log_employed",
        "estimated_unemployed",
        "is_lockdown_shock",
        "month_index",
    ]
    corr = df[corr_cols].corr(method="spearman")
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        ax=ax2,
    )
    ax2.set_title("Spearman Correlation Matrix of Key Labour Indicators")
    plt.setp(ax2.get_xticklabels(), rotation=30, ha="right")

    fig.tight_layout()
    out_path = out_dir / "06_lpr_employment_correlation.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_macro_zone_and_volatility(df: pd.DataFrame, out_dir: Path) -> Path:
    """Compare macro-zones across pandemic phases and state-level volatility."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2))

    zone_phase = (
        df.groupby(["macro_zone", "covid_phase"])["unemployment_rate"]
        .mean()
        .reset_index()
    )
    sns.barplot(
        data=zone_phase,
        x="macro_zone",
        y="unemployment_rate",
        hue="covid_phase",
        hue_order=PHASE_ORDER,
        palette=[
            PALETTE["pre_covid"],
            PALETTE["onset"],
            PALETTE["lockdown"],
            PALETTE["recovery"],
        ],
        ax=ax1,
    )
    ax1.set_title("Macro-Zone Unemployment Trajectory Across Pandemic Phases")
    ax1.set_xlabel("Indian Macro-Zone")
    ax1.set_ylabel("Mean Unemployment Rate (%)")
    ax1.legend(title="Phase", fontsize=8)

    state_vol = (
        df.groupby("region")["unemployment_rate"]
        .agg(mean="mean", std="std", max="max")
        .sort_values("std", ascending=False)
    )
    top_vol = state_vol.head(12).sort_values("std", ascending=True)
    ax2.barh(top_vol.index, top_vol["std"], color="#E76F51", edgecolor="#264653")
    for idx, (_, row) in enumerate(top_vol.iterrows()):
        ax2.text(
            row["std"] + 0.3,
            idx,
            f"SD={row['std']:.1f}% (Max {row['max']:.1f}%)",
            va="center",
            fontsize=8.5,
        )
    ax2.set_xlim(0, top_vol["std"].max() + 8.5)
    ax2.set_title("Top 12 Most Volatile States/UTs (Std. Dev. of Unemployment)")
    ax2.set_xlabel("Standard Deviation of Unemployment Rate (pp)")

    fig.tight_layout()
    out_path = out_dir / "07_macro_zone_and_volatility.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_state_clustering(
    df: pd.DataFrame, out_dir: Path
) -> tuple[Path, pd.DataFrame, int, float]:
    """Cluster states by labour profile using Silhouette optimization & PCA."""
    pre = (
        df[df["covid_phase"] == "Pre-Covid (May 2019-Feb 2020)"]
        .groupby("region")["unemployment_rate"]
        .mean()
    )
    lock = (
        df[df["covid_phase"] == "Lockdown Shock (Apr-May 2020)"]
        .groupby("region")["unemployment_rate"]
        .mean()
    )
    overall = df.groupby("region").agg(
        mean_unemp=("unemployment_rate", "mean"),
        std_unemp=("unemployment_rate", "std"),
        mean_lpr=("labour_participation_rate", "mean"),
    )
    features = overall.join(pre.rename("pre_covid_unemp")).join(
        lock.rename("lockdown_unemp")
    )
    # Chandigarh lacks Apr-May 2020 observations; impute lockdown from its onset/mean cleanly
    features["pre_covid_unemp"] = features["pre_covid_unemp"].fillna(
        features["mean_unemp"]
    )
    features["lockdown_unemp"] = features["lockdown_unemp"].fillna(
        features["mean_unemp"]
    )
    features["shock_jump"] = features["lockdown_unemp"] - features["pre_covid_unemp"]

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(features)

    sil_scores = {}
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = km.fit_predict(x_scaled)
        sil_scores[k] = float(silhouette_score(x_scaled, labels))

    best_k = max(sil_scores, key=sil_scores.get)
    best_sil = sil_scores[best_k]

    km_final = KMeans(n_clusters=best_k, random_state=42, n_init=20)
    features["cluster"] = km_final.fit_predict(x_scaled)

    # Sort clusters by mean_unemp for intuitive human-readable labels
    cluster_means = features.groupby("cluster")["mean_unemp"].mean().sort_values()
    if best_k == 2:
        label_names = [
            "Baseline / Low-to-Moderate Shock",
            "Severe Lockdown Shock Outliers",
        ]
    else:
        label_names = [
            "Resilient / Low Unemployment",
            "Moderate Baseline / Pandemic-Sensitive",
            "Chronic High Unemployment / High Shock",
            "Extreme Shock Outliers",
        ]
    rank_map = {
        old_id: f"Cluster {rank + 1}: {label_names[min(rank, len(label_names)-1)]}"
        for rank, old_id in enumerate(cluster_means.index)
    }
    features["cluster_label"] = features["cluster"].map(rank_map)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(x_scaled)
    features["pca_1"] = coords[:, 0]
    features["pca_2"] = coords[:, 1]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1, 1.55]}
    )

    ks = list(sil_scores.keys())
    vals = list(sil_scores.values())
    ax1.plot(ks, vals, marker="o", linewidth=2.4, color=PALETTE["rural"])
    ax1.axvline(best_k, color=PALETTE["urban"], linestyle="--", linewidth=1.6)
    ax1.scatter([best_k], [best_sil], color=PALETTE["urban"], s=110, zorder=5)
    ax1.set_title(f"Silhouette Score Optimization (Optimal k = {best_k})")
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Silhouette Score")
    ax1.set_xticks(ks)

    cluster_palette = ["#2A9D8F", "#E63946", "#E9C46A", "#264653"]
    for idx, label in enumerate(sorted(features["cluster_label"].unique())):
        sub = features[features["cluster_label"] == label]
        ax2.scatter(
            sub["pca_1"],
            sub["pca_2"],
            s=110,
            color=cluster_palette[idx % len(cluster_palette)],
            edgecolor="#222222",
            alpha=0.88,
            label=label,
        )

    custom_offsets = {
        "Assam": (-14, -13),
        "Meghalaya": (-34, 6),
        "Sikkim": (5, 5),
        "Chhattisgarh": (-12, 8),
        "West Bengal": (-42, -11),
        "Goa": (6, 4),
        "Gujarat": (-24, -12),
        "Maharashtra": (6, -8),
        "Andhra Pradesh": (-22, 8),
        "Madhya Pradesh": (6, -10),
        "Karnataka": (6, -6),
        "Puducherry": (-28, 8),
    }
    for region, row in features.iterrows():
        offset = custom_offsets.get(region, (5, 4))
        ax2.annotate(
            region,
            (row["pca_1"], row["pca_2"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.8,
        )

    var_exp = pca.explained_variance_ratio_ * 100
    ax2.set_title("State Labour-Market Archetypes (PCA 2D Projection)")
    ax2.set_xlabel(f"PC1 ({var_exp[0]:.1f}% variance)")
    ax2.set_ylabel(f"PC2 ({var_exp[1]:.1f}% variance)")
    ax2.legend(loc="best", fontsize=8.3)

    fig.tight_layout()
    out_path = out_dir / "08_state_clustering_profiles.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path, features, best_k, best_sil


def compute_statistical_summary(
    df: pd.DataFrame,
    state_summary: pd.DataFrame,
    season_stats: dict[str, Any],
    cluster_df: pd.DataFrame,
    best_k: int,
    best_sil: float,
) -> dict[str, Any]:
    """Compute exact statistical tests and key KPIs for reporting."""
    pre_vals = df.loc[
        df["covid_phase"] == "Pre-Covid (May 2019-Feb 2020)", "unemployment_rate"
    ]
    lock_vals = df.loc[
        df["covid_phase"] == "Lockdown Shock (Apr-May 2020)", "unemployment_rate"
    ]
    unlock_vals = df.loc[
        df["covid_phase"] == "Unlock Recovery (Jun 2020)", "unemployment_rate"
    ]

    mw_stat, mw_p = stats.mannwhitneyu(lock_vals, pre_vals, alternative="greater")
    welch_t, welch_p = stats.ttest_ind(lock_vals, pre_vals, equal_var=False)

    rural_vals = df.loc[df["area"] == "Rural", "unemployment_rate"]
    urban_vals = df.loc[df["area"] == "Urban", "unemployment_rate"]
    area_mw_stat, area_mw_p = stats.mannwhitneyu(
        urban_vals, rural_vals, alternative="two-sided"
    )

    monthly_nat = (
        df.groupby("year_month")["unemployment_rate"].mean().sort_index()
    )
    peak_month = str(monthly_nat.idxmax())
    peak_month_rate = float(monthly_nat.max())

    # Employment loss between pre-covid avg monthly total and April 2020
    monthly_emp = df.groupby("year_month")["employed"].sum()
    pre_months = [m for m in monthly_emp.index if m <= "2020-02"]
    pre_avg_emp = float(monthly_emp.loc[pre_months].mean())
    apr_emp = float(monthly_emp.loc["2020-04"])
    emp_drop_pct = ((apr_emp - pre_avg_emp) / pre_avg_emp) * 100.0

    top_shock_states = (
        state_summary.sort_values("shock_delta", ascending=False)
        .head(5)[["pre_covid_mean", "lockdown_mean", "shock_delta"]]
        .round(2)
        .to_dict(orient="index")
    )
    most_resilient_states = (
        state_summary.sort_values("lockdown_mean", ascending=True)
        .head(5)[["pre_covid_mean", "lockdown_mean", "shock_delta"]]
        .round(2)
        .to_dict(orient="index")
    )

    return {
        "overall_kpis": {
            "observations": int(len(df)),
            "regions": int(df["region"].nunique()),
            "overall_mean_unemployment": round(float(df["unemployment_rate"].mean()), 2),
            "overall_median_unemployment": round(
                float(df["unemployment_rate"].median()), 2
            ),
            "overall_mean_lpr": round(float(df["labour_participation_rate"].mean()), 2),
            "peak_single_observation": {
                "region": str(df.loc[df["unemployment_rate"].idxmax(), "region"]),
                "area": str(df.loc[df["unemployment_rate"].idxmax(), "area"]),
                "date": str(
                    df.loc[df["unemployment_rate"].idxmax(), "date"].strftime("%Y-%m-%d")
                ),
                "rate": round(float(df["unemployment_rate"].max()), 2),
            },
            "peak_national_month": peak_month,
            "peak_national_month_mean": round(peak_month_rate, 2),
        },
        "covid_impact": {
            "pre_covid_mean": round(float(pre_vals.mean()), 2),
            "pre_covid_median": round(float(pre_vals.median()), 2),
            "lockdown_mean": round(float(lock_vals.mean()), 2),
            "lockdown_median": round(float(lock_vals.median()), 2),
            "unlock_june_mean": round(float(unlock_vals.mean()), 2),
            "percentage_point_surge": round(
                float(lock_vals.mean() - pre_vals.mean()), 2
            ),
            "relative_multiplier": round(float(lock_vals.mean() / pre_vals.mean()), 2),
            "april_employment_drop_vs_precovid_pct": round(emp_drop_pct, 2),
            "mann_whitney_u_stat": float(mw_stat),
            "mann_whitney_p_value": float(mw_p),
            "welch_t_stat": float(welch_t),
            "welch_p_value": float(welch_p),
        },
        "area_comparison": {
            "rural_mean": round(float(rural_vals.mean()), 2),
            "urban_mean": round(float(urban_vals.mean()), 2),
            "rural_lockdown_mean": round(
                float(
                    df.loc[
                        (df["area"] == "Rural")
                        & (df["covid_phase"] == "Lockdown Shock (Apr-May 2020)"),
                        "unemployment_rate",
                    ].mean()
                ),
                2,
            ),
            "urban_lockdown_mean": round(
                float(
                    df.loc[
                        (df["area"] == "Urban")
                        & (df["covid_phase"] == "Lockdown Shock (Apr-May 2020)"),
                        "unemployment_rate",
                    ].mean()
                ),
                2,
            ),
            "area_mann_whitney_p_value": float(area_mw_p),
            **season_stats,
        },
        "state_highlights": {
            "top_5_covid_shock_states": top_shock_states,
            "top_5_low_lockdown_states": most_resilient_states,
        },
        "clustering": {
            "optimal_k": int(best_k),
            "silhouette_score": round(best_sil, 3),
            "cluster_counts": {
                k: int(v) for k, v in cluster_df["cluster_label"].value_counts().items()
            },
        },
    }


def write_policy_report(summary: dict[str, Any], out_path: Path) -> None:
    """Write grounded economic and social policy insights report."""
    kpi = summary["overall_kpis"]
    cov = summary["covid_impact"]
    area = summary["area_comparison"]
    top_shock = summary["state_highlights"]["top_5_covid_shock_states"]

    shock_lines = "\n".join(
        [
            f"- **{state}**: jumped from **{vals['pre_covid_mean']:.2f}%** (Pre-Covid) to **{vals['lockdown_mean']:.2f}%** (Lockdown), a **+{vals['shock_delta']:.2f} pp** surge."
            for state, vals in top_shock.items()
        ]
    )

    report = f"""# India Unemployment & COVID-19 Policy Insights Report (CodeAlpha Task 2)

## 1. Executive Summary
- **Dataset Scope**: {kpi['observations']} validated regional-monthly observations across **{kpi['regions']}** Indian States/UTs (May 2019 – June 2020).
- **Pre-Covid Baseline vs. Lockdown Shock**: Mean unemployment rose from **{cov['pre_covid_mean']}%** (median {cov['pre_covid_median']}%) during May 2019–Feb 2020 to **{cov['lockdown_mean']}%** (median {cov['lockdown_median']}%) during April–May 2020 — a **{cov['relative_multiplier']}x** surge (**+{cov['percentage_point_surge']} percentage points**, Mann-Whitney *U* p = {cov['mann_whitney_p_value']:.2e}).
- **Peak National Distress**: National average unemployment peaked in **{kpi['peak_national_month']}** at **{kpi['peak_national_month_mean']}%**, with total estimated employment contracting by **{abs(cov['april_employment_drop_vs_precovid_pct']):.1f}%** in April 2020 relative to the pre-Covid monthly average.
- **Unlock 1.0 Rebound**: By June 2020, mean unemployment recovered sharply to **{cov['unlock_june_mean']}%**, though several states retained elevated post-shock rates.

## 2. Structural & Regional Patterns
- **Urban vs. Rural Vulnerability**: Urban areas recorded higher overall unemployment (**{area['urban_mean']}%** vs. Rural **{area['rural_mean']}%**, p = {area['area_mann_whitney_p_value']:.2e}) and suffered a steeper lockdown shock (**{area['urban_lockdown_mean']}%** Urban vs. **{area['rural_lockdown_mean']}%** Rural).
- **Hardest-Hit States (Pre-Covid vs. Lockdown Mean)**:
{shock_lines}
- **Seasonality & Stationarity**: Calendar-month distortion is dominated by the Q2 2020 pandemic shock rather than regular annual cycles (national series ADF p = {area['adf_p_value']:.3f}).

## 3. Actionable Economic & Social Policy Recommendations
1. **Targeted Urban Employment Safety Nets (Urban MGNREGA Equivalent)**: Because Urban unemployment averaged {area['urban_lockdown_mean']}% during lockdown (versus {area['rural_lockdown_mean']}% Rural), emergency public-works and wage-subsidy programs must explicitly cover urban informal, service, and construction workers rather than relying solely on rural guarantees.
2. **Shock-Responsive Transfers in High-Volatility States**: States with extreme pandemic surges (e.g., Puducherry, Jharkhand, Bihar, Tamil Nadu) and chronic baseline unemployment (Tripura, Haryana) need pre-authorized fiscal triggers tied to Labour Participation Rate (LPR) drops so relief activates before formal joblessness peaks.
3. **Counter-Cyclical MSME & Supply-Chain Liquidity**: The sharp June 2020 rebound to {cov['unlock_june_mean']}% demonstrates rapid absorption capacity once mobility restrictions ease; bridge credit and payroll support during acute disruptions prevent temporary furloughs from turning into permanent firm closures.
4. **Labour Force Re-Entry & Skill Resiliency Programs**: Because lockdown depressed Labour Participation Rates simultaneously with rising unemployment, active labour-market policies (re-skilling, portable social security across states for migrant workers) are essential to prevent discouraged-worker exit.
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")


def run_eda(
    data_path: Path = PROCESSED_DATA_PATH,
    figures_dir: Path = FIGURES_DIR,
    summary_path: Path = EDA_SUMMARY_PATH,
    policy_path: Path = POLICY_REPORT_PATH,
) -> dict[str, Any]:
    """Run all EDA computations, hypothesis tests, and figure exports."""
    configure_plot_style()
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = load_clean_data(data_path)

    pre_vals = df.loc[
        df["covid_phase"] == "Pre-Covid (May 2019-Feb 2020)", "unemployment_rate"
    ]
    lock_vals = df.loc[
        df["covid_phase"] == "Lockdown Shock (Apr-May 2020)", "unemployment_rate"
    ]
    _, mw_p = stats.mannwhitneyu(lock_vals, pre_vals, alternative="greater")

    plot_national_timeline(df, figures_dir)
    plot_covid_shock_distributions(df, figures_dir, mw_p)
    _, state_summary = plot_state_dumbbell(df, figures_dir)
    plot_state_month_heatmap(df, figures_dir)
    _, season_stats = plot_seasonal_and_area_patterns(df, figures_dir)
    plot_lpr_and_correlations(df, figures_dir)
    plot_macro_zone_and_volatility(df, figures_dir)
    _, cluster_df, best_k, best_sil = plot_state_clustering(df, figures_dir)

    summary = compute_statistical_summary(
        df, state_summary, season_stats, cluster_df, best_k, best_sil
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    write_policy_report(summary, policy_path)
    return summary


if __name__ == "__main__":
    eda_res = run_eda()
    print(
        f"EDA complete | Mean Unemp: {eda_res['overall_kpis']['overall_mean_unemployment']}% | "
        f"Lockdown Surge: +{eda_res['covid_impact']['percentage_point_surge']} pp"
    )
    print(f"Saved 8 figures to: {FIGURES_DIR}")
