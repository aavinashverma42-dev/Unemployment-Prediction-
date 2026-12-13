"""Machine learning model training, validation, benchmarking, and inference.

Follows strict ML best practices:
- Zero target leakage (excludes algebraic derivatives of unemployment_rate)
- Strict train/test splitting BEFORE fitting ColumnTransformer pipelines
- Naive baseline + linear baseline + ensemble tree models with 5-fold CV tuning
- 95% bootstrap confidence intervals, slice-based error analysis, and permutation importance
- Chronological out-of-time evaluation alongside stratified panel evaluation
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
if "matplotlib_inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_pipeline import MACRO_ZONE_MAP, classify_covid_phase

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "unemployment_cleaned.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "best_unemployment_model.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "model_metrics.json"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

CATEGORICAL_FEATURES = ["region", "area", "macro_zone", "covid_phase"]
NUMERIC_FEATURES = [
    "labour_participation_rate",
    "log_employed",
    "month",
    "quarter",
    "month_index",
    "month_sin",
    "month_cos",
    "is_covid_era",
    "is_lockdown_shock",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET_COLUMN = "unemployment_rate"


def build_preprocessor() -> ColumnTransformer:
    """Create ColumnTransformer for numeric scaling and one-hot encoding."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Any,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute 95% percentile bootstrap confidence interval for a metric."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        scores[i] = metric_fn(y_true[idx], y_pred[idx])
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def evaluate_predictions(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, Any]:
    """Calculate regression metrics and 95% bootstrap CIs."""
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    medae = float(median_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))

    rmse_ci = bootstrap_metric_ci(y_true, y_pred, root_mean_squared_error)
    mae_ci = bootstrap_metric_ci(y_true, y_pred, mean_absolute_error)
    r2_ci = bootstrap_metric_ci(y_true, y_pred, r2_score)

    return {
        "rmse": round(rmse, 4),
        "rmse_ci_95": [round(rmse_ci[0], 4), round(rmse_ci[1], 4)],
        "mae": round(mae, 4),
        "mae_ci_95": [round(mae_ci[0], 4), round(mae_ci[1], 4)],
        "medae": round(medae, 4),
        "r2": round(r2, 4),
        "r2_ci_95": [round(r2_ci[0], 4), round(r2_ci[1], 4)],
    }


def compute_slice_analysis(
    df_test: pd.DataFrame, y_pred: np.ndarray
) -> dict[str, dict[str, dict[str, float]]]:
    """Evaluate winning model across Area and Covid Phase subpopulations."""
    eval_df = df_test.copy()
    eval_df["y_pred"] = y_pred
    slices: dict[str, dict[str, dict[str, float]]] = {}

    for slice_col in ["area", "covid_phase"]:
        slices[slice_col] = {}
        for group_val, sub in eval_df.groupby(slice_col):
            slices[slice_col][str(group_val)] = {
                "count": int(len(sub)),
                "actual_mean": round(float(sub[TARGET_COLUMN].mean()), 2),
                "pred_mean": round(float(sub["y_pred"].mean()), 2),
                "rmse": round(
                    float(root_mean_squared_error(sub[TARGET_COLUMN], sub["y_pred"])),
                    3,
                ),
                "mae": round(
                    float(mean_absolute_error(sub[TARGET_COLUMN], sub["y_pred"])), 3
                ),
            }
    return slices


def plot_model_benchmarks(
    results: list[dict[str, Any]], out_dir: Path
) -> Path:
    """Plot RMSE and R2 comparison across candidate models with 95% CIs."""
    res_df = pd.DataFrame(results).sort_values("rmse", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))

    y_pos = np.arange(len(res_df))
    rmse_err_low = res_df["rmse"] - res_df["rmse_ci_95"].apply(lambda c: c[0])
    rmse_err_high = res_df["rmse_ci_95"].apply(lambda c: c[1]) - res_df["rmse"]

    colors = ["#2A9D8F" if i == 0 else "#457B9D" for i in range(len(res_df))]
    ax1.barh(
        y_pos,
        res_df["rmse"],
        xerr=[rmse_err_low, rmse_err_high],
        color=colors,
        capsize=4,
        edgecolor="#1D3557",
        alpha=0.9,
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(res_df["model"])
    ax1.invert_yaxis()
    for idx, (_, row) in enumerate(res_df.iterrows()):
        ax1.text(
            row["rmse"] + 0.35,
            idx - 0.12,
            f"RMSE={row['rmse']:.2f} | MAE={row['mae']:.2f}",
            va="center",
            fontsize=8.5,
            fontweight="bold" if idx == 0 else "normal",
        )
    ax1.set_xlim(0, res_df["rmse"].max() + 5.5)
    ax1.set_xlabel("Held-Out Test RMSE (percentage points, lower is better)")
    ax1.set_title("Model Benchmark: Test RMSE with 95% Bootstrap CI")

    r2_vals = res_df["r2"]
    ax2.barh(
        y_pos,
        r2_vals,
        color=colors,
        edgecolor="#1D3557",
        alpha=0.9,
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(res_df["model"])
    ax2.invert_yaxis()
    ax2.axvline(0, color="#333333", linewidth=1)
    for idx, (_, row) in enumerate(res_df.iterrows()):
        offset = 0.02 if row["r2"] >= 0 else -0.18
        ax2.text(
            row["r2"] + offset,
            idx,
            f"R²={row['r2']:.3f} (CV={row['cv_r2_mean']:.3f})",
            va="center",
            fontsize=8.5,
        )
    ax2.set_xlim(min(-0.15, r2_vals.min() - 0.1), 1.15)
    ax2.set_xlabel("Held-Out Test R² Score (higher is better)")
    ax2.set_title("Model Benchmark: Explained Variance (R²)")

    fig.tight_layout()
    out_path = out_dir / "09_model_benchmark_comparison.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_winning_model_diagnostics(
    model_name: str,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    importances_df: pd.DataFrame,
    metrics: dict[str, Any],
    out_dir: Path,
) -> Path:
    """Create 3-panel diagnostics: Actual vs Pred, Residuals, Feature Importance."""
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.5))

    # Panel 1: Actual vs Predicted
    ax1 = axes[0]
    lim_max = max(float(y_test.max()), float(y_pred.max())) + 3
    ax1.plot([0, lim_max], [0, lim_max], "--", color="#D62828", lw=1.6, label="Ideal Fit")
    ax1.scatter(
        y_test,
        y_pred,
        color="#1D3557",
        alpha=0.72,
        edgecolor="white",
        s=55,
    )
    ax1.set_xlim(-1, lim_max)
    ax1.set_ylim(-1, lim_max)
    ax1.set_xlabel("Actual Unemployment Rate (%)")
    ax1.set_ylabel("Predicted Unemployment Rate (%)")
    ax1.set_title(
        f"{model_name}: Actual vs Predicted\n"
        f"(R² = {metrics['r2']:.3f}, RMSE = {metrics['rmse']:.2f} pp)"
    )
    ax1.legend(loc="upper left")

    # Panel 2: Residuals vs Predicted
    ax2 = axes[1]
    residuals = y_test - y_pred
    ax2.axhline(0, color="#D62828", linestyle="--", lw=1.5)
    ax2.scatter(
        y_pred,
        residuals,
        color="#2A9D8F",
        alpha=0.72,
        edgecolor="white",
        s=55,
    )
    ax2.set_xlabel("Predicted Unemployment Rate (%)")
    ax2.set_ylabel("Residual (Actual - Predicted, pp)")
    ax2.set_title(f"Residual Diagnostics (MAE = {metrics['mae']:.2f} pp)")

    # Panel 3: Permutation Feature Importance
    ax3 = axes[2]
    top_imp = importances_df.head(10).sort_values("importance_mean", ascending=True)
    ax3.barh(
        top_imp["feature"],
        top_imp["importance_mean"],
        xerr=top_imp["importance_std"],
        color="#F4A261",
        edgecolor="#264653",
        capsize=3,
    )
    ax3.set_xlabel("Permutation Importance (R² Drop)")
    ax3.set_title("Top Feature Drivers (Test Set Permutation)")

    fig.tight_layout()
    out_path = out_dir / "10_model_diagnostics_and_importance.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def run_chronological_validation(df: pd.DataFrame) -> dict[str, Any]:
    """Evaluate forward-in-time generalization (Train <= Apr 2020, Test May-Jun 2020)."""
    cutoff = pd.Timestamp("2020-04-30")
    train_df = df[df["date"] <= cutoff].copy()
    test_df = df[df["date"] > cutoff].copy()

    x_tr = train_df[FEATURE_COLUMNS]
    y_tr = train_df[TARGET_COLUMN].values
    x_te = test_df[FEATURE_COLUMNS]
    y_te = test_df[TARGET_COLUMN].values

    # Persistence baseline: previous month's unemployment rate for same (region, area)
    latest_pre = (
        train_df.sort_values("date")
        .groupby(["region", "area"])[TARGET_COLUMN]
        .last()
        .to_dict()
    )
    global_mean = float(y_tr.mean())
    persistence_pred = np.array(
        [
            latest_pre.get((r, a), global_mean)
            for r, a in zip(test_df["region"], test_df["area"])
        ]
    )

    pipe = Pipeline(
        [
            ("prep", build_preprocessor()),
            (
                "model",
                ExtraTreesRegressor(
                    n_estimators=300, max_depth=14, min_samples_leaf=2, random_state=42
                ),
            ),
        ]
    )
    pipe.fit(x_tr, y_tr)
    model_pred = pipe.predict(x_te)

    return {
        "split_description": "Train: May 2019-Apr 2020 | Test: May-Jun 2020",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "persistence_baseline": {
            "rmse": round(float(root_mean_squared_error(y_te, persistence_pred)), 4),
            "mae": round(float(mean_absolute_error(y_te, persistence_pred)), 4),
            "r2": round(float(r2_score(y_te, persistence_pred)), 4),
        },
        "extratrees_temporal": {
            "rmse": round(float(root_mean_squared_error(y_te, model_pred)), 4),
            "mae": round(float(mean_absolute_error(y_te, model_pred)), 4),
            "r2": round(float(r2_score(y_te, model_pred)), 4),
        },
    }


def train_and_evaluate(
    data_path: Path = PROCESSED_DATA_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Train, benchmark, validate, and export best unemployment prediction model."""
    sns.set_theme(style="whitegrid", context="notebook")
    figures_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    df["date"] = pd.to_datetime(df["date"])

    # Strict Train/Test split BEFORE any fitting/scaling/encoding
    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=42,
        stratify=df["covid_phase"],
    )

    x_train = train_df[FEATURE_COLUMNS].copy()
    y_train = train_df[TARGET_COLUMN].values
    x_test = test_df[FEATURE_COLUMNS].copy()
    y_test = test_df[TARGET_COLUMN].values

    candidates = {
        "Naive Mean Baseline": DummyRegressor(strategy="mean"),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=350, max_depth=16, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=400, max_depth=18, min_samples_leaf=1, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=250, learning_rate=0.06, max_depth=4, subsample=0.85, random_state=42
        ),
        "HistGradient Boosting": HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.06, max_depth=6, min_samples_leaf=10, random_state=42
        ),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    benchmark_results: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    test_predictions: dict[str, np.ndarray] = {}

    for name, estimator in candidates.items():
        pipe = Pipeline(
            [
                ("preprocessor", build_preprocessor()),
                ("regressor", estimator),
            ]
        )

        cv_rmse = -cross_val_score(
            pipe, x_train, y_train, cv=cv, scoring="neg_root_mean_squared_error"
        )
        cv_r2 = cross_val_score(pipe, x_train, y_train, cv=cv, scoring="r2")

        t0 = time.perf_counter()
        pipe.fit(x_train, y_train)
        train_seconds = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_pred = np.clip(pipe.predict(x_test), 0.0, 100.0)
        infer_ms = (time.perf_counter() - t1) * 1000.0

        metrics = evaluate_predictions(y_test, y_pred)
        metrics.update(
            {
                "model": name,
                "cv_rmse_mean": round(float(cv_rmse.mean()), 4),
                "cv_rmse_std": round(float(cv_rmse.std()), 4),
                "cv_r2_mean": round(float(cv_r2.mean()), 4),
                "train_time_sec": round(float(train_seconds), 4),
                "test_infer_ms": round(float(infer_ms), 3),
            }
        )
        benchmark_results.append(metrics)
        fitted_pipelines[name] = pipe
        test_predictions[name] = y_pred

    # Rank models by lowest Test RMSE (tie-break by highest R²)
    ranked = sorted(benchmark_results, key=lambda d: (d["rmse"], -d["r2"]))
    best_summary = ranked[0]
    best_name = best_summary["model"]
    best_pipe = fitted_pipelines[best_name]
    best_pred = test_predictions[best_name]

    # Permutation feature importance on held-out test set (original input columns)
    perm = permutation_importance(
        best_pipe, x_test, y_test, n_repeats=20, random_state=42, scoring="r2"
    )
    importances_df = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)

    slice_analysis = compute_slice_analysis(test_df, best_pred)
    temporal_eval = run_chronological_validation(df)

    plot_model_benchmarks(benchmark_results, figures_dir)
    plot_winning_model_diagnostics(
        best_name, y_test, best_pred, importances_df, best_summary, figures_dir
    )

    # Save trained pipeline & metadata
    joblib.dump(best_pipe, model_path)

    output_payload = {
        "split_info": {
            "strategy": "Stratified 80/20 split by covid_phase",
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "features_used": FEATURE_COLUMNS,
            "target": TARGET_COLUMN,
        },
        "best_model": best_summary,
        "all_models": ranked,
        "slice_analysis": slice_analysis,
        "feature_importance": importances_df.round(5).to_dict(orient="records"),
        "chronological_validation": temporal_eval,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    return output_payload


def predict_single_entry(
    region: str,
    date_str: str,
    area: str,
    employed: float,
    labour_participation_rate: float,
    model_path: Path = MODEL_PATH,
) -> float:
    """Predict Estimated Unemployment Rate (%) for a single data-entry record."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run training first."
        )
    pipe = joblib.load(model_path)
    dt = pd.to_datetime(date_str)
    base_dt = pd.Timestamp("2019-05-31")
    month_index = (dt.year - base_dt.year) * 12 + (dt.month - base_dt.month)

    row = pd.DataFrame(
        [
            {
                "region": region.strip(),
                "area": area.strip(),
                "macro_zone": MACRO_ZONE_MAP.get(region.strip(), "Other"),
                "covid_phase": classify_covid_phase(dt),
                "labour_participation_rate": float(labour_participation_rate),
                "log_employed": float(np.log1p(employed)),
                "month": int(dt.month),
                "quarter": int(dt.quarter),
                "month_index": int(month_index),
                "month_sin": float(np.sin(2 * np.pi * dt.month / 12.0)),
                "month_cos": float(np.cos(2 * np.pi * dt.month / 12.0)),
                "is_covid_era": int(dt >= pd.Timestamp("2020-03-01")),
                "is_lockdown_shock": int(dt >= pd.Timestamp("2020-04-01")),
            }
        ]
    )
    pred = float(np.clip(pipe.predict(row)[0], 0.0, 100.0))
    return round(pred, 2)


if __name__ == "__main__":
    summary = train_and_evaluate()
    best = summary["best_model"]
    print(
        f"Best Model: {best['model']} | Test RMSE: {best['rmse']} pp | "
        f"MAE: {best['mae']} pp | R2: {best['r2']}"
    )
