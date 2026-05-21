"""
Predictive Trend Forecasting Model
===================================
Supports: Linear Regression, Polynomial Regression,
          Exponential Smoothing, Moving Average
Includes: Data preprocessing, model evaluation, and visualization
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# 1. SAMPLE DATASETS
# ─────────────────────────────────────────────

DATASETS = {
    "sales": {
        "label": "Monthly Sales Revenue ($K)",
        "unit": "$K",
        "data": [110,118,132,124,138,145,130,155,162,148,170,158,
                 175,182,168,195,188,202,215,198,220,210,228,235],
    },
    "temperature": {
        "label": "Avg Monthly Temperature (°C)",
        "unit": "°C",
        "data": [3,4,7,12,17,22,25,24,20,14,8,4,
                 4,5,8,13,18,23,26,25,21,15,9,5],
    },
    "users": {
        "label": "Active App Users (K)",
        "unit": "K",
        "data": [52,61,68,78,89,101,115,128,142,160,175,192,
                 210,232,258,281,305,332,362,395,430,468,510,556],
    },
    "energy": {
        "label": "Energy Consumption (MWh)",
        "unit": "MWh",
        "data": [340,325,310,280,260,240,235,240,265,295,320,345,
                 338,322,308,278,258,238,232,237,262,292,318,342],
    },
}


# ─────────────────────────────────────────────
# 2. DATA PREPROCESSING
# ─────────────────────────────────────────────

def load_and_preprocess(values: list, freq: str = "MS") -> pd.DataFrame:
    """
    Build a DataFrame from a list of values, apply cleaning steps:
      - Forward-fill short gaps
      - Interpolate longer gaps
      - IQR-based outlier capping
      - Feature engineering (lag, rolling stats, calendar dummies)
    """
    start = "2022-01-01"
    idx = pd.date_range(start=start, periods=len(values), freq=freq)
    df = pd.DataFrame({"value": values}, index=idx)

    print(f"  Raw shape : {df.shape}")

    # --- Missing value handling ---
    df["value"] = df["value"].ffill(limit=3)
    df["value"] = df["value"].interpolate(method="linear")

    # --- Outlier capping (IQR) ---
    Q1, Q3 = df["value"].quantile(0.25), df["value"].quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    outliers = ((df["value"] < lower) | (df["value"] > upper)).sum()
    df["value"] = df["value"].clip(lower=lower, upper=upper)
    print(f"  Outliers capped : {outliers}")

    # --- Feature engineering ---
    df["t"]         = np.arange(len(df))
    df["lag_1"]     = df["value"].shift(1)
    df["lag_3"]     = df["value"].shift(3)
    df["lag_12"]    = df["value"].shift(12)
    df["roll_mean"] = df["value"].rolling(3, min_periods=1).mean()
    df["roll_std"]  = df["value"].rolling(3, min_periods=1).std().fillna(0)
    df["month"]     = df.index.month
    df["quarter"]   = df.index.quarter
    df.dropna(inplace=True)

    print(f"  Clean shape: {df.shape}")
    return df


# ─────────────────────────────────────────────
# 3. MODELS
# ─────────────────────────────────────────────

def fit_linear(X_train, y_train, X_all):
    model = LinearRegression()
    model.fit(X_train.reshape(-1, 1), y_train)
    return model.predict(X_all.reshape(-1, 1))


def fit_polynomial(X_train, y_train, X_all, degree=2):
    model = Pipeline([
        ("poly", PolynomialFeatures(degree=degree)),
        ("lr",   LinearRegression()),
    ])
    model.fit(X_train.reshape(-1, 1), y_train)
    return model.predict(X_all.reshape(-1, 1))


def fit_exp_smoothing(y_series, alpha=0.25):
    smoothed = [y_series[0]]
    for val in y_series[1:]:
        smoothed.append(alpha * val + (1 - alpha) * smoothed[-1])
    return np.array(smoothed)


def fit_moving_average(y_series, window=4):
    return (
        pd.Series(y_series)
        .rolling(window, min_periods=1)
        .mean()
        .to_numpy()
    )


def run_model(name: str, X_t: np.ndarray, y: np.ndarray, X_all: np.ndarray):
    if name == "linear":
        return fit_linear(X_t, y, X_all)
    elif name == "polynomial":
        return fit_polynomial(X_t, y, X_all)
    elif name == "exp_smoothing":
        fitted = fit_exp_smoothing(y)
        slope  = (fitted[-1] - fitted[-4]) / 3
        extra  = [fitted[-1] + slope * (i + 1)
                  for i in range(len(X_all) - len(y))]
        return np.concatenate([fitted, extra])
    elif name == "moving_average":
        fitted = fit_moving_average(y)
        buf    = list(y[-4:])
        extra  = []
        for _ in range(len(X_all) - len(y)):
            nxt = np.mean(buf[-4:])
            extra.append(nxt)
            buf.append(nxt)
        return np.concatenate([fitted, extra])
    else:
        raise ValueError(f"Unknown model: {name}")


# ─────────────────────────────────────────────
# 4. EVALUATION
# ─────────────────────────────────────────────

def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return {"MAE": mae, "RMSE": rmse, "R²": r2, "MAPE %": mape}


def cross_validate(X_t: np.ndarray, y: np.ndarray, model_name: str, n_splits=3):
    tscv   = TimeSeriesSplit(n_splits=n_splits)
    scores = []
    for train_idx, val_idx in tscv.split(X_t):
        X_tr, X_val = X_t[train_idx], X_t[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]
        pred = run_model(model_name, X_tr, y_tr, X_val)
        scores.append(mean_absolute_error(y_val, pred))
    return np.mean(scores), np.std(scores)


# ─────────────────────────────────────────────
# 5. FORECASTING
# ─────────────────────────────────────────────

def forecast_ahead(
    model_name: str,
    X_t: np.ndarray,
    y: np.ndarray,
    horizon: int,
    std_resid: float,
):
    X_future = np.arange(len(y), len(y) + horizon, dtype=float)
    X_all    = np.concatenate([X_t, X_future])
    preds    = run_model(model_name, X_t, y, X_all)

    fitted   = preds[:len(y)]
    forecast = preds[len(y):]

    ci_upper = [f + 1.96 * std_resid * (1 + 0.05 * i) for i, f in enumerate(forecast)]
    ci_lower = [f - 1.96 * std_resid * (1 + 0.05 * i) for i, f in enumerate(forecast)]

    return fitted, forecast, np.array(ci_upper), np.array(ci_lower)


# ─────────────────────────────────────────────
# 6. VISUALIZATION
# ─────────────────────────────────────────────

COLORS = {
    "hist":    "#3266ad",
    "fitted":  "#1d9e75",
    "forecast":"#e08c00",
    "ci":      "#e08c00",
    "resid":   "#d85a30",
}


def plot_results(
    df: pd.DataFrame,
    fitted: np.ndarray,
    forecast: np.ndarray,
    ci_upper: np.ndarray,
    ci_lower: np.ndarray,
    metrics: dict,
    dataset_label: str,
    model_name: str,
    horizon: int,
):
    n    = len(df)
    hist = df["value"].values
    t    = df.index

    last_date  = t[-1]
    freq       = pd.infer_freq(t) or "MS"
    future_idx = pd.date_range(start=last_date, periods=horizon + 1, freq=freq)[1:]
    residuals  = hist - fitted

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(
        f"Predictive Forecast  ·  {dataset_label}  ·  {model_name.replace('_',' ').title()}",
        fontsize=14, fontweight="bold", y=0.98,
    )
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

    # Panel 1: Forecast
    ax1 = fig.add_subplot(gs[0:2, :])
    ax1.plot(t, hist,   color=COLORS["hist"],   lw=2,   label="Historical", zorder=3)
    ax1.plot(t, fitted, color=COLORS["fitted"], lw=2,   label="Fitted",     zorder=4)
    ax1.plot(future_idx, forecast,
             color=COLORS["forecast"], lw=2.5, linestyle="--", label="Forecast", zorder=5)
    ax1.fill_between(future_idx, ci_lower, ci_upper,
                     color=COLORS["ci"], alpha=0.15, label="95% CI")
    ax1.axvline(x=last_date, color="gray", linestyle=":", lw=1.2, alpha=0.7)
    ax1.set_ylabel(dataset_label, fontsize=11)
    ax1.legend(fontsize=10, loc="upper left")
    ax1.set_title("Trend & Forecast", fontsize=12)
    ax1.grid(axis="y", alpha=0.2)
    ax1.tick_params(axis="x", rotation=20)

    # Panel 2: Residuals
    ax2 = fig.add_subplot(gs[2, 0])
    ax2.scatter(range(n), residuals, color=COLORS["resid"], s=28, alpha=0.75, zorder=3)
    ax2.axhline(0, color="gray", lw=1.2, linestyle="--")
    ax2.set_title("Residuals", fontsize=12)
    ax2.set_xlabel("Time index", fontsize=10)
    ax2.set_ylabel("Error", fontsize=10)
    ax2.grid(alpha=0.2)

    # Panel 3: Metrics table
    ax3 = fig.add_subplot(gs[2, 1])
    ax3.axis("off")
    header = ["Metric", "Value", "Interpretation"]
    interp = {
        "MAE":    "avg abs error",
        "RMSE":   "penalises large errors",
        "R²":     "1.0 = perfect fit",
        "MAPE %": "% error (scale-free)",
    }
    rows = [[k, f"{v:.3f}", interp[k]] for k, v in metrics.items()]
    tbl  = ax3.table(
        cellText=rows, colLabels=header,
        cellLoc="center", loc="center",
        bbox=[0, 0, 1, 1],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#dddddd")
        if r == 0:
            cell.set_facecolor("#3266ad")
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f4f7fc")
    ax3.set_title("Accuracy Metrics (holdout set)", fontsize=12, pad=12)

    plt.savefig("forecast_results.png", dpi=150, bbox_inches="tight")
    print("\n  Plot saved → forecast_results.png")
    plt.show()


# ─────────────────────────────────────────────
# 7. MAIN PIPELINE
# ─────────────────────────────────────────────

def run_pipeline(
    dataset_key:  str   = "sales",
    model_name:   str   = "linear",
    horizon:      int   = 6,
    holdout_frac: float = 0.2,
):
    print("=" * 55)
    print(f"  Dataset : {dataset_key}")
    print(f"  Model   : {model_name}")
    print(f"  Horizon : {horizon} periods")
    print("=" * 55)

    print("\n[1] Preprocessing …")
    ds  = DATASETS[dataset_key]
    df  = load_and_preprocess(ds["data"])
    y   = df["value"].values
    X_t = df["t"].values.astype(float)

    split   = int(len(y) * (1 - holdout_frac))
    X_train = X_t[:split];  y_train = y[:split]
    X_test  = X_t[split:];  y_test  = y[split:]
    print(f"\n[2] Train size: {split}  |  Test size: {len(y_test)}")

    print("\n[3] Time-series cross-validation …")
    cv_mae, cv_std = cross_validate(X_t, y, model_name)
    print(f"  CV MAE: {cv_mae:.2f} ± {cv_std:.2f}")

    print("\n[4] Fitting model …")
    std_train = np.std(y_train - run_model(model_name, X_train, y_train, X_train))
    fitted_all, forecast, ci_up, ci_lo = forecast_ahead(
        model_name, X_train, y_train, horizon, std_resid=std_train,
    )
    test_pred = run_model(model_name, X_train, y_train, X_test)
    metrics   = evaluate(y_test, test_pred)

    print("\n[5] Evaluation metrics (holdout set):")
    for k, v in metrics.items():
        print(f"  {k:8s} = {v:.4f}")

    std_all = np.std(y - run_model(model_name, X_t, y, X_t))
    fitted_plot, forecast_plot, ci_up_plot, ci_lo_plot = forecast_ahead(
        model_name, X_t, y, horizon, std_resid=std_all,
    )

    print("\n[6] Generating plots …")
    plot_results(
        df, fitted_plot, forecast_plot, ci_up_plot, ci_lo_plot,
        metrics, ds["label"], model_name, horizon,
    )

    print("\nDone.")
    return {
        "df": df, "fitted": fitted_plot,
        "forecast": forecast_plot,
        "ci_upper": ci_up_plot, "ci_lower": ci_lo_plot,
        "metrics": metrics,
    }


# ─────────────────────────────────────────────
# 8. ENTRY POINT  —  edit these to experiment
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # Available datasets : "sales" | "temperature" | "users" | "energy"
    # Available models   : "linear" | "polynomial" | "exp_smoothing" | "moving_average"

    results = run_pipeline(
        dataset_key = "sales",
        model_name  = "polynomial",
        horizon     = 6,
    )
