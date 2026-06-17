import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import holidays

from sklearn.metrics import mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
from prophet import Prophet

from src.config import REPORTS_PATH, FIGURES_PATH, MODELS_PATH
from src.queries import fetch_daily_timeseries

# Configure plotting style
plt.style.use("ggplot")
plt.rcParams.update({"figure.figsize": (10, 6), "font.size": 11})

def calculate_mape(y_true, y_pred) -> float:
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    # Avoid division by zero
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def engineer_features(df_input: pd.DataFrame) -> pd.DataFrame:
    """
    Creates temporal, holiday, lag, and rolling features for the XGBoost model.
    """
    df = df_input.copy().sort_values("date")
    
    # 1. Temporal features
    df["dayofweek"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["year"] = df["date"].dt.year
    df["is_weekend"] = df["dayofweek"].isin([5, 6]).astype(int)
    
    # 2. Holiday feature
    us_holidays = holidays.US(years=df["date"].dt.year.unique().tolist())
    df["is_holiday"] = df["date"].apply(lambda x: 1 if x in us_holidays else 0)
    
    # 3. Lag features (previous patient volumes)
    # We use lag 1, 2, 7, 14
    df["lag_1"] = df["volume"].shift(1)
    df["lag_2"] = df["volume"].shift(2)
    df["lag_7"] = df["volume"].shift(7)
    df["lag_14"] = df["volume"].shift(14)
    
    # 4. Rolling average features (shifted by 1 to prevent data leakage)
    df["rolling_mean_7"] = df["volume"].shift(1).rolling(window=7).mean()
    df["rolling_mean_14"] = df["volume"].shift(1).rolling(window=14).mean()
    df["rolling_std_7"] = df["volume"].shift(1).rolling(window=7).std()
    
    return df

def train_prophet_model(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """
    Trains and evaluates a Prophet forecasting model.
    """
    print("  Training Prophet model...")
    # Prepare Prophet format (columns ds and y)
    prophet_train = train_df[["date", "volume"]].rename(columns={"date": "ds", "volume": "y"})
    
    # Instantiate Prophet and add standard US holidays
    model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
    model.add_country_holidays(country_name="US")
    
    # Fit the model
    model.fit(prophet_train)
    
    # Predict on test set
    prophet_test = test_df[["date"]].rename(columns={"date": "ds"})
    forecast = model.predict(prophet_test)
    
    predictions = forecast["yhat"].values
    return model, predictions

def train_xgboost_model(train_df: pd.DataFrame, test_df: pd.DataFrame, feature_cols: list):
    """
    Trains and evaluates an XGBoost Regressor model.
    """
    print("  Training XGBoost model...")
    
    X_train = train_df[feature_cols]
    y_train = train_df["volume"]
    X_test = test_df[feature_cols]
    
    # Instantiate and fit XGBoost Regressor
    model = XGBRegressor(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.05,
        random_state=42,
        subsample=0.8,
        colsample_bytree=0.8
    )
    model.fit(X_train, y_train)
    
    # Predict on test set
    predictions = model.predict(X_test)
    return model, predictions

def recursive_xgboost_forecast(model, history_df: pd.DataFrame, forecast_days: int, feature_cols: list) -> pd.DataFrame:
    """
    Runs a recursive multi-step forecasting loop for XGBoost since lag features 
    must be computed using prior model predictions.
    """
    working_df = history_df.copy().sort_values("date")
    last_date = working_df["date"].max()
    
    future_rows = []
    
    for i in range(1, forecast_days + 1):
        next_date = last_date + timedelta(days=i)
        
        # 1. Create a placeholder row with NaN volume
        next_row = pd.DataFrame({"date": [next_date], "volume": [np.nan]})
        working_df = pd.concat([working_df, next_row], ignore_index=True)
        
        # 2. Re-engineer features (this populates lags and rolling stats using the last rows)
        engineered = engineer_features(working_df)
        
        # 3. Pull features for the target prediction row
        target_row = engineered[engineered["date"] == next_date]
        X_next = target_row[feature_cols]
        
        # 4. Predict
        pred_val = float(model.predict(X_next)[0])
        pred_val = max(0.0, pred_val) # enforce non-negative patient count
        
        # 5. Fill prediction back into working_df so it can feed subsequent steps
        working_df.loc[working_df["date"] == next_date, "volume"] = pred_val
        
        future_rows.append({
            "date": next_date,
            "volume_predicted": pred_val
        })
        
    return pd.DataFrame(future_rows)

def run_forecasting_pipeline():
    print("[Forecasting] Starting Machine Learning Forecasting Pipeline...")
    
    # 1. Load Timeseries
    ts_df = fetch_daily_timeseries()
    if len(ts_df) < 180:
        raise ValueError(f"Insufficient historical data ({len(ts_df)} days) to train forecasting models.")
        
    print(f"[Forecasting] Loaded {len(ts_df)} days of historical daily aggregate completed appointments.")
    
    # 2. Chronological Split (reserve the last 60 days for testing)
    test_days = 60
    split_date = ts_df["date"].max() - timedelta(days=test_days)
    
    raw_train = ts_df[ts_df["date"] <= split_date]
    raw_test = ts_df[ts_df["date"] > split_date]
    
    print(f"  Training set span: {raw_train['date'].min().date()} to {raw_train['date'].max().date()} ({len(raw_train)} days)")
    print(f"  Testing set span: {raw_test['date'].min().date()} to {raw_test['date'].max().date()} ({len(raw_test)} days)")
    
    # 3. Feature Engineering for XGBoost
    # We run engineering on the full dataset, then split, to ensure lag features can span the boundary
    engineered_df = engineer_features(ts_df)
    # Drop rows at the beginning that have NaNs due to lag/rolling windows
    clean_engineered = engineered_df.dropna()
    
    train_eng = clean_engineered[clean_engineered["date"] <= split_date]
    test_eng = clean_engineered[clean_engineered["date"] > split_date]
    
    feature_cols = [
        "dayofweek", "month", "quarter", "is_weekend", "is_holiday",
        "lag_1", "lag_2", "lag_7", "lag_14", 
        "rolling_mean_7", "rolling_mean_14", "rolling_std_7"
    ]
    
    # 4. Train & Evaluate Prophet
    prophet_model, prophet_test_preds = train_prophet_model(raw_train, raw_test)
    
    # 5. Train & Evaluate XGBoost
    xgb_model, xgb_test_preds = train_xgboost_model(train_eng, test_eng, feature_cols)
    
    # Align target values for metrics (using test_eng to match XGBoost's dropped NaNs if any, 
    # but since test set is at the end, it should have all features populated)
    y_test_true = test_eng["volume"].values
    
    # 6. Compute Metrics
    # Prophet evaluation
    p_rmse = np.sqrt(mean_squared_error(y_test_true, prophet_test_preds))
    p_mae = mean_absolute_error(y_test_true, prophet_test_preds)
    p_mape = calculate_mape(y_test_true, prophet_test_preds)
    
    # XGBoost evaluation
    x_rmse = np.sqrt(mean_squared_error(y_test_true, xgb_test_preds))
    x_mae = mean_absolute_error(y_test_true, xgb_test_preds)
    x_mape = calculate_mape(y_test_true, xgb_test_preds)
    
    print(f"\n[Evaluation Metrics - Test Split]:")
    print(f"  Prophet: RMSE={p_rmse:.2f}, MAE={p_mae:.2f}, MAPE={p_mape:.2f}%")
    print(f"  XGBoost: RMSE={x_rmse:.2f}, MAE={x_mae:.2f}, MAPE={x_mape:.2f}%")
    
    # 7. Generate Comparison Plot
    plt.figure(figsize=(12, 6))
    plt.plot(test_eng["date"], y_test_true, label="Actual Inflow", color="#2c3e50", linewidth=2)
    plt.plot(test_eng["date"], prophet_test_preds, label=f"Prophet (MAPE: {p_mape:.1f}%)", color="#1f77b4", linestyle="--", linewidth=1.5)
    plt.plot(test_eng["date"], xgb_test_preds, label=f"XGBoost (MAPE: {x_mape:.1f}%)", color="#ff7f0e", linestyle="--", linewidth=1.5)
    plt.title("Model Validation Comparison (Last 60 Days)")
    plt.xlabel("Date")
    plt.ylabel("Completed Patient Inflow")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_PATH, "model_comparison.png"), dpi=150)
    plt.close()
    
    # ==========================================
    # FUTURE 30-DAY FORECASTING (Jan 2026)
    # ==========================================
    print("\nGenerating Future 30-Day Forecasts (Full Dataset Re-training)...")
    
    # 8. Re-train Models on COMPLETE dataset
    # Prophet full train
    full_prophet_train = ts_df[["date", "volume"]].rename(columns={"date": "ds", "volume": "y"})
    full_prophet_model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
    full_prophet_model.add_country_holidays(country_name="US")
    full_prophet_model.fit(full_prophet_train)
    
    # XGBoost full train
    full_xgb_train = clean_engineered
    full_xgb_model = XGBRegressor(n_estimators=150, max_depth=5, learning_rate=0.05, random_state=42)
    full_xgb_model.fit(full_xgb_train[feature_cols], full_xgb_train["volume"])
    
    # Save the models
    os.makedirs(MODELS_PATH, exist_ok=True)
    with open(os.path.join(MODELS_PATH, "prophet_model.pkl"), "wb") as f:
        pickle.dump(full_prophet_model, f)
        
    full_xgb_model.save_model(os.path.join(MODELS_PATH, "xgboost_model.json"))
    print(f"  Saved trained models to: {MODELS_PATH}")
    
    # 9. Create 30-day Future Horizon (2026-01-01 to 2026-01-30)
    forecast_days = 30
    future_start = ts_df["date"].max() + timedelta(days=1)
    
    # Prophet Forecast
    future_df_prophet = full_prophet_model.make_future_dataframe(periods=forecast_days, freq="D")
    future_preds_prophet = full_prophet_model.predict(future_df_prophet)
    # Slice only the future portion
    future_preds_prophet = future_preds_prophet[future_preds_prophet["ds"] >= future_start]
    
    # XGBoost Forecast (Requires recursive feature construction)
    xgb_future_df = recursive_xgboost_forecast(full_xgb_model, ts_df, forecast_days, feature_cols)
    
    # 10. Generate Future Forecast Visualization
    plt.figure(figsize=(12, 6))
    
    # Plot last 30 days of history
    history_slice = ts_df.tail(30)
    plt.plot(history_slice["date"], history_slice["volume"], label="Historical Inflow", color="#2c3e50", linewidth=2)
    
    # Plot future predictions
    plt.plot(future_preds_prophet["ds"], future_preds_prophet["yhat"], label="Prophet Future Forecast", color="#1f77b4", marker='o', linestyle="-")
    plt.plot(xgb_future_df["date"], xgb_future_df["volume_predicted"], label="XGBoost Future Forecast", color="#ff7f0e", marker='x', linestyle="-")
    
    plt.title("Future 30-Day Patient Inflow Forecast (January 2026)")
    plt.xlabel("Date")
    plt.ylabel("Completed Patient Inflow")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_PATH, "future_forecast.png"), dpi=150)
    plt.close()
    
    # 11. Generate Forecast Report
    report_file_path = os.path.join(REPORTS_PATH, "forecast_report.md")
    
    # Prepare comparison table
    forecast_table = "| Date | Prophet Forecast | XGBoost Forecast | Variance (P - X) |\n| :--- | :---: | :---: | :---: |\n"
    for idx in range(forecast_days):
        p_row = future_preds_prophet.iloc[idx]
        x_row = xgb_future_df.iloc[idx]
        p_val = max(0, float(p_row["yhat"]))
        x_val = float(x_row["volume_predicted"])
        diff = p_val - x_val
        forecast_table += f"| {x_row['date'].strftime('%Y-%m-%d')} | {p_val:.1f} | {x_val:.1f} | {diff:+.1f} |\n"
        
    report_markdown = f"""# Patient Inflow Forecasting Report
Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

This report covers the machine learning demand forecasting pipeline, comparing the statistical time-series model **Prophet** against a tree-based regressor **XGBoost**.

---

## 1. Model Validation and Performance Comparison
We validated our models chronologically by training on the first 33 months of data and testing on the final 60 days of history.

![Model Validation Comparison](figures/model_comparison.png)

### Performance Metrics:
| Model | RMSE (Lower is Better) | MAE (Lower is Better) | MAPE (Lower is Better) |
| :--- | :---: | :---: | :---: |
| **Prophet** | {p_rmse:.2f} | {p_mae:.2f} | {p_mape:.2f}% |
| **XGBoost Regressor** | {x_rmse:.2f} | {x_mae:.2f} | {x_mape:.2f}% |

### Key Observations:
- **Prophet** excels at capturing weekly and yearly seasonality, including structural changes during holidays.
- **XGBoost** leverages lag features (e.g., patient counts 1 day and 7 days ago) to adapt rapidly to short-term changes, but its performance in recursive multi-step forecasting can be subject to error propagation.

---

## 2. Future 30-Day Forecast (January 2026)
Both models were retrained on the complete 3-year historical dataset to generate predictions for the next 30 days.

![Future Forecast](figures/future_forecast.png)

### Forecast Table:
{forecast_table}

---
*End of Report.*
"""
    with open(report_file_path, "w", encoding="utf-8") as f:
        f.write(report_markdown)
        
    print(f"[Forecasting] ML pipeline run complete. Report saved to: {REPORTS_PATH}")
    return xgb_future_df

if __name__ == "__main__":
    run_forecasting_pipeline()
