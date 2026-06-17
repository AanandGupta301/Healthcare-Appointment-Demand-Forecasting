# Patient Inflow Forecasting Report
Generated on: 2026-06-17 12:38:06

This report covers the machine learning demand forecasting pipeline, comparing the statistical time-series model **Prophet** against a tree-based regressor **XGBoost**.

---

## 1. Model Validation and Performance Comparison
We validated our models chronologically by training on the first 33 months of data and testing on the final 60 days of history.

![Model Validation Comparison](figures/model_comparison.png)

### Performance Metrics:
| Model | RMSE (Lower is Better) | MAE (Lower is Better) | MAPE (Lower is Better) |
| :--- | :---: | :---: | :---: |
| **Prophet** | 6.25 | 5.09 | 41.80% |
| **XGBoost Regressor** | 6.67 | 4.78 | 17.06% |

### Key Observations:
- **Prophet** excels at capturing weekly and yearly seasonality, including structural changes during holidays.
- **XGBoost** leverages lag features (e.g., patient counts 1 day and 7 days ago) to adapt rapidly to short-term changes, but its performance in recursive multi-step forecasting can be subject to error propagation.

---

## 2. Future 30-Day Forecast (January 2026)
Both models were retrained on the complete 3-year historical dataset to generate predictions for the next 30 days.

![Future Forecast](figures/future_forecast.png)

### Forecast Table:
| Date | Prophet Forecast | XGBoost Forecast | Variance (P - X) |
| :--- | :---: | :---: | :---: |
| 2026-01-01 | 47.8 | 51.7 | -3.9 |
| 2026-01-02 | 40.3 | 42.7 | -2.4 |
| 2026-01-03 | 15.0 | 6.5 | +8.5 |
| 2026-01-04 | 10.9 | 2.4 | +8.5 |
| 2026-01-05 | 51.5 | 58.3 | -6.9 |
| 2026-01-06 | 49.0 | 47.6 | +1.4 |
| 2026-01-07 | 46.7 | 46.1 | +0.6 |
| 2026-01-08 | 45.5 | 49.6 | -4.1 |
| 2026-01-09 | 40.5 | 43.1 | -2.6 |
| 2026-01-10 | 15.2 | 6.3 | +8.9 |
| 2026-01-11 | 10.9 | 1.7 | +9.3 |
| 2026-01-12 | 51.4 | 58.5 | -7.1 |
| 2026-01-13 | 48.8 | 45.4 | +3.4 |
| 2026-01-14 | 46.4 | 46.6 | -0.2 |
| 2026-01-15 | 45.2 | 45.9 | -0.7 |
| 2026-01-16 | 40.2 | 42.3 | -2.2 |
| 2026-01-17 | 14.8 | 5.9 | +8.9 |
| 2026-01-18 | 10.5 | 1.6 | +8.9 |
| 2026-01-19 | 51.3 | 60.0 | -8.7 |
| 2026-01-20 | 48.5 | 43.3 | +5.2 |
| 2026-01-21 | 46.2 | 44.1 | +2.0 |
| 2026-01-22 | 45.0 | 37.4 | +7.6 |
| 2026-01-23 | 40.1 | 41.1 | -1.0 |
| 2026-01-24 | 14.8 | 6.4 | +8.4 |
| 2026-01-25 | 10.7 | 2.5 | +8.2 |
| 2026-01-26 | 51.3 | 54.0 | -2.7 |
| 2026-01-27 | 48.9 | 45.3 | +3.7 |
| 2026-01-28 | 46.7 | 45.9 | +0.8 |
| 2026-01-29 | 45.7 | 43.9 | +1.8 |
| 2026-01-30 | 40.9 | 38.5 | +2.4 |


---
*End of Report.*
