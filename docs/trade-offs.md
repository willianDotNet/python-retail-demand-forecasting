# Engineering and Modeling Trade-offs

| Decision | Alternative Considered | Choice Adopted | Rationale and Impact |
| --- | --- | --- | --- |
| **Selection metric** | Traditional MAPE | **WAPE + MAE + RMSE by category** | Days with `units_sold = 0` (e.g., during stockout `stockout_flag=True`) break MAPE. WAPE is stable and reflects aggregate error in unit volume. |
| **Primary ML model** | Per-series ARIMA/ETS only or Deep Learning (TFT/DeepAR) | **Global `HistGradientBoostingRegressor` + `StatsmodelsETSModel` + `SeasonalNaiveBaseline` (+ optional `XGBoost`)** | A global tree model shares promotion and day-of-week patterns across SKUs and stores with moderate history (180 days), while ETS and Baseline provide an honest, interpretable statistical reference. |
| **Stockout handling (`stockout_flag`)** | Ignoring stockouts or imputing latent demand with complex heuristics | **Lagged causal features (`stockout_rate_7d/14d`, `uncensored_mean_14d`)** | Allows the model to recognize recent censoring periods without leaking the target day's `stockout_flag` and without inventing unobserved sales in the training target. |
| **Multi-step inference** | Separate direct models per horizon ($h=1..7$) | **Step-by-step recursive forecasting (`_CausalTreeForecaster.forecast`)** | Keeps a single coherent pipeline and ensures no actual future information enters lag windows during the validation horizon. Trade-off: errors accumulate slightly over long horizons. |
| **Persistence and tracking** | In-memory CSVs only or mandatory external server dependency | **SQLAlchemy (PostgreSQL + SQLite fallback) and configurable MLflow** | Allows running tests and local evaluation in seconds without external infrastructure and bringing up the full stack via `docker-compose.yml`. |
