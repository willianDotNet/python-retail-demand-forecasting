# Evolution from MVP to Production

## Phase 1 — MVP (Implemented)
- Deterministic synthetic sales generator for **Lojas Solstício** (`samples/generate_synthetic_sales.py`) with weekly seasonality, promotional discounts, and `stockout_flag` censoring.
- Data contract with **Pandera** (`SALES_SCHEMA`) rejecting out-of-order dates, duplicates, invalid prices, negative quantities, and non-boolean flags.
- Fair comparison between **SeasonalNaiveBaseline**, **StatsmodelsETSModel**, and **SklearnHGBModel** (with optional **XGBoostModel** adapter).

## Phase 2 — ML Engineering & Governance (Implemented)
- Expanding temporal validation (*expanding-origin CV*) with explicit future leakage blocking.
- Causal feature pipeline (`lag_1/7/14`, `rolling_mean_7/14/28`, `discount_pct`, `stockout_rate_7d/14d`, `uncensored_mean_14d`).
- Experiment tracking in **MLflow** (parameters, dataset hash, global metrics, and WAPE by category).
- Drift detection via **PSI** and target mean shift (`drift.py`).
- Persistence in **PostgreSQL** (with **SQLite** fallback) and **FastAPI** API with human review workflow (`PENDING_OPERATOR_REVIEW` → `APPROVED`/`REJECTED`).

## Phase 3 — Recommended Next Steps
1. **Probabilistic modeling (P50 / P90 quantiles):** replace the single point in `safety_stock` calculation with quantile forecasting (`loss="quantile"` in `HistGradientBoostingRegressor`), better capturing promotional demand tails.
2. **Explicit censored demand reconstruction:** apply Tobit/censored models or time-of-day stockout correction factors when intraday POS telemetry is available.
3. **Automated retraining schedule and alerts:** trigger automated retraining when `drift_status == "ALERT"` or rolling-window `WAPE` exceeds the agreed threshold per category.
4. **Integration with future campaign calendar:** receive future promotional plans via endpoint/table so batch inference accurately projects peaks for already approved campaigns.
