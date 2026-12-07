# python-retail-demand-forecasting — Demand Forecasting and Replenishment (Lojas Solstício)

Commercial demand forecasting and inventory replenishment suggestion system for the fictional **Lojas Solstício** stores, analyzing **100% synthetic** sales by SKU, store, and period. The pipeline accounts for weekly seasonality, promotional discounts, and stockout history (`stockout_flag`) **without assuming the model already knows the future**, and every replenishment suggestion is created with mandatory human review (`PENDING_OPERATOR_REVIEW`).

## Why This Project and Technology Stack

The retail demand domain makes **AI/ML Engineering skills beyond calling an LLM API** visible: preparing data, defining a baseline, choosing appropriate metrics, preventing temporal leakage, tracking experiments, and supporting reproducible inference. Honest model comparison and the use of synthetic data matter more than claiming a fictional accuracy score. The result demonstrates understanding of the full ML lifecycle, from data quality to performance monitoring.

### How Each Technology Fits Into the Project

- **Python 3.12, pandas & NumPy:** deterministic manipulation of the synthetic daily time series for **Lojas Solstício** and strictly causal feature engineering (`shift(k)` with $k \ge 1$).
- **Pandera (`SALES_SCHEMA`):** input contract that rejects negative quantities, invalid prices (`unit_price > base_price` or `<= 0`), non-boolean flags, and duplicate or out-of-order dates per `(store_id, sku)`.
- **Baseline + Statistics + Machine Learning (`SeasonalNaiveBaseline`, `StatsmodelsETSModel`, `SklearnHGBModel`, optional `XGBoostModel`):** fair comparison between naive forecasting (`d - 7`), Holt-Winters (`ExponentialSmoothing` with `SARIMAX` fallback), and global `HistGradientBoostingRegressor` with step-by-step recursive inference.
- **MLflow:** experiment tracking with parameters, dataset SHA-256 hash (`b03c37deec25788d`), global metrics (`MAE`, `RMSE`, `WAPE`), and error breakdown by category.
- **Drift Monitoring (`drift.py`):** **PSI (Population Stability Index)** calculation on monitored features and target mean shift detection (`units_sold`).
- **FastAPI, Pydantic v2 & SQLAlchemy (PostgreSQL with SQLite fallback):** REST API to train/compare models, query batch forecasts, generate human-reviewed replenishment proposals (`APPROVED` / `REJECTED`), and inspect drift.
- **Docker, Docker Compose & GitHub Actions:** local reproducibility (`PostgreSQL + MLflow + API`) and CI pipeline with `ruff` and `pytest`.

---

## Repository Structure

```text
python-retail-demand-forecasting/
├── pyproject.toml
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── .github/workflows/ci.yml
├── samples/
│   ├── generate_synthetic_sales.py   # Deterministic generator (seed=42, 180 days, 6 SKUs, 2 stores)
│   └── synthetic_sales.csv           # Synthetic dataset (2,160 records)
├── docs/
│   ├── architecture.md               # Mermaid architecture and review flow diagrams
│   ├── evolution.md                  # MVP -> Production roadmap
│   ├── trade-offs.md                 # Metric, modeling, and censoring decisions
│   └── adr/
│       └── 001-temporal-validation-and-human-reviewed-replenishment.md
├── src/demand_forecasting/
│   ├── schemas.py                    # Pandera contract + Pydantic v2 models
│   ├── features.py                   # Anti-leakage causal features
│   ├── models.py                     # SeasonalNaive, StatsmodelsETS, SklearnHGB, optional XGBoost
│   ├── evaluation.py                 # Expanding temporal CV + MLflow logger
│   ├── drift.py                      # PSI and target mean shift detector
│   ├── replenishment.py              # Replenishment suggestion + mandatory human review
│   ├── storage.py                    # SQLAlchemy repository (PostgreSQL / SQLite)
│   ├── api.py                        # FastAPI service
│   └── cli.py                        # Benchmark CLI runner
└── tests/
    ├── test_validation_and_leakage.py
    └── test_models_and_api.py
```

---

## Step-by-Step Execution (Local)

### 1. Create virtual environment and install dependencies

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install ".[dev]"
# Optional: to enable the XGBoost adapter
# pip install ".[dev,xgb]"
```

### 2. Generate or validate the synthetic dataset

```bash
python samples/generate_synthetic_sales.py
```

### 3. Run automated tests and linter

```bash
ruff check src tests samples
pytest -v
```

### 4. Run temporal comparison (CLI) and inspect metrics

```bash
PYTHONPATH=src python -m demand_forecasting.cli
```

### 5. Start the FastAPI server

```bash
PYTHONPATH=src uvicorn demand_forecasting.api:app --reload --port 8000
```

Main endpoints (`http://localhost:8000/docs`):
- `GET /health` — API status, database backend (`sqlite` or `postgresql`), and enabled models.
- `POST /api/train/compare` — runs expanding temporal validation, logs to MLflow, and persists batch forecasts.
- `GET /api/forecasts/{sku}` — queries persisted forecasts by SKU (optional filters `store_id`, `model_name`).
- `POST /api/replenishment` — computes replenishment suggestion with `status = "PENDING_OPERATOR_REVIEW"`.
- `GET /api/replenishment` — lists replenishment proposals.
- `POST /api/replenishment/{id}/review` — records human decision (`APPROVED` or `REJECTED`) with `operator_id`.
- `GET /api/drift` and `POST /api/drift` — compares reference and recent windows via PSI and demand shift.

### 6. Start the full stack with Docker Compose (PostgreSQL + MLflow + API)

```bash
cp .env.example .env
docker compose up --build
```

---

## Observed Benchmark Metrics (Local Run)

Results observed when running `PYTHONPATH=src python -m demand_forecasting.cli` on `samples/synthetic_sales.csv` (2,160 rows, 3 expanding temporal folds, 7-day horizon, `min_train_days=90`, hash `b03c37deec25788d`):

| Model | MAE | RMSE | WAPE | Notes |
| --- | ---: | ---: | ---: | --- |
| `seasonal_naive` (`d - 7`) | 8.0397 | 10.4885 | 0.4214 (42.14%) | Weekly naive baseline |
| `statsmodels_ets` | 5.4494 | **7.3269** | 0.2856 (28.56%) | Best global RMSE and lowest WAPE in *Eletrônicos* (0.2516) |
| **`sklearn_hgb`** | **5.2328** | 7.4248 | **0.2743 (27.43%)** | **Lowest global MAE and WAPE** by incorporating promotions and stockout history |

Category breakdown (observed `WAPE`):
- **Casa & Cozinha:** `seasonal_naive=0.4349` · `statsmodels_ets=0.3050` · `sklearn_hgb=0.2865`
- **Eletrônicos:** `seasonal_naive=0.3510` · `statsmodels_ets=0.2516` · `sklearn_hgb=0.2650`
- **Vestuário:** `seasonal_naive=0.4731` · `statsmodels_ets=0.2988` · `sklearn_hgb=0.2714`

---

## Declared Limitations

1. **100% synthetic data:** all series, prices, promotions, and stockouts belong to the fictional **Lojas Solstício** stores; metrics serve only to demonstrate fair validation and relative comparison between approaches.
2. **Stockout-censored demand:** when `stockout_flag=True`, `units_sold` reflects observed sales until available inventory ran out, not unmet latent demand. The pipeline includes causal `uncensored_mean_14d` and `stockout_rate_7d/14d`, but does not perform intraday lost-demand reconstruction.
3. **Future promotional calendar:** batch inference (`build_future_calendar`) assumes no unregistered future promotions (`promo_flag=False`, `unit_price=base_price`), which may underestimate peaks if campaigns are decided after batch generation.
4. **Multi-step recursive inference:** for horizons greater than 1 day, forecast errors at $t$ propagate into the lags of $t+1$.
5. **Assisted, not autonomous replenishment:** this service never sends purchase orders automatically; every proposal requires explicit approval from a human operator.
