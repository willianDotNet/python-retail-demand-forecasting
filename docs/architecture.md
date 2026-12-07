# Architecture — Lojas Solstício Demand Forecasting

The system follows a layered architecture oriented toward data quality, strict leak-free temporal validation, honest model comparability, and mandatory human review for inventory replenishment.

## Flow Overview

```mermaid
flowchart LR
    CSV["samples/synthetic_sales.csv\n(100% synthetic data)"] --> VAL["Pandera Schema\n(schemas.py)"]
    VAL --> FEAT["Causal Features\n(features.py)\nt-1, lags, promo, stockout"]
    FEAT --> CV["Temporal Validation\nExpanding Origin (evaluation.py)"]
    CV --> M1["SeasonalNaiveBaseline\n(d - 7)"]
    CV --> M2["StatsmodelsETSModel\n(Holt-Winters / SARIMAX)"]
    CV --> M3["SklearnHGBModel\n(HistGradientBoosting)"]
    CV --> M4["XGBoostModel\n(Optional)"]
    M1 & M2 & M3 & M4 --> MLF["MLflow Tracking\n(parameters, metrics, hash)"]
    CV --> BEST["WAPE Selection\n+ Batch Inference"]
    BEST --> DB[("PostgreSQL / SQLite\n(storage.py)")]
    DB --> API["FastAPI\n(api.py)"]
    VAL --> DRIFT["Drift Detector\nPSI & Target Shift (drift.py)"]
    DRIFT --> API
    DB --> REP["Replenishment Engine\n(replenishment.py)"]
    REP -->|"status = PENDING_OPERATOR_REVIEW"| OP["Human Operator\nApproves or Rejects"]
    OP -->|"POST /api/replenishment/{id}/review"| DB
```

## Replenishment Decision Flow (Human-in-the-Loop)

```mermaid
sequenceDiagram
    participant API as FastAPI (/api/replenishment)
    participant Repo as ForecastRepository (PostgreSQL/SQLite)
    participant Rep as Replenishment Engine
    participant Op as Commercial Operator

    API->>Repo: Fetch horizon forecast for (SKU, store)
    Repo-->>API: predicted_daily_units + winning model
    API->>Rep: Compute expected_demand + safety_stock - on_hand
    Rep-->>API: Proposal (status = PENDING_OPERATOR_REVIEW)
    API->>Repo: Persist pending proposal
    Note over API,Op: System NEVER sends automatic orders to supplier
    Op->>API: POST /api/replenishment/{id}/review (APPROVED | REJECTED)
    API->>Repo: Update status, operator_id, review_notes, reviewed_at
```

## Causal Non-Leakage Guarantees

1. **Strictly causal features (`features.py`):** every statistic based on `units_sold` or `stockout_flag` uses `.shift(k)` with $k \ge 1$ grouped by `(store_id, sku)`. The contemporaneous value `stockout_flag[t]` never enters as a feature to predict `units_sold[t]`.
2. **Chronological splits (`evaluation.py`):** `generate_temporal_folds` splits history into consecutive expanding windows without shuffling (*no shuffle*).
3. **Step-by-step recursive inference (`models.py`):** during multi-day horizons ($h > 1$), predictions at `t` feed `lag_1` of `t+1`, without ever consulting actual future targets from the validation set.
