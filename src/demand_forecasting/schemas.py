"""Pandera DataFrame schemas and Pydantic v2 API contracts for Lojas Solstício."""

from __future__ import annotations

from datetime import date as DateType
from datetime import datetime
from typing import Literal

import pandas as pd
import pandera.pandas as pa
from pydantic import BaseModel, Field


def _check_price_consistency(df: pd.DataFrame) -> bool:
    """Ensure unit_price never exceeds base_price."""
    return bool((df["unit_price"] <= df["base_price"] + 1e-6).all())


def _check_monotonic_dates_per_series(df: pd.DataFrame) -> bool:
    """Ensure dates are strictly monotonically increasing per (store_id, sku)."""
    if df.empty:
        return True
    for _, group in df.groupby(["store_id", "sku"], sort=False):
        dates = pd.to_datetime(group["date"])
        if not dates.is_monotonic_increasing or dates.duplicated().any():
            return False
    return True


SALES_SCHEMA = pa.DataFrameSchema(
    columns={
        "date": pa.Column(pa.DateTime, coerce=True, nullable=False),
        "store_id": pa.Column(
            str,
            checks=pa.Check.str_length(min_value=1),
            nullable=False,
        ),
        "sku": pa.Column(
            str,
            checks=pa.Check.str_length(min_value=1),
            nullable=False,
        ),
        "category": pa.Column(
            str,
            checks=pa.Check.str_length(min_value=1),
            nullable=False,
        ),
        "base_price": pa.Column(
            float,
            checks=pa.Check.gt(0.0),
            coerce=True,
            nullable=False,
        ),
        "unit_price": pa.Column(
            float,
            checks=pa.Check.gt(0.0),
            coerce=True,
            nullable=False,
        ),
        "promo_flag": pa.Column(bool, coerce=False, nullable=False),
        "stockout_flag": pa.Column(bool, coerce=False, nullable=False),
        "on_hand_units": pa.Column(
            "int64",
            checks=pa.Check.ge(0),
            coerce=False,
            nullable=False,
        ),
        "units_sold": pa.Column(
            "int64",
            checks=pa.Check.ge(0),
            coerce=False,
            nullable=False,
        ),
    },
    checks=[
        pa.Check(
            _check_price_consistency,
            name="unit_price_lte_base_price",
            error="unit_price must be less than or equal to base_price",
        ),
        pa.Check(
            _check_monotonic_dates_per_series,
            name="monotonic_dates_per_sku_store",
            error=(
                "date must be strictly monotonically increasing without duplicates "
                "per (store_id, sku)"
            ),
        ),
    ],
    strict=False,
    coerce=False,
)


def validate_sales_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate an input sales DataFrame against SALES_SCHEMA."""
    validated = SALES_SCHEMA.validate(df, lazy=True)
    return validated


def load_and_validate_sales_csv(path: str) -> pd.DataFrame:
    """Load a CSV file and validate it against SALES_SCHEMA."""
    df = pd.read_csv(path, parse_dates=["date"])
    return validate_sales_df(df)


# ---------------------------------------------------------------------------
# Pydantic v2 API Contracts
# ---------------------------------------------------------------------------


class ForecastRequest(BaseModel):
    """Request contract for running training comparison or forecasting."""

    horizon_days: int = Field(default=7, ge=1, le=30)
    n_folds: int = Field(default=3, ge=1, le=8)
    min_train_days: int = Field(default=60, ge=14, le=365)
    data_path: str | None = Field(
        default=None,
        description="Optional path to sales CSV; defaults to samples/synthetic_sales.csv",
    )


class CategoryMetric(BaseModel):
    """Error breakdown for a single product category."""

    category: str
    mae: float
    rmse: float
    wape: float
    n_predictions: int


class ModelMetrics(BaseModel):
    """Aggregated temporal cross-validation metrics for one model family."""

    model_name: str
    mae: float
    rmse: float
    wape: float
    n_folds: int
    n_predictions: int
    category_metrics: dict[str, CategoryMetric]


class ForecastComparisonResult(BaseModel):
    """Output contract comparing baseline, statistical, and ML models."""

    run_id: str
    dataset_hash: str
    dataset_rows: int
    horizon_days: int
    models: list[ModelMetrics]
    best_model: str
    mlflow_tracking_uri: str
    warnings: list[str] = Field(default_factory=list)


class ForecastPoint(BaseModel):
    """Single predicted demand point for a SKU/store/date."""

    date: DateType
    store_id: str
    sku: str
    category: str
    model_name: str
    predicted_units: float = Field(ge=0.0)


class ForecastQueryResponse(BaseModel):
    """Response for querying forecasts by SKU."""

    sku: str
    run_id: str | None
    forecasts: list[ForecastPoint]


class ReplenishmentCreateRequest(BaseModel):
    """Request to compute a human-reviewed replenishment proposal."""

    sku: str = Field(min_length=1)
    store_id: str = Field(min_length=1)
    horizon_days: int = Field(default=7, ge=1, le=30)
    on_hand_units: int | None = Field(default=None, ge=0)
    safety_stock_days: int = Field(default=2, ge=0, le=30)
    lead_time_days: int = Field(default=2, ge=1, le=30)
    model_name: str | None = None


class ReplenishmentReviewRequest(BaseModel):
    """Operator review decision for a pending replenishment proposal."""

    decision: Literal["APPROVED", "REJECTED"]
    operator_id: str = Field(min_length=1)
    review_notes: str | None = None


class ReplenishmentProposal(BaseModel):
    """Replenishment suggestion that ALWAYS requires operator review before ordering."""

    id: int | None = None
    sku: str
    store_id: str
    forecast_horizon_days: int
    expected_demand: float = Field(ge=0.0)
    safety_stock: float = Field(ge=0.0)
    on_hand_units: int = Field(ge=0)
    suggested_reorder_qty: int = Field(ge=0)
    model_name: str
    status: Literal["PENDING_OPERATOR_REVIEW", "APPROVED", "REJECTED"] = (
        "PENDING_OPERATOR_REVIEW"
    )
    operator_id: str | None = None
    review_notes: str | None = None
    created_at: datetime
    reviewed_at: datetime | None = None


class FeatureDriftMetric(BaseModel):
    """Population Stability Index (PSI) for a single monitored feature."""

    feature: str
    psi: float = Field(ge=0.0)
    status: Literal["OK", "WARNING", "ALERT"]


class DriftReport(BaseModel):
    """Data drift and target-shift report comparing reference vs recent windows."""

    reference_window: str
    recent_window: str
    reference_rows: int
    recent_rows: int
    target_mean_ref: float
    target_mean_recent: float
    target_shift_pct: float
    target_drift_alert: bool
    feature_psi: dict[str, FeatureDriftMetric]
    max_psi: float
    drift_status: Literal["OK", "WARNING", "ALERT"]
    alerts: list[str]
