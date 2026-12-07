"""Temporal cross-validation, accuracy metrics, and MLflow experiment tracking."""

from __future__ import annotations

import hashlib
import os
import re
import uuid
from dataclasses import dataclass

import mlflow
import numpy as np
import pandas as pd

from demand_forecasting.models import (
    BaseDemandModel,
    build_default_models,
    build_future_calendar,
)
from demand_forecasting.schemas import (
    CategoryMetric,
    ForecastComparisonResult,
    ModelMetrics,
)


@dataclass(frozen=True)
class TemporalFold:
    """One chronological expanding-origin train/validation split."""

    fold_index: int
    train_end_date: pd.Timestamp
    val_start_date: pd.Timestamp
    val_end_date: pd.Timestamp


def generate_temporal_folds(
    dates: pd.Series,
    n_folds: int = 3,
    horizon_days: int = 7,
    min_train_days: int = 60,
) -> list[TemporalFold]:
    """Build non-overlapping, strictly chronological expanding-origin CV folds."""
    unique_dates = pd.Series(pd.to_datetime(dates).unique()).sort_values().reset_index(drop=True)
    total_days = len(unique_dates)

    if total_days < min_train_days + horizon_days:
        raise ValueError(
            f"Insufficient history ({total_days} unique days) for min_train_days={min_train_days} "
            f"and horizon_days={horizon_days}."
        )

    effective_folds = min(n_folds, (total_days - min_train_days) // horizon_days)
    if effective_folds < 1:
        effective_folds = 1

    folds: list[TemporalFold] = []
    start_val_idx = total_days - effective_folds * horizon_days
    for idx in range(effective_folds):
        val_start_idx = start_val_idx + idx * horizon_days
        val_end_idx = val_start_idx + horizon_days - 1
        train_end_idx = val_start_idx - 1
        folds.append(
            TemporalFold(
                fold_index=idx + 1,
                train_end_date=pd.Timestamp(unique_dates.iloc[train_end_idx]),
                val_start_date=pd.Timestamp(unique_dates.iloc[val_start_idx]),
                val_end_date=pd.Timestamp(unique_dates.iloc[val_end_idx]),
            )
        )
    return folds


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def compute_wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum(np.abs(y_true)))
    if denom <= 1e-9:
        return 0.0
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def compute_dataset_hash(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 fingerprint for the input sales dataset."""
    ordered = df.sort_values(["store_id", "sku", "date"]).reset_index(drop=True)
    csv_bytes = ordered.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(csv_bytes).hexdigest()[:16]


def _safe_metric_name(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]", "_", raw).lower()


def evaluate_and_compare_models(
    sales_df: pd.DataFrame,
    horizon_days: int = 7,
    n_folds: int = 3,
    min_train_days: int = 60,
    models: list[BaseDemandModel] | None = None,
    mlflow_tracking_uri: str | None = None,
    experiment_name: str = "lojas-solsticio-demand-forecasting",
) -> tuple[ForecastComparisonResult, BaseDemandModel, pd.DataFrame]:
    """Run expanding-origin temporal CV across model families, log to MLflow,
    select the best model by WAPE, and generate future batch forecasts.
    """
    df = sales_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["store_id", "sku", "date"]).reset_index(drop=True)

    folds = generate_temporal_folds(
        df["date"],
        n_folds=n_folds,
        horizon_days=horizon_days,
        min_train_days=min_train_days,
    )
    candidate_models = models if models is not None else build_default_models()
    dataset_hash = compute_dataset_hash(df)
    run_uuid = uuid.uuid4().hex[:12]

    tracking_uri = (
        mlflow_tracking_uri
        or os.getenv("MLFLOW_TRACKING_URI")
        or "sqlite:////tmp/solsticio_mlflow.db"
    )
    if tracking_uri.startswith("file://"):
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    model_metrics_list: list[ModelMetrics] = []
    warnings_list: list[str] = []

    if len(folds) < n_folds:
        warnings_list.append(
            f"Requested {n_folds} folds, executed {len(folds)} folds due to history length."
        )

    with mlflow.start_run(run_name=f"compare-{run_uuid}") as parent_run:
        mlflow.log_params(
            {
                "dataset_hash": dataset_hash,
                "dataset_rows": len(df),
                "horizon_days": horizon_days,
                "n_folds": len(folds),
                "min_train_days": min_train_days,
            }
        )
        mlflow.set_tag("store_brand", "Lojas Solstício")

        for model in candidate_models:
            oof_frames: list[pd.DataFrame] = []

            for fold in folds:
                train_slice = df[df["date"] <= fold.train_end_date].copy()
                val_slice = df[
                    (df["date"] >= fold.val_start_date) & (df["date"] <= fold.val_end_date)
                ].copy()

                # Strip actual target and contemporaneous stockout outcome before forecasting
                future_inputs = val_slice[
                    [
                        "date",
                        "store_id",
                        "sku",
                        "category",
                        "base_price",
                        "unit_price",
                        "promo_flag",
                    ]
                ].copy()

                model.fit(train_slice)
                preds = model.forecast(history_df=train_slice, future_df=future_inputs)

                fold_eval = val_slice[["date", "store_id", "sku", "category", "units_sold"]].copy()
                fold_eval["predicted_units"] = np.asarray(preds, dtype=float)
                oof_frames.append(fold_eval)

            oof_df = pd.concat(oof_frames, ignore_index=True)
            y_true = oof_df["units_sold"].astype(float).to_numpy()
            y_pred = oof_df["predicted_units"].astype(float).to_numpy()

            mae = compute_mae(y_true, y_pred)
            rmse = compute_rmse(y_true, y_pred)
            wape = compute_wape(y_true, y_pred)

            cat_metrics: dict[str, CategoryMetric] = {}
            for cat, cat_grp in oof_df.groupby("category", sort=True):
                cy_true = cat_grp["units_sold"].astype(float).to_numpy()
                cy_pred = cat_grp["predicted_units"].astype(float).to_numpy()
                cat_str = str(cat)
                cat_metrics[cat_str] = CategoryMetric(
                    category=cat_str,
                    mae=round(compute_mae(cy_true, cy_pred), 4),
                    rmse=round(compute_rmse(cy_true, cy_pred), 4),
                    wape=round(compute_wape(cy_true, cy_pred), 4),
                    n_predictions=len(cat_grp),
                )

            with mlflow.start_run(run_name=model.name, nested=True):
                mlflow.log_params(
                    {
                        "model_name": model.name,
                        "dataset_hash": dataset_hash,
                        "horizon_days": horizon_days,
                        "n_folds": len(folds),
                    }
                )
                mlflow.log_metrics({"mae": mae, "rmse": rmse, "wape": wape})
                for cat_name, cm in cat_metrics.items():
                    mlflow.log_metric(f"wape_{_safe_metric_name(cat_name)}", cm.wape)

            model_metrics_list.append(
                ModelMetrics(
                    model_name=model.name,
                    mae=round(mae, 4),
                    rmse=round(rmse, 4),
                    wape=round(wape, 4),
                    n_folds=len(folds),
                    n_predictions=len(oof_df),
                    category_metrics=cat_metrics,
                )
            )

        best_metric = min(model_metrics_list, key=lambda m: (m.wape, m.rmse))
        mlflow.log_param("best_model", best_metric.model_name)
        mlflow.log_metric("best_wape", best_metric.wape)
        mlflow_run_id = parent_run.info.run_id

    # Re-fit winning model on full available history for reproducible batch inference
    best_model = next(m for m in candidate_models if m.name == best_metric.model_name)
    best_model.fit(df)
    future_calendar = build_future_calendar(df, horizon_days=horizon_days)
    future_preds = best_model.forecast(history_df=df, future_df=future_calendar)

    batch_forecasts = future_calendar[["date", "store_id", "sku", "category"]].copy()
    batch_forecasts["model_name"] = best_model.name
    batch_forecasts["predicted_units"] = np.round(np.asarray(future_preds, dtype=float), 4)
    batch_forecasts["run_id"] = mlflow_run_id

    result = ForecastComparisonResult(
        run_id=mlflow_run_id,
        dataset_hash=dataset_hash,
        dataset_rows=len(df),
        horizon_days=horizon_days,
        models=model_metrics_list,
        best_model=best_model.name,
        mlflow_tracking_uri=tracking_uri,
        warnings=warnings_list,
    )
    return result, best_model, batch_forecasts
