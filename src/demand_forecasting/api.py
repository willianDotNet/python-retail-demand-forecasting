"""FastAPI service for Lojas Solstício demand forecasting, drift checks, and replenishment."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
import pandera.errors
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from demand_forecasting.drift import detect_drift
from demand_forecasting.evaluation import evaluate_and_compare_models
from demand_forecasting.models import is_xgboost_available
from demand_forecasting.replenishment import (
    apply_operator_review,
    calculate_replenishment_proposal,
)
from demand_forecasting.schemas import (
    DriftReport,
    ForecastComparisonResult,
    ForecastQueryResponse,
    ForecastRequest,
    ReplenishmentCreateRequest,
    ReplenishmentProposal,
    ReplenishmentReviewRequest,
    load_and_validate_sales_csv,
    validate_sales_df,
)
from demand_forecasting.storage import ForecastRepository

DEFAULT_SAMPLE_CSV = Path(__file__).resolve().parents[2] / "samples" / "synthetic_sales.csv"


class DriftCheckRequest(BaseModel):
    """Optional parameters for drift inspection via POST /api/drift."""

    reference_days: int = Field(default=120, ge=14, le=365)
    recent_days: int = Field(default=60, ge=7, le=365)
    data_path: str | None = None
    recent_records: list[dict[str, Any]] | None = None


def create_app(
    database_url: str | None = None,
    default_data_path: Path | None = None,
    mlflow_tracking_uri: str | None = None,
) -> FastAPI:
    """Create a configured FastAPI application instance."""
    app = FastAPI(
        title="Lojas Solstício — Retail Demand Forecasting API",
        version="0.1.0",
        description=(
            "Previsão de demanda sintética com validação temporal anti-vazamento, "
            "comparação honesta de modelos, monitoramento de deriva e reposição "
            "sempre sujeita à revisão de operador."
        ),
    )

    repo = ForecastRepository(database_url=database_url)
    sample_path = default_data_path or Path(
        os.getenv("SALES_DATA_PATH", str(DEFAULT_SAMPLE_CSV))
    )
    tracking_uri = mlflow_tracking_uri or os.getenv("MLFLOW_TRACKING_URI")

    app.state.repo = repo
    app.state.sample_path = sample_path
    app.state.mlflow_tracking_uri = tracking_uri

    def _load_sales(data_path: str | None) -> pd.DataFrame:
        target_path = Path(data_path) if data_path else app.state.sample_path
        if not target_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Sales dataset not found at '{target_path}'.",
            )
        try:
            return load_and_validate_sales_csv(str(target_path))
        except (pandera.errors.SchemaError, pandera.errors.SchemaErrors) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid sales data: {exc}") from exc

    @app.get("/health")
    def health() -> dict[str, Any]:
        available_models = ["seasonal_naive", "statsmodels_ets", "sklearn_hgb"]
        if is_xgboost_available():
            available_models.append("xgboost")
        return {
            "status": "ok",
            "brand": "Lojas Solstício",
            "database_backend": repo.backend_name,
            "xgboost_enabled": is_xgboost_available(),
            "available_models": available_models,
        }

    @app.post("/api/train/compare", response_model=ForecastComparisonResult)
    def train_and_compare(payload: ForecastRequest | None = None) -> ForecastComparisonResult:
        req = payload or ForecastRequest()
        sales_df = _load_sales(req.data_path)
        try:
            result, _, batch_forecasts = evaluate_and_compare_models(
                sales_df=sales_df,
                horizon_days=req.horizon_days,
                n_folds=req.n_folds,
                min_train_days=req.min_train_days,
                mlflow_tracking_uri=app.state.mlflow_tracking_uri,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        repo.save_run_and_forecasts(result, batch_forecasts)
        return result

    @app.get("/api/forecasts/{sku}", response_model=ForecastQueryResponse)
    def get_forecasts(
        sku: str,
        store_id: str | None = Query(default=None),
        model_name: str | None = Query(default=None),
    ) -> ForecastQueryResponse:
        run_id, points = repo.get_forecasts_by_sku(
            sku=sku,
            store_id=store_id,
            model_name=model_name,
        )
        if run_id is None or not points:
            raise HTTPException(
                status_code=404,
                detail=f"No forecasts found for sku='{sku}'. Run POST /api/train/compare first.",
            )
        return ForecastQueryResponse(sku=sku, run_id=run_id, forecasts=points)

    @app.post("/api/replenishment", response_model=ReplenishmentProposal, status_code=201)
    def create_replenishment(req: ReplenishmentCreateRequest) -> ReplenishmentProposal:
        _, points = repo.get_forecasts_by_sku(
            sku=req.sku,
            store_id=req.store_id,
            model_name=req.model_name,
        )
        if not points:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"No persisted forecasts for sku='{req.sku}', store_id='{req.store_id}'. "
                    "Run POST /api/train/compare first."
                ),
            )

        selected_points = points[: req.horizon_days]
        predicted_units = [p.predicted_units for p in selected_points]
        used_model = selected_points[0].model_name

        sales_df = _load_sales(None)
        series = sales_df[
            (sales_df["sku"] == req.sku) & (sales_df["store_id"] == req.store_id)
        ].sort_values("date")
        if series.empty:
            raise HTTPException(
                status_code=404,
                detail=f"No historical sales for sku='{req.sku}', store_id='{req.store_id}'.",
            )

        on_hand = (
            req.on_hand_units
            if req.on_hand_units is not None
            else int(series["on_hand_units"].iloc[-1])
        )
        hist_std = float(series["units_sold"].tail(28).std()) if len(series) > 1 else 0.0

        proposal = calculate_replenishment_proposal(
            sku=req.sku,
            store_id=req.store_id,
            predicted_daily_units=predicted_units,
            on_hand_units=on_hand,
            model_name=used_model,
            safety_stock_days=req.safety_stock_days,
            lead_time_days=req.lead_time_days,
            historical_daily_std=hist_std,
        )
        return repo.save_replenishment_proposal(proposal)

    @app.get("/api/replenishment", response_model=list[ReplenishmentProposal])
    def list_replenishments(
        status: str | None = Query(default=None),
        sku: str | None = Query(default=None),
    ) -> list[ReplenishmentProposal]:
        return repo.list_replenishment_proposals(status=status, sku=sku)

    @app.post("/api/replenishment/{proposal_id}/review", response_model=ReplenishmentProposal)
    def review_replenishment(
        proposal_id: int,
        review: ReplenishmentReviewRequest,
    ) -> ReplenishmentProposal:
        existing = repo.get_replenishment_proposal(proposal_id)
        if existing is None:
            raise HTTPException(
                status_code=404,
                detail=f"Replenishment proposal {proposal_id} not found.",
            )
        try:
            updated = apply_operator_review(
                proposal=existing,
                decision=review.decision,
                operator_id=review.operator_id,
                review_notes=review.review_notes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return repo.update_replenishment_review(updated)

    @app.get("/api/drift", response_model=DriftReport)
    def get_drift() -> DriftReport:
        return _run_drift_check(DriftCheckRequest())

    @app.post("/api/drift", response_model=DriftReport)
    def check_drift(payload: DriftCheckRequest | None = None) -> DriftReport:
        return _run_drift_check(payload or DriftCheckRequest())

    def _run_drift_check(req: DriftCheckRequest) -> DriftReport:
        sales_df = _load_sales(req.data_path)
        sales_df["date"] = pd.to_datetime(sales_df["date"])
        unique_dates = pd.Series(sales_df["date"].unique()).sort_values().reset_index(drop=True)

        if req.recent_records is not None:
            try:
                recent_df = validate_sales_df(pd.DataFrame(req.recent_records))
            except (pandera.errors.SchemaError, pandera.errors.SchemaErrors) as exc:
                raise HTTPException(
                    status_code=422,
                    detail=f"Invalid recent_records payload: {exc}",
                ) from exc
            ref_dates = unique_dates.head(min(req.reference_days, len(unique_dates)))
            reference_df = sales_df[sales_df["date"].isin(ref_dates)].copy()
        else:
            if len(unique_dates) < 14:
                raise HTTPException(
                    status_code=400, detail="Insufficient dates for drift analysis."
                )
            split_idx = min(req.reference_days, max(7, int(len(unique_dates) * 0.67)))
            ref_dates = unique_dates.iloc[:split_idx]
            rec_dates = unique_dates.iloc[-min(req.recent_days, len(unique_dates) - split_idx) :]
            reference_df = sales_df[sales_df["date"].isin(ref_dates)].copy()
            recent_df = sales_df[sales_df["date"].isin(rec_dates)].copy()

        return detect_drift(reference_df=reference_df, recent_df=recent_df)

    return app


app = create_app()
