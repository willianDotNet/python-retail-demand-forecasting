"""Integration tests for models, MLflow logging, drift detection, replenishment, and FastAPI."""

from __future__ import annotations

from pathlib import Path

import mlflow
import pandas as pd
from fastapi.testclient import TestClient

from demand_forecasting.api import create_app
from demand_forecasting.drift import detect_drift
from demand_forecasting.evaluation import evaluate_and_compare_models
from demand_forecasting.models import (
    SeasonalNaiveBaseline,
    SklearnHGBModel,
    StatsmodelsETSModel,
)
from demand_forecasting.replenishment import (
    apply_operator_review,
    calculate_replenishment_proposal,
)
from demand_forecasting.schemas import load_and_validate_sales_csv

SAMPLE_CSV = Path(__file__).resolve().parents[1] / "samples" / "synthetic_sales.csv"


def test_model_comparison_and_mlflow_logging(tmp_path: Path) -> None:
    df = load_and_validate_sales_csv(str(SAMPLE_CSV))
    mlruns_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"

    result, best_model, batch_forecasts = evaluate_and_compare_models(
        sales_df=df,
        horizon_days=7,
        n_folds=3,
        min_train_days=90,
        models=[
            SeasonalNaiveBaseline(),
            StatsmodelsETSModel(),
            SklearnHGBModel(max_iter=80, random_state=42),
        ],
        mlflow_tracking_uri=mlruns_uri,
    )

    returned_names = {m.model_name for m in result.models}
    assert {"seasonal_naive", "statsmodels_ets", "sklearn_hgb"}.issubset(returned_names)
    assert result.best_model in returned_names
    assert best_model.name == result.best_model
    assert len(batch_forecasts) == 6 * 2 * 7  # 6 SKUs * 2 stores * 7 days
    assert (batch_forecasts["predicted_units"] >= 0).all()

    for m in result.models:
        assert m.mae >= 0.0
        assert m.rmse >= m.mae
        assert m.wape >= 0.0
        assert set(m.category_metrics.keys()) == {
            "Eletrônicos",
            "Casa & Cozinha",
            "Vestuário",
        }

    # Verify MLflow actually recorded parent + child runs
    mlflow.set_tracking_uri(mlruns_uri)
    runs = mlflow.search_runs(experiment_names=["lojas-solsticio-demand-forecasting"])
    assert len(runs) >= 4  # 1 parent + 3 model child runs
    assert result.run_id in set(runs["run_id"])


def test_psi_drift_detects_distribution_shift() -> None:
    df = load_and_validate_sales_csv(str(SAMPLE_CSV))
    df["date"] = pd.to_datetime(df["date"])
    unique_dates = pd.Series(df["date"].unique()).sort_values()

    ref_df = df[df["date"].isin(unique_dates.iloc[:90])].copy()
    unshifted_recent = df[df["date"].isin(unique_dates.iloc[90:140])].copy()

    ok_report = detect_drift(ref_df, unshifted_recent)
    assert ok_report.target_drift_alert is False

    # Inject a strong price & demand distribution shift
    shifted_recent = unshifted_recent.copy()
    shifted_recent["unit_price"] = shifted_recent["unit_price"] * 0.55
    shifted_recent["promo_flag"] = True
    shifted_recent["units_sold"] = shifted_recent["units_sold"] * 3 + 15

    alert_report = detect_drift(ref_df, shifted_recent)
    assert alert_report.drift_status == "ALERT"
    assert alert_report.target_drift_alert is True
    assert alert_report.max_psi > 0.25
    assert len(alert_report.alerts) >= 1


def test_replenishment_requires_explicit_operator_review() -> None:
    proposal = calculate_replenishment_proposal(
        sku="SOL-EL-101",
        store_id="SOL-SP-01",
        predicted_daily_units=[15.0] * 7,
        on_hand_units=20,
        model_name="sklearn_hgb",
        safety_stock_days=2,
        lead_time_days=2,
        historical_daily_std=3.0,
    )
    assert proposal.status == "PENDING_OPERATOR_REVIEW"
    assert proposal.suggested_reorder_qty > 0
    assert proposal.reviewed_at is None

    approved = apply_operator_review(
        proposal.model_copy(update={"id": 1}),
        decision="APPROVED",
        operator_id="op-sol-07",
        review_notes="Validated against supplier lead time.",
    )
    assert approved.status == "APPROVED"
    assert approved.operator_id == "op-sol-07"
    assert approved.reviewed_at is not None


def test_fastapi_endpoints_end_to_end(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'api_test.db'}"
    mlruns_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    app = create_app(
        database_url=db_url,
        default_data_path=SAMPLE_CSV,
        mlflow_tracking_uri=mlruns_uri,
    )

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"
        assert health_resp.json()["database_backend"] == "sqlite"

        train_resp = client.post(
            "/api/train/compare",
            json={"horizon_days": 7, "n_folds": 2, "min_train_days": 120},
        )
        assert train_resp.status_code == 200
        train_data = train_resp.json()
        assert len(train_data["models"]) >= 3
        assert train_data["best_model"] in {m["model_name"] for m in train_data["models"]}

        fc_resp = client.get("/api/forecasts/SOL-EL-101", params={"store_id": "SOL-SP-01"})
        assert fc_resp.status_code == 200
        fc_data = fc_resp.json()
        assert fc_data["sku"] == "SOL-EL-101"
        assert len(fc_data["forecasts"]) == 7

        rep_resp = client.post(
            "/api/replenishment",
            json={
                "sku": "SOL-EL-101",
                "store_id": "SOL-SP-01",
                "horizon_days": 7,
                "on_hand_units": 10,
            },
        )
        assert rep_resp.status_code == 201
        proposal = rep_resp.json()
        assert proposal["status"] == "PENDING_OPERATOR_REVIEW"
        assert proposal["suggested_reorder_qty"] > 0
        proposal_id = proposal["id"]

        list_resp = client.get("/api/replenishment", params={"status": "PENDING_OPERATOR_REVIEW"})
        assert list_resp.status_code == 200
        assert len(list_resp.json()) == 1

        review_resp = client.post(
            f"/api/replenishment/{proposal_id}/review",
            json={
                "decision": "APPROVED",
                "operator_id": "comprador-maria",
                "review_notes": "Aprovado para pedido semanal.",
            },
        )
        assert review_resp.status_code == 200
        assert review_resp.json()["status"] == "APPROVED"
        assert review_resp.json()["operator_id"] == "comprador-maria"

        # Re-reviewing an already reviewed proposal returns 409 Conflict
        duplicate_review = client.post(
            f"/api/replenishment/{proposal_id}/review",
            json={"decision": "REJECTED", "operator_id": "comprador-joao"},
        )
        assert duplicate_review.status_code == 409

        drift_resp = client.get("/api/drift")
        assert drift_resp.status_code == 200
        drift_data = drift_resp.json()
        assert drift_data["drift_status"] in {"OK", "WARNING", "ALERT"}
        assert "rolling_mean_7" in drift_data["feature_psi"]
