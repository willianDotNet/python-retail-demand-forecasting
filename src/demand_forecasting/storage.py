"""SQLAlchemy 2.0 repository persisting forecasts and replenishment proposals.

Supports PostgreSQL (`postgresql+psycopg://...`) with seamless SQLite fallback
for local execution and automated tests.
"""

from __future__ import annotations

import json
import os
from datetime import date, datetime, timezone

import pandas as pd
from sqlalchemy import Date, DateTime, Float, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from demand_forecasting.schemas import (
    ForecastComparisonResult,
    ForecastPoint,
    ReplenishmentProposal,
)


class Base(DeclarativeBase):
    """SQLAlchemy declarative base."""


class ForecastRunRecord(Base):
    __tablename__ = "forecast_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    dataset_hash: Mapped[str] = mapped_column(String(64))
    best_model: Mapped[str] = mapped_column(String(64))
    horizon_days: Mapped[int] = mapped_column(Integer)
    metrics_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )


class ForecastRecord(Base):
    __tablename__ = "forecasts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64), index=True)
    forecast_date: Mapped[date] = mapped_column(Date, index=True)
    store_id: Mapped[str] = mapped_column(String(64), index=True)
    sku: Mapped[str] = mapped_column(String(64), index=True)
    category: Mapped[str] = mapped_column(String(64))
    model_name: Mapped[str] = mapped_column(String(64), index=True)
    predicted_units: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )


class ReplenishmentProposalRecord(Base):
    __tablename__ = "replenishment_proposals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sku: Mapped[str] = mapped_column(String(64), index=True)
    store_id: Mapped[str] = mapped_column(String(64), index=True)
    forecast_horizon_days: Mapped[int] = mapped_column(Integer)
    expected_demand: Mapped[float] = mapped_column(Float)
    safety_stock: Mapped[float] = mapped_column(Float)
    on_hand_units: Mapped[int] = mapped_column(Integer)
    suggested_reorder_qty: Mapped[int] = mapped_column(Integer)
    model_name: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(32), index=True)
    operator_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    review_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ForecastRepository:
    """Persistence adapter for forecast runs, SKU predictions, and replenishment proposals."""

    def __init__(self, database_url: str | None = None) -> None:
        self.database_url = (
            database_url
            or os.getenv("DATABASE_URL")
            or "sqlite:////tmp/solsticio_forecasting.db"
        )
        connect_args = (
            {"check_same_thread": False} if self.database_url.startswith("sqlite") else {}
        )
        self.engine = create_engine(
            self.database_url,
            connect_args=connect_args,
            future=True,
        )
        Base.metadata.create_all(self.engine)

    @property
    def backend_name(self) -> str:
        return "postgresql" if "postgresql" in self.database_url else "sqlite"

    def save_run_and_forecasts(
        self,
        result: ForecastComparisonResult,
        forecasts_df: pd.DataFrame,
    ) -> None:
        now = datetime.now(timezone.utc)
        with Session(self.engine) as session:
            run_record = ForecastRunRecord(
                run_id=result.run_id,
                dataset_hash=result.dataset_hash,
                best_model=result.best_model,
                horizon_days=result.horizon_days,
                metrics_json=json.dumps([m.model_dump() for m in result.models]),
                created_at=now,
            )
            session.add(run_record)

            records = [
                ForecastRecord(
                    run_id=result.run_id,
                    forecast_date=pd.Timestamp(row.date).date(),
                    store_id=str(row.store_id),
                    sku=str(row.sku),
                    category=str(row.category),
                    model_name=str(row.model_name),
                    predicted_units=float(row.predicted_units),
                    created_at=now,
                )
                for row in forecasts_df.itertuples(index=False)
            ]
            session.add_all(records)
            session.commit()

    def get_latest_run_id(self) -> str | None:
        with Session(self.engine) as session:
            stmt = select(ForecastRunRecord.run_id).order_by(ForecastRunRecord.id.desc()).limit(1)
            return session.scalar(stmt)

    def get_forecasts_by_sku(
        self,
        sku: str,
        store_id: str | None = None,
        model_name: str | None = None,
        run_id: str | None = None,
    ) -> tuple[str | None, list[ForecastPoint]]:
        target_run_id = run_id or self.get_latest_run_id()
        if target_run_id is None:
            return None, []

        with Session(self.engine) as session:
            stmt = (
                select(ForecastRecord)
                .where(ForecastRecord.run_id == target_run_id)
                .where(ForecastRecord.sku == sku)
            )
            if store_id is not None:
                stmt = stmt.where(ForecastRecord.store_id == store_id)
            if model_name is not None:
                stmt = stmt.where(ForecastRecord.model_name == model_name)
            stmt = stmt.order_by(ForecastRecord.store_id, ForecastRecord.forecast_date)

            rows = session.scalars(stmt).all()
            points = [
                ForecastPoint(
                    date=r.forecast_date,
                    store_id=r.store_id,
                    sku=r.sku,
                    category=r.category,
                    model_name=r.model_name,
                    predicted_units=r.predicted_units,
                )
                for r in rows
            ]
            return target_run_id, points

    def save_replenishment_proposal(
        self, proposal: ReplenishmentProposal
    ) -> ReplenishmentProposal:
        with Session(self.engine) as session:
            rec = ReplenishmentProposalRecord(
                sku=proposal.sku,
                store_id=proposal.store_id,
                forecast_horizon_days=proposal.forecast_horizon_days,
                expected_demand=proposal.expected_demand,
                safety_stock=proposal.safety_stock,
                on_hand_units=proposal.on_hand_units,
                suggested_reorder_qty=proposal.suggested_reorder_qty,
                model_name=proposal.model_name,
                status=proposal.status,
                operator_id=proposal.operator_id,
                review_notes=proposal.review_notes,
                created_at=proposal.created_at,
                reviewed_at=proposal.reviewed_at,
            )
            session.add(rec)
            session.commit()
            session.refresh(rec)
            return self._to_proposal_schema(rec)

    def get_replenishment_proposal(self, proposal_id: int) -> ReplenishmentProposal | None:
        with Session(self.engine) as session:
            rec = session.get(ReplenishmentProposalRecord, proposal_id)
            return self._to_proposal_schema(rec) if rec is not None else None

    def list_replenishment_proposals(
        self,
        status: str | None = None,
        sku: str | None = None,
    ) -> list[ReplenishmentProposal]:
        with Session(self.engine) as session:
            stmt = select(ReplenishmentProposalRecord)
            if status is not None:
                stmt = stmt.where(ReplenishmentProposalRecord.status == status)
            if sku is not None:
                stmt = stmt.where(ReplenishmentProposalRecord.sku == sku)
            stmt = stmt.order_by(ReplenishmentProposalRecord.id.desc())
            return [self._to_proposal_schema(r) for r in session.scalars(stmt).all()]

    def update_replenishment_review(
        self, proposal: ReplenishmentProposal
    ) -> ReplenishmentProposal:
        if proposal.id is None:
            raise ValueError("Cannot update proposal without an id.")
        with Session(self.engine) as session:
            rec = session.get(ReplenishmentProposalRecord, proposal.id)
            if rec is None:
                raise KeyError(f"Replenishment proposal {proposal.id} not found.")
            rec.status = proposal.status
            rec.operator_id = proposal.operator_id
            rec.review_notes = proposal.review_notes
            rec.reviewed_at = proposal.reviewed_at
            session.commit()
            session.refresh(rec)
            return self._to_proposal_schema(rec)

    @staticmethod
    def _to_proposal_schema(rec: ReplenishmentProposalRecord) -> ReplenishmentProposal:
        return ReplenishmentProposal(
            id=rec.id,
            sku=rec.sku,
            store_id=rec.store_id,
            forecast_horizon_days=rec.forecast_horizon_days,
            expected_demand=rec.expected_demand,
            safety_stock=rec.safety_stock,
            on_hand_units=rec.on_hand_units,
            suggested_reorder_qty=rec.suggested_reorder_qty,
            model_name=rec.model_name,
            status=rec.status,  # type: ignore[arg-type]
            operator_id=rec.operator_id,
            review_notes=rec.review_notes,
            created_at=rec.created_at,
            reviewed_at=rec.reviewed_at,
        )
