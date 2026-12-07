"""Human-in-the-loop replenishment suggestion engine.

Calculates suggested reorder quantities from forecast + safety stock - on_hand_units.
Proposals are ALWAYS created with `status = "PENDING_OPERATOR_REVIEW"` and never auto-order.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Literal

import numpy as np

from demand_forecasting.schemas import ReplenishmentProposal


def calculate_replenishment_proposal(
    sku: str,
    store_id: str,
    predicted_daily_units: list[float],
    on_hand_units: int,
    model_name: str,
    safety_stock_days: int = 2,
    lead_time_days: int = 2,
    historical_daily_std: float | None = None,
) -> ReplenishmentProposal:
    """Compute a replenishment proposal that requires explicit operator review."""
    if on_hand_units < 0:
        raise ValueError("on_hand_units must be non-negative.")
    if not predicted_daily_units:
        raise ValueError("predicted_daily_units cannot be empty.")

    preds = np.clip(np.asarray(predicted_daily_units, dtype=float), 0.0, None)
    horizon_days = len(preds)
    expected_demand = float(np.sum(preds))
    avg_daily_demand = float(np.mean(preds))
    daily_std = (
        float(historical_daily_std)
        if historical_daily_std is not None
        else float(np.std(preds))
    )

    # Safety stock combines buffer days plus 95% service-level demand variability over lead time
    safety_stock = max(
        0.0,
        avg_daily_demand * safety_stock_days + 1.65 * daily_std * math.sqrt(max(lead_time_days, 1)),
    )
    net_requirement = expected_demand + safety_stock - float(on_hand_units)
    suggested_reorder_qty = max(0, int(math.ceil(net_requirement)))

    return ReplenishmentProposal(
        sku=sku,
        store_id=store_id,
        forecast_horizon_days=horizon_days,
        expected_demand=round(expected_demand, 2),
        safety_stock=round(safety_stock, 2),
        on_hand_units=on_hand_units,
        suggested_reorder_qty=suggested_reorder_qty,
        model_name=model_name,
        status="PENDING_OPERATOR_REVIEW",
        created_at=datetime.now(timezone.utc),
    )


def apply_operator_review(
    proposal: ReplenishmentProposal,
    decision: Literal["APPROVED", "REJECTED"],
    operator_id: str,
    review_notes: str | None = None,
) -> ReplenishmentProposal:
    """Transition a pending replenishment proposal via explicit operator approval/rejection."""
    if proposal.status != "PENDING_OPERATOR_REVIEW":
        raise ValueError(
            f"Proposal {proposal.id} already reviewed with status '{proposal.status}'."
        )

    return proposal.model_copy(
        update={
            "status": decision,
            "operator_id": operator_id,
            "review_notes": review_notes,
            "reviewed_at": datetime.now(timezone.utc),
        }
    )
