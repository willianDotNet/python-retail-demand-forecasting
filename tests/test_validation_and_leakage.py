"""Tests for Pandera schema validation and strict causal non-leakage guarantees."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pandera.errors
import pytest

from demand_forecasting.evaluation import generate_temporal_folds
from demand_forecasting.features import (
    assert_causal_non_leakage,
    build_causal_features,
)
from demand_forecasting.models import SklearnHGBModel
from demand_forecasting.schemas import load_and_validate_sales_csv, validate_sales_df

SAMPLE_CSV = Path(__file__).resolve().parents[1] / "samples" / "synthetic_sales.csv"


def _make_minimal_sales(days: int = 30) -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=days, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "store_id": ["SOL-SP-01"] * days,
            "sku": ["SOL-EL-101"] * days,
            "category": ["Eletrônicos"] * days,
            "base_price": [200.0] * days,
            "unit_price": [180.0 if i % 7 == 0 else 200.0 for i in range(days)],
            "promo_flag": [i % 7 == 0 for i in range(days)],
            "stockout_flag": [i % 10 == 9 for i in range(days)],
            "on_hand_units": [0 if i % 10 == 9 else 15 for i in range(days)],
            "units_sold": [10 + (i % 5) for i in range(days)],
        }
    )


def test_sample_csv_passes_pandera_validation() -> None:
    df = load_and_validate_sales_csv(str(SAMPLE_CSV))
    assert len(df) == 2160
    assert set(df["category"].unique()) == {"Eletrônicos", "Casa & Cozinha", "Vestuário"}


def test_pandera_rejects_negative_units_sold() -> None:
    df = _make_minimal_sales(10)
    df.loc[3, "units_sold"] = -5
    with pytest.raises((pandera.errors.SchemaError, pandera.errors.SchemaErrors)):
        validate_sales_df(df)


def test_pandera_rejects_invalid_prices() -> None:
    df_zero = _make_minimal_sales(10)
    df_zero.loc[2, "base_price"] = 0.0
    with pytest.raises((pandera.errors.SchemaError, pandera.errors.SchemaErrors)):
        validate_sales_df(df_zero)

    df_over = _make_minimal_sales(10)
    df_over.loc[4, "unit_price"] = 250.0  # > base_price (200.0)
    with pytest.raises((pandera.errors.SchemaError, pandera.errors.SchemaErrors)):
        validate_sales_df(df_over)


def test_pandera_rejects_non_boolean_stockout() -> None:
    df = _make_minimal_sales(10)
    df["stockout_flag"] = df["stockout_flag"].astype(object)
    df.loc[1, "stockout_flag"] = "yes"
    with pytest.raises((pandera.errors.SchemaError, pandera.errors.SchemaErrors)):
        validate_sales_df(df)


def test_pandera_rejects_non_monotonic_and_duplicate_dates() -> None:
    df_unsorted = _make_minimal_sales(10)
    df_unsorted.loc[[2, 3], "date"] = df_unsorted.loc[[3, 2], "date"].values
    with pytest.raises((pandera.errors.SchemaError, pandera.errors.SchemaErrors)):
        validate_sales_df(df_unsorted)

    df_dup = _make_minimal_sales(10)
    df_dup.loc[5, "date"] = df_dup.loc[4, "date"]
    with pytest.raises((pandera.errors.SchemaError, pandera.errors.SchemaErrors)):
        validate_sales_df(df_dup)


def test_strict_causal_features_no_future_leakage() -> None:
    df = load_and_validate_sales_csv(str(SAMPLE_CSV))
    cutoff = pd.Timestamp("2026-04-15")

    # Mutating future targets & stockouts (> cutoff) must leave features <= cutoff identical
    assert_causal_non_leakage(df, cutoff_date=cutoff)

    # Mutating contemporaneous target & stockout AT cutoff must leave cutoff features identical
    base_feats = build_causal_features(df)
    mutated = df.copy()
    at_cutoff = pd.to_datetime(mutated["date"]) == cutoff
    mutated.loc[at_cutoff, "units_sold"] = 888888
    mutated.loc[at_cutoff, "stockout_flag"] = ~mutated.loc[at_cutoff, "stockout_flag"]
    mutated_feats = build_causal_features(mutated)

    pd.testing.assert_frame_equal(
        base_feats.loc[at_cutoff].reset_index(drop=True),
        mutated_feats.loc[at_cutoff].reset_index(drop=True),
    )


def test_temporal_folds_are_chronological_and_disjoint() -> None:
    df = _make_minimal_sales(90)
    folds = generate_temporal_folds(df["date"], n_folds=3, horizon_days=7, min_train_days=40)
    assert len(folds) == 3

    prev_val_end = None
    for fold in folds:
        assert fold.train_end_date < fold.val_start_date <= fold.val_end_date
        if prev_val_end is not None:
            assert fold.val_start_date > prev_val_end
        prev_val_end = fold.val_end_date


def test_recursive_forecast_never_reads_future_targets() -> None:
    df = _make_minimal_sales(60)
    train_df = df.iloc[:50].copy()
    future_clean = df.iloc[50:][
        ["date", "store_id", "sku", "category", "base_price", "unit_price", "promo_flag"]
    ].copy()

    model = SklearnHGBModel(max_iter=30, random_state=42).fit(train_df)
    preds_clean = model.forecast(history_df=train_df, future_df=future_clean)

    # Even if future_df somehow carried poisoned units_sold/stockout columns, model ignores them
    future_poisoned = future_clean.copy()
    future_poisoned["units_sold"] = 999999
    future_poisoned["stockout_flag"] = True
    preds_poisoned = model.forecast(history_df=train_df, future_df=future_poisoned)

    np.testing.assert_allclose(preds_clean.to_numpy(), preds_poisoned.to_numpy())
