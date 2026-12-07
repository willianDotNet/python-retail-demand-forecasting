"""Strictly causal feature engineering for retail demand forecasting.

Guarantees zero temporal leakage: features at timestamp t never access target
`units_sold` or contemporaneous `stockout_flag` at timestamps >= t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC_FEATURE_COLUMNS: tuple[str, ...] = (
    "day_of_week",
    "is_weekend",
    "day_of_month",
    "month",
    "sin_dow",
    "cos_dow",
    "base_price",
    "unit_price",
    "discount_pct",
    "promo_flag_num",
    "promo_lag_1",
    "promo_lag_7",
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_7",
    "rolling_std_7",
    "rolling_mean_14",
    "rolling_mean_28",
    "stockout_lag_1",
    "stockout_rate_7d",
    "stockout_rate_14d",
    "uncensored_mean_14d",
)

CATEGORICAL_FEATURE_COLUMNS: tuple[str, ...] = ("store_id", "sku", "category")
ALL_FEATURE_COLUMNS: tuple[str, ...] = CATEGORICAL_FEATURE_COLUMNS + NUMERIC_FEATURE_COLUMNS


def build_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly causal lag, rolling, calendar, promo, and stockout-aware features.

    Parameters
    ----------
    df:
        Sales DataFrame sorted or unsorted containing at least `date`, `store_id`,
        `sku`, `category`, `base_price`, `unit_price`, `promo_flag`,
        and (optionally for future rows) `units_sold` and `stockout_flag`.

    Returns
    -------
    pd.DataFrame
        Feature DataFrame aligned with the input index (sorted by store_id, sku, date
        internally during group computations and restored to original index order).
    """
    work = df.copy()
    work["_orig_idx"] = np.arange(len(work))
    work["date"] = pd.to_datetime(work["date"])
    work = work.sort_values(["store_id", "sku", "date"]).reset_index(drop=True)

    # Calendar features (derived purely from date t)
    dow = work["date"].dt.day_of_week.astype(float)
    work["day_of_week"] = dow
    work["is_weekend"] = (dow >= 5.0).astype(float)
    work["day_of_month"] = work["date"].dt.day.astype(float)
    work["month"] = work["date"].dt.month.astype(float)
    work["sin_dow"] = np.sin(2.0 * np.pi * dow / 7.0)
    work["cos_dow"] = np.cos(2.0 * np.pi * dow / 7.0)

    # Planned price & promotion features at t (known ex-ante)
    base_price = work["base_price"].astype(float)
    unit_price = work["unit_price"].astype(float)
    work["base_price"] = base_price
    work["unit_price"] = unit_price
    work["discount_pct"] = ((base_price - unit_price) / np.maximum(base_price, 1e-9)).clip(
        lower=0.0
    )
    work["promo_flag_num"] = work["promo_flag"].astype(float)

    grouped = work.groupby(["store_id", "sku"], sort=False)

    # Strictly lagged promotion indicators
    work["promo_lag_1"] = grouped["promo_flag_num"].shift(1).fillna(0.0)
    work["promo_lag_7"] = grouped["promo_flag_num"].shift(7).fillna(0.0)

    # Strictly causal target lags & rolling stats (never touching units_sold[t])
    if "units_sold" in work.columns:
        sales_series = work["units_sold"].astype(float)
    else:
        sales_series = pd.Series(np.nan, index=work.index, dtype=float)

    has_target = "units_sold" in work.columns
    work["_sales_shifted_1"] = (
        grouped["units_sold"].shift(1).astype(float) if has_target else np.nan
    )
    work["lag_1"] = grouped["units_sold"].shift(1).astype(float) if has_target else np.nan
    work["lag_7"] = grouped["units_sold"].shift(7).astype(float) if has_target else np.nan
    work["lag_14"] = grouped["units_sold"].shift(14).astype(float) if has_target else np.nan

    work["rolling_mean_7"] = (
        work.groupby(["store_id", "sku"], sort=False)["_sales_shifted_1"]
        .transform(lambda s: s.rolling(7, min_periods=1).mean())
    )
    work["rolling_std_7"] = (
        work.groupby(["store_id", "sku"], sort=False)["_sales_shifted_1"]
        .transform(lambda s: s.rolling(7, min_periods=1).std())
        .fillna(0.0)
    )
    work["rolling_mean_14"] = (
        work.groupby(["store_id", "sku"], sort=False)["_sales_shifted_1"]
        .transform(lambda s: s.rolling(14, min_periods=1).mean())
    )
    work["rolling_mean_28"] = (
        work.groupby(["store_id", "sku"], sort=False)["_sales_shifted_1"]
        .transform(lambda s: s.rolling(28, min_periods=1).mean())
    )

    # Strictly lagged stockout-aware features (never touching stockout_flag[t])
    if "stockout_flag" in work.columns:
        stockout_float = work["stockout_flag"].fillna(False).astype(float)
    else:
        stockout_float = pd.Series(0.0, index=work.index, dtype=float)

    work["_stockout_shifted_1"] = stockout_float.groupby(
        [work["store_id"], work["sku"]], sort=False
    ).shift(1)
    work["stockout_lag_1"] = work["_stockout_shifted_1"].fillna(0.0)
    work["stockout_rate_7d"] = (
        work.groupby(["store_id", "sku"], sort=False)["_stockout_shifted_1"]
        .transform(lambda s: s.rolling(7, min_periods=1).mean())
        .fillna(0.0)
    )
    work["stockout_rate_14d"] = (
        work.groupby(["store_id", "sku"], sort=False)["_stockout_shifted_1"]
        .transform(lambda s: s.rolling(14, min_periods=1).mean())
        .fillna(0.0)
    )

    # Uncensored demand estimate using strictly prior days without stockout
    if "stockout_flag" in work.columns and "units_sold" in work.columns:
        uncensored = sales_series.where(~work["stockout_flag"].fillna(False).astype(bool))
    else:
        uncensored = sales_series
    work["_uncensored_shifted_1"] = uncensored.groupby(
        [work["store_id"], work["sku"]], sort=False
    ).shift(1)
    work["uncensored_mean_14d"] = (
        work.groupby(["store_id", "sku"], sort=False)["_uncensored_shifted_1"]
        .transform(lambda s: s.rolling(14, min_periods=1).mean())
        .fillna(work["rolling_mean_14"])
    )

    # Restore original input row ordering
    work = work.sort_values("_orig_idx").reset_index(drop=True)
    return work[list(ALL_FEATURE_COLUMNS)].copy()


def assert_causal_non_leakage(df: pd.DataFrame, cutoff_date: str | pd.Timestamp) -> None:
    """Runtime self-check verifying that mutating future targets > cutoff_date
    leaves all engineered features <= cutoff_date bitwise identical.
    """
    cutoff = pd.Timestamp(cutoff_date)
    base_features = build_causal_features(df)

    perturbed = df.copy()
    future_mask = pd.to_datetime(perturbed["date"]) > cutoff
    if not future_mask.any():
        return

    perturbed.loc[future_mask, "units_sold"] = 999999
    perturbed.loc[future_mask, "stockout_flag"] = True
    perturbed_features = build_causal_features(perturbed)

    past_mask = pd.to_datetime(df["date"]) <= cutoff
    pd.testing.assert_frame_equal(
        base_features.loc[past_mask].reset_index(drop=True),
        perturbed_features.loc[past_mask].reset_index(drop=True),
    )
