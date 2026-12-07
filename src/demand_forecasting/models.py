"""Demand forecasting models for Lojas Solstício.

Includes three required model families plus an optional XGBoost adapter:
- SeasonalNaiveBaseline (same weekday 7 days ago)
- StatsmodelsETSModel (Holt-Winters ExponentialSmoothing with SARIMAX/rolling fallback)
- SklearnHGBModel (HistGradientBoostingRegressor with causal lag/promo/stockout features)
- XGBoostModel (optional adapter active when `xgboost` is installed)
"""

from __future__ import annotations

import importlib.util
import warnings
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from demand_forecasting.features import (
    ALL_FEATURE_COLUMNS,
    CATEGORICAL_FEATURE_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    build_causal_features,
)


def is_xgboost_available() -> bool:
    """Return True if optional `xgboost` dependency is importable."""
    return importlib.util.find_spec("xgboost") is not None


class BaseDemandModel(ABC):
    """Unified interface for baseline, statistical, and ML demand forecasters."""

    name: str

    @abstractmethod
    def fit(self, train_df: pd.DataFrame) -> "BaseDemandModel":
        """Fit model state exclusively on historical training data."""

    @abstractmethod
    def forecast(self, history_df: pd.DataFrame, future_df: pd.DataFrame) -> pd.Series:
        """Predict non-negative demand for `future_df` using only `history_df` targets."""


class SeasonalNaiveBaseline(BaseDemandModel):
    """Seasonal naive baseline predicting sales from the same weekday 7 days prior."""

    name = "seasonal_naive"

    def __init__(self, season_length: int = 7) -> None:
        self.season_length = season_length
        self._series_means: dict[tuple[str, str], float] = {}
        self._global_mean: float = 0.0

    def fit(self, train_df: pd.DataFrame) -> "SeasonalNaiveBaseline":
        self._global_mean = float(train_df["units_sold"].mean()) if not train_df.empty else 0.0
        self._series_means = {
            (str(store_id), str(sku)): float(grp["units_sold"].mean())
            for (store_id, sku), grp in train_df.groupby(["store_id", "sku"], sort=False)
        }
        return self

    def forecast(self, history_df: pd.DataFrame, future_df: pd.DataFrame) -> pd.Series:
        hist = history_df.copy()
        hist["date"] = pd.to_datetime(hist["date"])
        fut = future_df.copy()
        fut["date"] = pd.to_datetime(fut["date"])

        lookup: dict[tuple[str, str, pd.Timestamp], float] = {}
        last_by_dow: dict[tuple[str, str, int], float] = {}

        for (store_id, sku), grp in hist.groupby(["store_id", "sku"], sort=False):
            ordered = grp.sort_values("date")
            for row in ordered.itertuples(index=False):
                dt = pd.Timestamp(row.date)
                val = float(row.units_sold)
                lookup[(str(store_id), str(sku), dt)] = val
                last_by_dow[(str(store_id), str(sku), dt.day_of_week)] = val

        preds: list[float] = []
        for row in fut.itertuples(index=False):
            key_store = str(row.store_id)
            key_sku = str(row.sku)
            dt = pd.Timestamp(row.date)
            lag_dt = dt - pd.Timedelta(days=self.season_length)

            if (key_store, key_sku, lag_dt) in lookup:
                pred = lookup[(key_store, key_sku, lag_dt)]
            elif (key_store, key_sku, dt.day_of_week) in last_by_dow:
                pred = last_by_dow[(key_store, key_sku, dt.day_of_week)]
            else:
                pred = self._series_means.get((key_store, key_sku), self._global_mean)

            pred = max(0.0, float(pred))
            preds.append(pred)
            # Allow multi-week horizons (>7 days) to step from prior naive week
            lookup[(key_store, key_sku, dt)] = pred

        return pd.Series(preds, index=future_df.index, dtype=float)


class StatsmodelsETSModel(BaseDemandModel):
    """Per-SKU/store Holt-Winters ExponentialSmoothing with SARIMAX & rolling fallbacks."""

    name = "statsmodels_ets"

    def __init__(self, seasonal_periods: int = 7) -> None:
        self.seasonal_periods = seasonal_periods
        self._series_models: dict[tuple[str, str], object] = {}
        self._series_last_date: dict[tuple[str, str], pd.Timestamp] = {}
        self._series_fallbacks: dict[tuple[str, str], float] = {}
        self._global_mean: float = 0.0

    def fit(self, train_df: pd.DataFrame) -> "StatsmodelsETSModel":
        self._series_models.clear()
        self._series_last_date.clear()
        self._series_fallbacks.clear()
        self._global_mean = float(train_df["units_sold"].mean()) if not train_df.empty else 0.0

        work = train_df.copy()
        work["date"] = pd.to_datetime(work["date"])

        for (store_id, sku), grp in work.groupby(["store_id", "sku"], sort=False):
            ordered = grp.sort_values("date")
            key = (str(store_id), str(sku))
            values = ordered["units_sold"].astype(float).to_numpy()
            self._series_last_date[key] = pd.Timestamp(ordered["date"].iloc[-1])
            self._series_fallbacks[key] = float(np.mean(values[-7:])) if len(values) else 0.0

            fitted = self._fit_single_series(values)
            if fitted is not None:
                self._series_models[key] = fitted

        return self

    def _fit_single_series(self, values: np.ndarray) -> object | None:
        n = len(values)
        if n < 6 or np.allclose(values, values[0]):
            return None

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Primary: Holt-Winters additive seasonality when >= 3 full weeks exist
            if n >= self.seasonal_periods * 3:
                try:
                    model = ExponentialSmoothing(
                        values,
                        trend="add",
                        seasonal="add",
                        seasonal_periods=self.seasonal_periods,
                        initialization_method="estimated",
                    )
                    return model.fit(optimized=True)
                except Exception:
                    pass

            # Secondary: non-seasonal damped/additive ETS for medium series
            if n >= 10:
                try:
                    model = ExponentialSmoothing(
                        values,
                        trend="add",
                        seasonal=None,
                        initialization_method="estimated",
                    )
                    return model.fit(optimized=True)
                except Exception:
                    pass

            # Tertiary: compact SARIMAX fallback for short series
            try:
                sarimax = SARIMAX(
                    values,
                    order=(1, 0, 0),
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                return sarimax.fit(disp=False)
            except Exception:
                return None

    def forecast(self, history_df: pd.DataFrame, future_df: pd.DataFrame) -> pd.Series:
        fut = future_df.copy()
        fut["date"] = pd.to_datetime(fut["date"])

        # Re-fit cleanly if history_df extends beyond the fitted training snapshot
        hist = history_df.copy()
        hist["date"] = pd.to_datetime(hist["date"])
        max_hist_dates = hist.groupby(["store_id", "sku"], sort=False)["date"].max().to_dict()

        forecasts_cache: dict[tuple[str, str], np.ndarray] = {}
        horizons: dict[tuple[str, str], int] = {}

        for (store_id, sku), grp in fut.groupby(["store_id", "sku"], sort=False):
            key = (str(store_id), str(sku))
            hist_end = pd.Timestamp(max_hist_dates.get(key, self._series_last_date.get(key)))
            max_fut_date = pd.Timestamp(grp["date"].max())
            steps = max(1, int((max_fut_date - hist_end).days))
            horizons[key] = steps

            # If history_df is newer than fit() state (e.g., rolling inference), refit on history
            fitted = self._series_models.get(key)
            if key in max_hist_dates and self._series_last_date.get(key) != hist_end:
                sub = hist[(hist["store_id"] == store_id) & (hist["sku"] == sku)].sort_values(
                    "date"
                )
                vals = sub["units_sold"].astype(float).to_numpy()
                fitted = self._fit_single_series(vals)
                fallback = float(np.mean(vals[-7:])) if len(vals) else self._global_mean
            else:
                fallback = self._series_fallbacks.get(key, self._global_mean)

            if fitted is not None:
                try:
                    raw = np.asarray(fitted.forecast(steps), dtype=float)
                    raw = np.nan_to_num(raw, nan=fallback, posinf=fallback, neginf=0.0)
                    forecasts_cache[key] = np.clip(raw, 0.0, None)
                    continue
                except Exception:
                    pass

            forecasts_cache[key] = np.full(steps, max(0.0, fallback), dtype=float)

        preds: list[float] = []
        for row in fut.itertuples(index=False):
            key = (str(row.store_id), str(row.sku))
            hist_end = pd.Timestamp(max_hist_dates.get(key, self._series_last_date.get(key)))
            step_idx = max(0, int((pd.Timestamp(row.date) - hist_end).days) - 1)
            arr = forecasts_cache[key]
            idx = min(step_idx, len(arr) - 1)
            preds.append(max(0.0, float(arr[idx])))

        return pd.Series(preds, index=future_df.index, dtype=float)


class _CausalTreeForecaster(BaseDemandModel):
    """Shared causal feature pipeline and recursive multi-step inference for tree models."""

    def __init__(self) -> None:
        self._pipeline: Pipeline | None = None
        self._global_mean: float = 0.0

    @abstractmethod
    def _build_estimator(self) -> object:
        """Instantiate the underlying regression estimator."""

    def _build_pipeline(self) -> Pipeline:
        cat_cols = list(CATEGORICAL_FEATURE_COLUMNS)
        num_cols = list(NUMERIC_FEATURE_COLUMNS)
        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "cat",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                    cat_cols,
                ),
                ("num", "passthrough", num_cols),
            ],
            remainder="drop",
        )
        return Pipeline(
            steps=[
                ("prep", preprocessor),
                ("model", self._build_estimator()),
            ]
        )

    def fit(self, train_df: pd.DataFrame) -> "_CausalTreeForecaster":
        self._global_mean = float(train_df["units_sold"].mean()) if not train_df.empty else 0.0
        features_df = build_causal_features(train_df)
        y = train_df["units_sold"].astype(float).to_numpy()
        self._pipeline = self._build_pipeline()
        self._pipeline.fit(features_df[list(ALL_FEATURE_COLUMNS)], y)
        return self

    def forecast(self, history_df: pd.DataFrame, future_df: pd.DataFrame) -> pd.Series:
        if self._pipeline is None:
            raise RuntimeError(f"Model '{self.name}' must be fit() before calling forecast().")

        if future_df.empty:
            return pd.Series(dtype=float, index=future_df.index)

        hist = history_df.copy()
        hist["date"] = pd.to_datetime(hist["date"])
        # Retain up to 35 recent days per series for fast, exact lag/rolling computation
        hist = (
            hist.sort_values(["store_id", "sku", "date"])
            .groupby(["store_id", "sku"], sort=False)
            .tail(35)
            .copy()
        )
        # Keep only columns needed by build_causal_features
        keep_cols = [
            "date",
            "store_id",
            "sku",
            "category",
            "base_price",
            "unit_price",
            "promo_flag",
            "stockout_flag",
            "units_sold",
        ]
        buffer_df = hist[keep_cols].copy()

        fut = future_df.copy()
        fut["date"] = pd.to_datetime(fut["date"])
        fut["_orig_pos"] = np.arange(len(fut))

        pred_map: dict[int, float] = {}
        for current_date, day_slice in fut.groupby("date", sort=True):
            step_rows = day_slice[
                ["date", "store_id", "sku", "category", "base_price", "unit_price", "promo_flag"]
            ].copy()
            step_rows["stockout_flag"] = False
            step_rows["units_sold"] = np.nan

            combined = pd.concat([buffer_df, step_rows], ignore_index=True)
            feats = build_causal_features(combined)
            step_feats = feats.iloc[len(buffer_df) :][list(ALL_FEATURE_COLUMNS)]
            raw_preds = np.asarray(self._pipeline.predict(step_feats), dtype=float)
            clipped = np.clip(np.nan_to_num(raw_preds, nan=self._global_mean), 0.0, None)

            step_rows["units_sold"] = clipped
            buffer_df = pd.concat([buffer_df, step_rows], ignore_index=True)

            for orig_pos, pred_val in zip(day_slice["_orig_pos"].to_numpy(), clipped, strict=True):
                pred_map[int(orig_pos)] = float(pred_val)

        ordered_preds = [pred_map[i] for i in range(len(fut))]
        return pd.Series(ordered_preds, index=future_df.index, dtype=float)


class SklearnHGBModel(_CausalTreeForecaster):
    """Global HistGradientBoostingRegressor using strictly causal lag/promo/stockout features."""

    name = "sklearn_hgb"

    def __init__(
        self,
        max_iter: int = 150,
        learning_rate: float = 0.06,
        max_depth: int = 6,
        random_state: int = 42,
    ) -> None:
        super().__init__()
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state

    def _build_estimator(self) -> object:
        # First 3 columns after ColumnTransformer are ordinal-encoded categoricals
        return HistGradientBoostingRegressor(
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            categorical_features=[0, 1, 2],
            random_state=self.random_state,
        )


class XGBoostModel(_CausalTreeForecaster):
    """Optional XGBRegressor adapter activated only when `xgboost` is installed."""

    name = "xgboost"

    def __init__(
        self,
        n_estimators: int = 150,
        learning_rate: float = 0.06,
        max_depth: int = 5,
        random_state: int = 42,
    ) -> None:
        super().__init__()
        if not is_xgboost_available():
            raise ImportError(
                "Optional dependency 'xgboost' is not installed. "
                "Install with `pip install .[xgb]` to enable XGBoostModel."
            )
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state

    def _build_estimator(self) -> object:
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=self.random_state,
            n_jobs=1,
        )


def build_default_models(include_optional_xgb: bool = True) -> list[BaseDemandModel]:
    """Instantiate the required model suite plus optional XGBoost if available."""
    models: list[BaseDemandModel] = [
        SeasonalNaiveBaseline(),
        StatsmodelsETSModel(),
        SklearnHGBModel(),
    ]
    if include_optional_xgb and is_xgboost_available():
        models.append(XGBoostModel())
    return models


def build_future_calendar(history_df: pd.DataFrame, horizon_days: int) -> pd.DataFrame:
    """Construct a future calendar DataFrame for batch inference over `horizon_days`."""
    hist = history_df.copy()
    hist["date"] = pd.to_datetime(hist["date"])
    last_date = hist["date"].max()

    latest_meta = (
        hist.sort_values("date")
        .groupby(["store_id", "sku"], sort=False)
        .tail(1)[["store_id", "sku", "category", "base_price"]]
    )

    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=horizon_days,
        freq="D",
    )
    rows: list[dict[str, object]] = []
    for meta in latest_meta.itertuples(index=False):
        for dt in future_dates:
            rows.append(
                {
                    "date": dt,
                    "store_id": meta.store_id,
                    "sku": meta.sku,
                    "category": meta.category,
                    "base_price": float(meta.base_price),
                    "unit_price": float(meta.base_price),
                    "promo_flag": False,
                }
            )
    return pd.DataFrame(rows).sort_values(["store_id", "sku", "date"]).reset_index(drop=True)
