"""Population Stability Index (PSI) and target-mean shift drift monitoring."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from demand_forecasting.features import build_causal_features
from demand_forecasting.schemas import DriftReport, FeatureDriftMetric

DEFAULT_MONITORED_FEATURES: tuple[str, ...] = (
    "unit_price",
    "discount_pct",
    "promo_flag_num",
    "rolling_mean_7",
    "stockout_rate_7d",
)


def compute_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    bins: int = 10,
    eps: float = 1e-4,
) -> float:
    """Compute Population Stability Index (PSI) between reference (`expected`) and `actual`.

    Uses quantile bin edges fitted on `expected`. Handles constant/degenerate distributions
    safely without division by zero.
    """
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]

    if len(exp) == 0 or len(act) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))

    # Degenerate constant reference: compare value equality vs outside
    if len(edges) < 2:
        ref_val = exp[0]
        match_rate = float(np.mean(np.isclose(act, ref_val)))
        p_exp = np.array([1.0 - eps, eps])
        p_act = np.clip(np.array([match_rate, 1.0 - match_rate]), eps, 1.0)
        p_act = p_act / p_act.sum()
        return float(np.sum((p_act - p_exp) * np.log(p_act / p_exp)))

    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    exp_pct = (exp_counts + eps) / (len(exp) + eps * len(exp_counts))
    act_pct = (act_counts + eps) / (len(act) + eps * len(act_counts))

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return max(0.0, psi)


def _classify_psi(
    psi: float, warn_threshold: float, alert_threshold: float
) -> Literal["OK", "WARNING", "ALERT"]:
    if psi >= alert_threshold:
        return "ALERT"
    if psi >= warn_threshold:
        return "WARNING"
    return "OK"


def detect_drift(
    reference_df: pd.DataFrame,
    recent_df: pd.DataFrame,
    monitored_features: tuple[str, ...] = DEFAULT_MONITORED_FEATURES,
    psi_warning_threshold: float = 0.10,
    psi_alert_threshold: float = 0.25,
    target_shift_alert_threshold: float = 0.20,
) -> DriftReport:
    """Compare a reference training window against a recent window for feature & target drift."""
    ref = reference_df.copy()
    rec = recent_df.copy()
    ref["date"] = pd.to_datetime(ref["date"])
    rec["date"] = pd.to_datetime(rec["date"])

    ref_feats = build_causal_features(ref)
    rec_feats = build_causal_features(rec)

    feature_psi: dict[str, FeatureDriftMetric] = {}
    alerts: list[str] = []

    for col in monitored_features:
        if col not in ref_feats.columns or col not in rec_feats.columns:
            continue
        psi_val = compute_psi(
            ref_feats[col].to_numpy(dtype=float),
            rec_feats[col].to_numpy(dtype=float),
        )
        status = _classify_psi(psi_val, psi_warning_threshold, psi_alert_threshold)
        feature_psi[col] = FeatureDriftMetric(
            feature=col,
            psi=round(psi_val, 4),
            status=status,
        )
        if status == "ALERT":
            alerts.append(
                f"Feature '{col}' PSI={psi_val:.3f} exceeds alert threshold "
                f"{psi_alert_threshold:.2f}."
            )
        elif status == "WARNING":
            alerts.append(
                f"Feature '{col}' PSI={psi_val:.3f} exceeds warning threshold "
                f"{psi_warning_threshold:.2f}."
            )

    target_mean_ref = float(ref["units_sold"].mean()) if not ref.empty else 0.0
    target_mean_recent = float(rec["units_sold"].mean()) if not rec.empty else 0.0
    target_shift_pct = (
        abs(target_mean_recent - target_mean_ref) / max(abs(target_mean_ref), 1e-9)
    )
    target_drift_alert = target_shift_pct >= target_shift_alert_threshold
    if target_drift_alert:
        alerts.append(
            f"Target mean units_sold shifted by {target_shift_pct * 100:.1f}% "
            f"(ref={target_mean_ref:.2f}, recent={target_mean_recent:.2f})."
        )

    max_psi = max((m.psi for m in feature_psi.values()), default=0.0)
    if target_drift_alert or any(m.status == "ALERT" for m in feature_psi.values()):
        overall_status: Literal["OK", "WARNING", "ALERT"] = "ALERT"
    elif any(m.status == "WARNING" for m in feature_psi.values()):
        overall_status = "WARNING"
    else:
        overall_status = "OK"

    ref_window_str = (
        f"{ref['date'].min().strftime('%Y-%m-%d')}..{ref['date'].max().strftime('%Y-%m-%d')}"
        if not ref.empty
        else "empty"
    )
    rec_window_str = (
        f"{rec['date'].min().strftime('%Y-%m-%d')}..{rec['date'].max().strftime('%Y-%m-%d')}"
        if not rec.empty
        else "empty"
    )

    return DriftReport(
        reference_window=ref_window_str,
        recent_window=rec_window_str,
        reference_rows=len(ref),
        recent_rows=len(rec),
        target_mean_ref=round(target_mean_ref, 4),
        target_mean_recent=round(target_mean_recent, 4),
        target_shift_pct=round(target_shift_pct, 4),
        target_drift_alert=target_drift_alert,
        feature_psi=feature_psi,
        max_psi=round(max_psi, 4),
        drift_status=overall_status,
        alerts=alerts,
    )
