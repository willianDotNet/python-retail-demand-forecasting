# ADR 001: Anti-Leakage Temporal Validation and Operator-Reviewed Replenishment

- **Status:** Accepted
- **Context:** Lojas Solstício — Demand Forecasting and Replenishment Suggestion

## Context and Problem

In retail demand forecasting, two recurring mistakes compromise ML systems in production:

1. **Temporal leakage:** using random `KFold`, global averages, or contemporaneous variables (such as `stockout_flag[t]` from the same day) artificially inflates offline metrics and produces useless forecasts when the model does not know the future.
2. **Blind purchase order automation:** sending replenishment orders directly to the ERP/supplier from model outputs ignores real commercial constraints (budget, minimum order quantity, planned stockout, or SKU discontinuation).

## Decisions Made

1. **Exclusively temporal validation (expanding/rolling origin) and strictly causal features:**
   - All lags (`lag_1`, `lag_7`, `lag_14`), rolling averages (`rolling_mean_7/14/28`), and stockout indicators (`stockout_rate_7d/14d`, `uncensored_mean_14d`) are shifted with `shift(1)` per `(store_id, sku)`.
   - The test suite automatically validates that mutations in `units_sold` and `stockout_flag` for any date $\ge t$ keep features at time $\le t$ bit-for-bit identical.
2. **Primary metric WAPE accompanied by MAE and RMSE per category:**
   - WAPE ($\sum |y - \hat{y}| / \sum |y|$) avoids division by zero on days with stockouts or zero sales and properly weights higher-turnover SKUs, while MAE and RMSE per category expose local deviations.
3. **Replenishment always created as `PENDING_OPERATOR_REVIEW`:**
   - The calculation `expected_demand + safety_stock - on_hand_units` produces only an auditable recommendation persisted in the database. Only an explicit review call by a human operator (`APPROVED` or `REJECTED` with `operator_id`) changes the state.

## Consequences

- Evaluation metrics are more conservative and realistic than random validations.
- No automatic order is triggered without recorded human approval.
- The future feature horizon assumes a planned price/promotion calendar; if a promotion is not provided in advance, the model projects demand at full price (`base_price`).
