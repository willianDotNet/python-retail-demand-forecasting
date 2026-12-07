"""CLI runner to execute temporal model comparison and print benchmark metrics."""

from __future__ import annotations

import argparse
from pathlib import Path

from demand_forecasting.evaluation import evaluate_and_compare_models
from demand_forecasting.schemas import load_and_validate_sales_csv

DEFAULT_CSV = Path(__file__).resolve().parents[2] / "samples" / "synthetic_sales.csv"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Lojas Solstício demand forecasting temporal CV comparison."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--horizon-days", type=int, default=7)
    parser.add_argument("--n-folds", type=int, default=3)
    parser.add_argument("--min-train-days", type=int, default=90)
    args = parser.parse_args()

    df = load_and_validate_sales_csv(str(args.data))
    result, _, batch_df = evaluate_and_compare_models(
        sales_df=df,
        horizon_days=args.horizon_days,
        n_folds=args.n_folds,
        min_train_days=args.min_train_days,
    )

    print(f"Dataset hash: {result.dataset_hash} | Rows: {result.dataset_rows}")
    print(f"MLflow run_id: {result.run_id} | Best model: {result.best_model}")
    print("-" * 72)
    for m in result.models:
        print(
            f"{m.model_name:<18} MAE={m.mae:.4f}  RMSE={m.rmse:.4f}  "
            f"WAPE={m.wape:.4f}  (folds={m.n_folds}, n={m.n_predictions})"
        )
        for cat, cm in sorted(m.category_metrics.items()):
            print(f"   - {cat:<15} MAE={cm.mae:.4f}  RMSE={cm.rmse:.4f}  WAPE={cm.wape:.4f}")
    print("-" * 72)
    print(f"Generated {len(batch_df)} batch forecast rows for next {args.horizon_days} days.")


if __name__ == "__main__":
    main()
