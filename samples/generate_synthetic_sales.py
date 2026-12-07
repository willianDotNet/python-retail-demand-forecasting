"""Deterministic synthetic retail sales generator for Lojas Solstício.

Generates 180 days of daily sales across multiple stores, categories, and SKUs
with weekly seasonality, promotional discounts, and censored demand via stockout_flag.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SkuCatalogItem:
    sku: str
    category: str
    base_price: float
    base_demand: float
    promo_elasticity: float
    weekend_lift: float


CATALOG: tuple[SkuCatalogItem, ...] = (
    SkuCatalogItem("SOL-EL-101", "Eletrônicos", 249.90, 14.0, 1.45, 1.35),
    SkuCatalogItem("SOL-EL-102", "Eletrônicos", 119.90, 22.0, 1.40, 1.28),
    SkuCatalogItem("SOL-CC-201", "Casa & Cozinha", 189.00, 11.0, 1.50, 1.40),
    SkuCatalogItem("SOL-CC-202", "Casa & Cozinha", 89.90, 26.0, 1.35, 1.25),
    SkuCatalogItem("SOL-VS-301", "Vestuário", 299.00, 9.0, 1.55, 1.45),
    SkuCatalogItem("SOL-VS-302", "Vestuário", 79.90, 30.0, 1.38, 1.32),
)

STORES: dict[str, float] = {
    "SOL-SP-01": 1.20,
    "SOL-RJ-01": 0.90,
}


def generate_synthetic_sales(
    days: int = 180,
    start_date: str = "2026-01-01",
    seed: int = 42,
) -> pd.DataFrame:
    """Generate deterministic daily synthetic sales for Lojas Solstício."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, periods=days, freq="D")

    rows: list[dict[str, object]] = []
    for store_id, store_mult in STORES.items():
        for item in CATALOG:
            # Start with healthy inventory (~5 days of base demand)
            on_hand = int(round(item.base_demand * store_mult * 5.0))
            reorder_point = int(round(item.base_demand * store_mult * 2.5))
            restock_batch = int(round(item.base_demand * store_mult * 6.0))

            # Deterministic promo schedule windows + occasional flash promos
            promo_offset = int(rng.integers(0, 14))
            for day_idx, dt in enumerate(dates):
                dow = dt.day_of_week  # 0=Mon .. 6=Sun

                # Weekly seasonality profile
                if dow in (4, 5):  # Fri, Sat
                    dow_factor = item.weekend_lift
                elif dow == 6:  # Sun
                    dow_factor = 1.0 + (item.weekend_lift - 1.0) * 0.65
                elif dow in (1, 2):  # Tue, Wed trough
                    dow_factor = 0.85
                else:
                    dow_factor = 1.0

                # Smooth seasonal trend over the 180-day horizon
                seasonal_wave = 1.0 + 0.12 * np.sin(2.0 * np.pi * day_idx / 90.0)

                # Periodic promotional windows (~3 days every 21 days)
                is_promo = ((day_idx + promo_offset) % 21) in (0, 1, 2)
                if is_promo:
                    discount_rate = float(rng.choice([0.15, 0.20, 0.25]))
                    unit_price = round(item.base_price * (1.0 - discount_rate), 2)
                    promo_mult = item.promo_elasticity
                else:
                    unit_price = round(item.base_price, 2)
                    promo_mult = 1.0

                # Replenishment arrival at start of day when stock was low
                if on_hand <= reorder_point and (day_idx % 3 == 0):
                    on_hand += restock_batch

                # Occasional delayed replenishment creates realistic stockouts (~5-8% of days)
                if day_idx % 37 == 18 and on_hand > int(item.base_demand * store_mult):
                    on_hand = max(2, int(item.base_demand * store_mult * 0.45))

                expected_lambda = max(
                    0.5,
                    item.base_demand * store_mult * dow_factor * seasonal_wave * promo_mult,
                )
                latent_demand = int(rng.poisson(lam=expected_lambda))

                # Censored demand when available stock is exhausted
                if latent_demand >= on_hand:
                    units_sold = int(on_hand)
                    stockout_flag = True
                    on_hand_end = 0
                else:
                    units_sold = int(latent_demand)
                    stockout_flag = False
                    on_hand_end = int(on_hand - units_sold)

                on_hand = on_hand_end

                rows.append(
                    {
                        "date": dt.strftime("%Y-%m-%d"),
                        "store_id": store_id,
                        "sku": item.sku,
                        "category": item.category,
                        "base_price": round(item.base_price, 2),
                        "unit_price": unit_price,
                        "promo_flag": bool(is_promo),
                        "stockout_flag": bool(stockout_flag),
                        "on_hand_units": on_hand_end,
                        "units_sold": units_sold,
                    }
                )

    df = pd.DataFrame(rows)
    df = df.sort_values(["store_id", "sku", "date"]).reset_index(drop=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic retail sales dataset for Lojas Solstício."
    )
    parser.add_argument("--days", type=int, default=180)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "synthetic_sales.csv",
    )
    args = parser.parse_args()

    df = generate_synthetic_sales(days=args.days, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Generated {len(df)} rows into {args.output}")


if __name__ == "__main__":
    main()
