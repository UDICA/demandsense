#!/usr/bin/env python3
"""Generate synthetic daily demand data with realistic patterns.

Produces a CSV with configurable products, date range, and embedded
seasonality, trend, promotional effects, and a regime change — useful for
training and demonstrating drift detection in a forecasting pipeline.

Usage examples:
    # Default: 5 products, 2023-01-01 to 2024-12-31, seed 42
    python generate_demand_data.py

    # Custom range, 8 products, output to stdout
    python generate_demand_data.py --products 8 --start-date 2022-06-01 --output -

    # Reproducible run with a specific seed
    python generate_demand_data.py --seed 123 --output my_data.csv
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


# ── Holiday calendar ─────────────────────────────────────────────────────────

# Major US retail holidays (month, day). Approximate dates — close enough for
# synthetic data that just needs recognizable seasonal spikes.
_HOLIDAYS: set[tuple[int, int]] = {
    (1, 1),    # New Year's Day
    (2, 14),   # Valentine's Day
    (5, 27),   # Memorial Day (approx)
    (7, 4),    # Independence Day
    (9, 2),    # Labor Day (approx)
    (10, 31),  # Halloween
    (11, 23),  # Thanksgiving (approx)
    (11, 24),  # Black Friday (approx)
    (12, 25),  # Christmas
    (12, 31),  # New Year's Eve
}


def _is_holiday(d: date) -> bool:
    """Return True if *d* falls on one of the hard-coded retail holidays."""
    return (d.month, d.day) in _HOLIDAYS


# ── Product definitions ──────────────────────────────────────────────────────

# Base demand levels and price ranges for the first several products.
# If more than 5 products are requested the extras are interpolated.
_PRODUCT_TEMPLATES = [
    {"base_demand": 200, "price_low": 24.99, "price_high": 34.99},
    {"base_demand": 120, "price_low": 14.99, "price_high": 22.99},
    {"base_demand": 300, "price_low": 39.99, "price_high": 59.99},
    {"base_demand": 80,  "price_low": 9.99,  "price_high": 14.99},
    {"base_demand": 170, "price_low": 29.99, "price_high": 44.99},
]


def _get_product_params(index: int) -> dict:
    """Return base demand and price range for product number *index* (0-based)."""
    if index < len(_PRODUCT_TEMPLATES):
        return _PRODUCT_TEMPLATES[index]
    # Interpolate for extra products.
    rng = np.random.default_rng(index)
    return {
        "base_demand": int(rng.integers(50, 300)),
        "price_low": round(float(rng.uniform(8, 40)), 2),
        "price_high": round(float(rng.uniform(41, 65)), 2),
    }


# ── Core generator ───────────────────────────────────────────────────────────


def generate_demand_data(
    num_products: int,
    start_date: date,
    end_date: date,
    seed: int,
) -> pd.DataFrame:
    """Build a DataFrame of synthetic daily demand records.

    The data contains several embedded patterns that a forecasting model should
    be able to learn and that drift detection should eventually flag when the
    regime changes.

    Args:
        num_products: Number of distinct product SKUs.
        start_date: First date in the time range (inclusive).
        end_date: Last date in the time range (inclusive).
        seed: Random seed for reproducibility.

    Returns:
        A DataFrame with columns: date, product_id, demand, price, promotion,
        day_of_week, month, is_holiday.
    """
    rng = np.random.default_rng(seed)
    total_days = (end_date - start_date).days + 1

    if total_days <= 0:
        raise ValueError("end_date must be after start_date")

    dates = [start_date + timedelta(days=i) for i in range(total_days)]

    # Month at which the regime change kicks in (18 months from start).
    regime_change_day = 18 * 30  # approximately 18 months

    rows: list[dict] = []

    for product_idx in range(num_products):
        product_id = f"SKU_{product_idx + 1:03d}"
        params = _get_product_params(product_idx)
        base = params["base_demand"]
        price_low = params["price_low"]
        price_high = params["price_high"]

        for day_idx, d in enumerate(dates):
            # ── Trend: ~5 % annual growth ────────────────────────────────
            annual_fraction = day_idx / 365.0
            trend = 1.0 + 0.05 * annual_fraction

            # ── Weekly seasonality ───────────────────────────────────────
            dow = d.weekday()  # 0=Mon … 6=Sun
            if dow < 5:
                weekly = 1.10 + 0.02 * rng.standard_normal()
            else:
                weekly = 0.80 + 0.02 * rng.standard_normal()

            # ── Monthly seasonality (higher around month-end) ────────────
            dom = d.day
            if dom >= 25:
                monthly = 1.12
            elif dom <= 5:
                monthly = 1.05
            else:
                monthly = 1.0

            # ── Annual seasonality ───────────────────────────────────────
            month = d.month
            if month in (11, 12):
                annual = 1.25  # holiday peak
            elif month in (6, 7, 8):
                annual = 0.90  # summer dip
            else:
                annual = 1.0

            # ── Holiday boost ────────────────────────────────────────────
            holiday = _is_holiday(d)
            holiday_factor = 1.30 if holiday else 1.0

            # ── Promotion (random ~10 % of days, 20-40 % demand lift) ───
            is_promo = int(rng.random() < 0.10)
            promo_factor = 1.0 + is_promo * rng.uniform(0.20, 0.40)

            # ── Regime change at ~month 18 ───────────────────────────────
            # Mean drops 15 %, volatility increases — simulates a market
            # disruption that a drift detector should flag.
            if day_idx >= regime_change_day:
                regime_mean_shift = 0.85
                regime_noise_scale = 1.6
            else:
                regime_mean_shift = 1.0
                regime_noise_scale = 1.0

            # ── Combine ──────────────────────────────────────────────────
            deterministic = (
                base * trend * weekly * monthly * annual * holiday_factor
                * promo_factor * regime_mean_shift
            )
            noise = rng.normal(0, base * 0.08 * regime_noise_scale)
            demand = max(0.0, deterministic + noise)

            # ── Price (slight negative correlation with promotion) ───────
            price_mid = (price_low + price_high) / 2
            price_jitter = rng.uniform(-2, 2)
            if is_promo:
                price = max(price_low, price_mid - abs(price_jitter) - 3)
            else:
                price = min(price_high, price_mid + price_jitter)
            price = round(price, 2)

            rows.append(
                {
                    "date": d.isoformat(),
                    "product_id": product_id,
                    "demand": round(demand, 1),
                    "price": price,
                    "promotion": is_promo,
                    "day_of_week": dow,
                    "month": month,
                    "is_holiday": int(holiday),
                }
            )

    df = pd.DataFrame(rows)
    return df


# ── CLI ──────────────────────────────────────────────────────────────────────


def _parse_date(value: str) -> date:
    """Parse an ISO-format date string."""
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid date: {value!r}. Use YYYY-MM-DD format.")


def main(argv: list[str] | None = None) -> int:
    """Entry point for the demand data generator CLI.

    Args:
        argv: Command-line arguments (defaults to sys.argv[1:]).

    Returns:
        Exit code: 0 on success, 1 on failure.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Generate synthetic daily demand data for multiple products. "
            "The data contains weekly/monthly/annual seasonality, a growth "
            "trend, promotional lifts, and a regime change ~18 months in to "
            "simulate market disruption."
        ),
    )
    parser.add_argument(
        "--products",
        type=int,
        default=5,
        help="Number of product SKUs to generate (default: 5).",
    )
    parser.add_argument(
        "--start-date",
        type=_parse_date,
        default=date(2023, 1, 1),
        help="First date in the data range, YYYY-MM-DD (default: 2023-01-01).",
    )
    parser.add_argument(
        "--end-date",
        type=_parse_date,
        default=date(2024, 12, 31),
        help="Last date in the data range, YYYY-MM-DD (default: 2024-12-31).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="sample-data/demand_history.csv",
        help='Output CSV path, or "-" for stdout (default: sample-data/demand_history.csv).',
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )

    args = parser.parse_args(argv)

    if args.products < 1:
        print("Error: --products must be at least 1.", file=sys.stderr)
        return 1

    if args.end_date <= args.start_date:
        print("Error: --end-date must be after --start-date.", file=sys.stderr)
        return 1

    df = generate_demand_data(
        num_products=args.products,
        start_date=args.start_date,
        end_date=args.end_date,
        seed=args.seed,
    )

    if args.output == "-":
        df.to_csv(sys.stdout, index=False)
    else:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        print(
            f"Wrote {len(df):,} rows ({args.products} products, "
            f"{args.start_date} to {args.end_date}) to {out_path}",
            file=sys.stderr,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
