"""Tests for the sample demand data generator.

Runs the CLI script and validates the output CSV against expected schema,
value ranges, and embedded statistical patterns (seasonality, regime change).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Allow importing the generator even though it lives outside the backend
# package — we reference it by path via subprocess or direct import.
import sys

_SAMPLE_DATA_DIR = Path(__file__).resolve().parents[2] / "sample-data"
sys.path.insert(0, str(_SAMPLE_DATA_DIR))

from generate_demand_data import generate_demand_data  # noqa: E402


# ── Fixture ──────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def demand_df() -> pd.DataFrame:
    """Generate the default dataset once for all tests in this module."""
    return generate_demand_data(
        num_products=5,
        start_date=date(2023, 1, 1),
        end_date=date(2024, 12, 31),
        seed=42,
    )


# ── Schema tests ─────────────────────────────────────────────────────────────


class TestSchema:
    """Verify columns, types, and basic constraints."""

    EXPECTED_COLUMNS = {
        "date",
        "product_id",
        "demand",
        "price",
        "promotion",
        "day_of_week",
        "month",
        "is_holiday",
    }

    def test_columns_present(self, demand_df: pd.DataFrame) -> None:
        assert set(demand_df.columns) == self.EXPECTED_COLUMNS

    def test_row_count(self, demand_df: pd.DataFrame) -> None:
        # 731 days (2023-01-01 to 2024-12-31 inclusive) x 5 products
        assert len(demand_df) == 731 * 5

    def test_product_count(self, demand_df: pd.DataFrame) -> None:
        products = demand_df["product_id"].unique()
        assert len(products) == 5
        for i in range(1, 6):
            assert f"SKU_{i:03d}" in products

    def test_date_range(self, demand_df: pd.DataFrame) -> None:
        dates = pd.to_datetime(demand_df["date"])
        assert dates.min() == pd.Timestamp("2023-01-01")
        assert dates.max() == pd.Timestamp("2024-12-31")

    def test_demand_non_negative(self, demand_df: pd.DataFrame) -> None:
        assert (demand_df["demand"] >= 0).all()

    def test_promotion_binary(self, demand_df: pd.DataFrame) -> None:
        assert set(demand_df["promotion"].unique()).issubset({0, 1})

    def test_day_of_week_range(self, demand_df: pd.DataFrame) -> None:
        assert demand_df["day_of_week"].min() >= 0
        assert demand_df["day_of_week"].max() <= 6

    def test_month_range(self, demand_df: pd.DataFrame) -> None:
        assert demand_df["month"].min() >= 1
        assert demand_df["month"].max() <= 12

    def test_is_holiday_binary(self, demand_df: pd.DataFrame) -> None:
        assert set(demand_df["is_holiday"].unique()).issubset({0, 1})

    def test_price_positive(self, demand_df: pd.DataFrame) -> None:
        assert (demand_df["price"] > 0).all()


# ── Statistical pattern tests ────────────────────────────────────────────────


class TestPatterns:
    """Verify that the embedded signals are actually present in the data."""

    def test_weekday_higher_than_weekend(self, demand_df: pd.DataFrame) -> None:
        """Average weekday demand should exceed average weekend demand."""
        weekday_mean = demand_df.loc[demand_df["day_of_week"] < 5, "demand"].mean()
        weekend_mean = demand_df.loc[demand_df["day_of_week"] >= 5, "demand"].mean()
        assert weekday_mean > weekend_mean

    def test_november_december_peak(self, demand_df: pd.DataFrame) -> None:
        """Nov-Dec demand should be higher than the annual average."""
        overall_mean = demand_df["demand"].mean()
        holiday_mean = demand_df.loc[demand_df["month"].isin([11, 12]), "demand"].mean()
        assert holiday_mean > overall_mean

    def test_promotional_lift(self, demand_df: pd.DataFrame) -> None:
        """Promo-day demand should exceed non-promo demand."""
        promo_mean = demand_df.loc[demand_df["promotion"] == 1, "demand"].mean()
        no_promo_mean = demand_df.loc[demand_df["promotion"] == 0, "demand"].mean()
        assert promo_mean > no_promo_mean

    def test_regime_change_detectable(self, demand_df: pd.DataFrame) -> None:
        """Mean demand should drop after the regime change (~18 months in).

        The regime change starts around day 540 (18*30). To avoid seasonality
        confounds (Nov/Dec holiday spike masks the drop), we compare the same
        calendar months (Jul-Oct) across year 1 (pre-regime) and year 2
        (post-regime) for each product.
        """
        dates = pd.to_datetime(demand_df["date"])
        # Jul-Oct avoids Nov/Dec peak and Jan/Feb month-start effects
        neutral_months = {7, 8, 9, 10}

        year1 = demand_df.loc[
            (dates.dt.year == 2023) & (dates.dt.month.isin(neutral_months))
        ]
        year2 = demand_df.loc[
            (dates.dt.year == 2024) & (dates.dt.month.isin(neutral_months))
        ]

        for sku in demand_df["product_id"].unique():
            mean_y1 = year1.loc[year1["product_id"] == sku, "demand"].mean()
            mean_y2 = year2.loc[year2["product_id"] == sku, "demand"].mean()
            # Year-over-year growth trend is ~5 %, but the regime change drops
            # demand ~15 %. Net effect should still be a decrease.
            assert mean_y2 < mean_y1, (
                f"{sku}: expected post-regime demand ({mean_y2:.1f}) "
                f"< pre-regime demand ({mean_y1:.1f})"
            )

    def test_regime_change_increases_volatility(self, demand_df: pd.DataFrame) -> None:
        """Demand volatility (std/mean) should increase after the regime change."""
        dates = pd.to_datetime(demand_df["date"])
        start = dates.min()

        cutoff = start + pd.Timedelta(days=17 * 30)
        late_start = start + pd.Timedelta(days=20 * 30)

        before = demand_df.loc[dates < cutoff]
        after = demand_df.loc[dates >= late_start]

        # Use coefficient of variation to normalize across products
        cv_before_vals = []
        cv_after_vals = []
        for sku in demand_df["product_id"].unique():
            b = before.loc[before["product_id"] == sku, "demand"]
            a = after.loc[after["product_id"] == sku, "demand"]
            if b.mean() > 0 and a.mean() > 0:
                cv_before_vals.append(b.std() / b.mean())
                cv_after_vals.append(a.std() / a.mean())

        avg_cv_before = np.mean(cv_before_vals)
        avg_cv_after = np.mean(cv_after_vals)
        assert avg_cv_after > avg_cv_before


# ── CLI argument validation ──────────────────────────────────────────────────


class TestGeneratorArgs:
    """Edge-case argument handling."""

    def test_single_product(self) -> None:
        df = generate_demand_data(
            num_products=1,
            start_date=date(2024, 1, 1),
            end_date=date(2024, 1, 31),
            seed=99,
        )
        assert len(df["product_id"].unique()) == 1
        assert len(df) == 31

    def test_invalid_date_range_raises(self) -> None:
        with pytest.raises(ValueError, match="end_date must be after start_date"):
            generate_demand_data(
                num_products=1,
                start_date=date(2024, 6, 1),
                end_date=date(2024, 1, 1),
                seed=42,
            )

    def test_reproducibility(self) -> None:
        """Same seed should produce identical output."""
        df1 = generate_demand_data(1, date(2024, 1, 1), date(2024, 3, 1), seed=7)
        df2 = generate_demand_data(1, date(2024, 1, 1), date(2024, 3, 1), seed=7)
        pd.testing.assert_frame_equal(df1, df2)
