"""Tests for the feature engineering pipeline."""

import numpy as np
import pandas as pd
import pytest

from src.forecasting.features import FeatureEngineer


@pytest.fixture()
def engineer() -> FeatureEngineer:
    """Default FeatureEngineer with standard window sizes."""
    return FeatureEngineer()


class TestLagFeatures:
    """Lag feature creation and correctness."""

    def test_lag_features_created(
        self, engineer: FeatureEngineer, sample_demand_df: pd.DataFrame
    ) -> None:
        """Lag columns exist and contain the correct shifted values."""
        result = engineer.create_features(sample_demand_df, product_id="SKU_001")

        for lag in [7, 14, 28]:
            col = f"demand_lag_{lag}"
            assert col in result.columns, f"{col} missing from output"

        # Verify actual values: row 0 in the output corresponds to the first
        # row after NaN warm-up.  For lag_7 the value should equal demand 7
        # rows earlier in the *sorted, single-product* series.
        sku = sample_demand_df.loc[sample_demand_df["product_id"] == "SKU_001"].copy()
        sku = sku.sort_values("date").reset_index(drop=True)
        # Pick a row safely past the warm-up period.
        idx = 28  # first valid index after max(lag_windows)=28
        expected_lag_7 = sku.loc[idx - 7, "demand"]
        # Find that date in the result.
        target_date = sku.loc[idx, "date"]
        row = result.loc[result["date"] == target_date]
        assert not row.empty, "Expected date not found in output"
        assert row.iloc[0]["demand_lag_7"] == pytest.approx(expected_lag_7)


class TestRollingStats:
    """Rolling window statistics."""

    def test_rolling_stats_created(
        self, engineer: FeatureEngineer, sample_demand_df: pd.DataFrame
    ) -> None:
        """Rolling mean/std/min/max columns exist for each configured window."""
        result = engineer.create_features(sample_demand_df, product_id="SKU_001")

        for window in [7, 14, 28]:
            for stat in ["mean", "std", "min", "max"]:
                col = f"demand_rolling_{stat}_{window}"
                assert col in result.columns, f"{col} missing from output"

        # Spot-check rolling_mean_7 for a specific row.
        sku = sample_demand_df.loc[sample_demand_df["product_id"] == "SKU_001"].copy()
        sku = sku.sort_values("date").reset_index(drop=True)
        idx = 28
        expected_mean = sku["demand"].iloc[idx - 7 + 1 : idx + 1].mean()
        target_date = sku.loc[idx, "date"]
        row = result.loc[result["date"] == target_date]
        assert row.iloc[0]["demand_rolling_mean_7"] == pytest.approx(expected_mean)


class TestCalendarFeatures:
    """Calendar / date-derived features."""

    def test_calendar_features(
        self, engineer: FeatureEngineer, sample_demand_df: pd.DataFrame
    ) -> None:
        """All calendar columns exist with correct value ranges."""
        result = engineer.create_features(sample_demand_df, product_id="SKU_001")

        assert result["day_of_week"].between(0, 6).all()
        assert result["month"].between(1, 12).all()
        assert result["quarter"].between(1, 4).all()
        assert result["week_of_year"].between(1, 53).all()
        assert set(result["is_weekend"].unique()).issubset({0, 1})
        assert set(result["is_month_start"].unique()).issubset({0, 1})
        assert set(result["is_month_end"].unique()).issubset({0, 1})


class TestNaNHandling:
    """Warm-up period NaN removal."""

    def test_nan_rows_dropped(
        self, engineer: FeatureEngineer, sample_demand_df: pd.DataFrame
    ) -> None:
        """Output contains no NaN values in any feature column."""
        result = engineer.create_features(sample_demand_df, product_id="SKU_001")
        feature_cols = [c for c in engineer.get_feature_names() if c in result.columns]
        assert not result[feature_cols].isna().any().any()


class TestProductFiltering:
    """Single-product filtering."""

    def test_single_product_filter(
        self, engineer: FeatureEngineer, sample_demand_df: pd.DataFrame
    ) -> None:
        """Filtering by product_id returns data for that product only."""
        result = engineer.create_features(sample_demand_df, product_id="SKU_002")
        # The original DF has 90 rows per product; after warm-up we should
        # have fewer than 90 but more than 0.
        assert 0 < len(result) < 90


class TestFeatureNameConsistency:
    """Feature name list matches actual output columns."""

    def test_feature_names_match_columns(
        self, engineer: FeatureEngineer, sample_demand_df: pd.DataFrame
    ) -> None:
        """get_feature_names() matches the columns actually present (minus date & target)."""
        result = engineer.create_features(sample_demand_df, product_id="SKU_001")
        feature_names = engineer.get_feature_names()
        output_features = [c for c in result.columns if c not in ("date", "demand")]
        # Every column in the output (other than date/demand) must be in the
        # feature name list, and vice-versa for features that are present.
        assert set(output_features) == {n for n in feature_names if n in result.columns}


class TestPassthroughColumns:
    """External regressor pass-through."""

    def test_passthrough_columns(
        self, engineer: FeatureEngineer, sample_demand_df: pd.DataFrame
    ) -> None:
        """Price and promotion columns pass through when present in input."""
        result = engineer.create_features(sample_demand_df, product_id="SKU_001")
        assert "price" in result.columns
        assert "promotion" in result.columns

    def test_missing_passthrough_columns(self, engineer: FeatureEngineer) -> None:
        """Features still work when price/promotion are absent from input."""
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        df = pd.DataFrame({
            "date": dates,
            "product_id": "SKU_001",
            "demand": range(60),
        })
        result = engineer.create_features(df, product_id="SKU_001")
        # Should not contain price/promotion columns since the input lacked them.
        assert "price" not in result.columns
        assert "promotion" not in result.columns
        # But the rest of the features should still be present.
        assert "demand_lag_7" in result.columns


class TestCustomWindows:
    """Custom lag and rolling window sizes."""

    def test_custom_windows(self, sample_demand_df: pd.DataFrame) -> None:
        """Custom lag_windows=[3,7] produces the correct feature columns."""
        eng = FeatureEngineer(lag_windows=[3, 7], rolling_windows=[3, 7])
        result = eng.create_features(sample_demand_df, product_id="SKU_001")

        assert "demand_lag_3" in result.columns
        assert "demand_lag_7" in result.columns
        assert "demand_lag_14" not in result.columns
        assert "demand_lag_28" not in result.columns

        assert "demand_rolling_mean_3" in result.columns
        assert "demand_rolling_mean_7" in result.columns
        assert "demand_rolling_mean_14" not in result.columns


class TestTargetColumn:
    """Target column accessor."""

    def test_target_column(self, engineer: FeatureEngineer) -> None:
        assert engineer.get_target_column() == "demand"
