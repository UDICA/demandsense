"""Tests for the training data validator."""

import numpy as np
import pandas as pd
import pytest

from src.training.validation import DataValidator


@pytest.fixture()
def validator() -> DataValidator:
    """Default DataValidator with standard thresholds."""
    return DataValidator(min_history_days=90, max_nan_fraction=0.1)


@pytest.fixture()
def valid_df() -> pd.DataFrame:
    """A clean DataFrame that passes all validation checks."""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2024-01-01", periods=90, freq="D")
    rows = []
    for pid in ["SKU_001", "SKU_002"]:
        for d in dates:
            rows.append({
                "date": d,
                "product_id": pid,
                "demand": round(rng.uniform(80, 200), 1),
                "price": round(rng.uniform(25, 35), 2),
                "promotion": int(rng.random() < 0.1),
            })
    return pd.DataFrame(rows)


class TestValidData:
    def test_valid_data_passes(self, validator: DataValidator, valid_df: pd.DataFrame) -> None:
        """Clean data with sufficient history passes validation without errors."""
        result = validator.validate(valid_df)
        assert result.is_valid is True
        assert len(result.errors) == 0


class TestRequiredColumns:
    def test_missing_columns(self, validator: DataValidator) -> None:
        """Missing a required column produces an error."""
        df = pd.DataFrame({"date": ["2024-01-01"], "demand": [100]})
        result = validator.validate(df)
        assert result.is_valid is False
        assert any("Missing required columns" in e for e in result.errors)


class TestMinimumHistory:
    def test_short_history(self, validator: DataValidator) -> None:
        """Fewer than min_history_days unique dates produces an error."""
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        df = pd.DataFrame({
            "date": dates,
            "product_id": "SKU_001",
            "demand": range(30),
        })
        result = validator.validate(df)
        assert result.is_valid is False
        assert any("Insufficient history" in e for e in result.errors)


class TestNegativeDemand:
    def test_negative_demand(self, validator: DataValidator, valid_df: pd.DataFrame) -> None:
        """Negative demand values produce an error."""
        df = valid_df.copy()
        df.loc[0, "demand"] = -5.0
        result = validator.validate(df)
        assert result.is_valid is False
        assert any("Negative demand" in e for e in result.errors)


class TestExcessiveNaNs:
    def test_excessive_nans(self, validator: DataValidator, valid_df: pd.DataFrame) -> None:
        """Columns exceeding the NaN fraction threshold produce an error."""
        df = valid_df.copy()
        # Set 50 % of price to NaN — well above the 10 % threshold.
        nan_count = len(df) // 2
        df.loc[df.index[:nan_count], "price"] = np.nan
        result = validator.validate(df)
        assert result.is_valid is False
        assert any("NaN" in e for e in result.errors)


class TestDateGaps:
    def test_date_gaps_warning(self, validator: DataValidator) -> None:
        """A gap > 3 days in a product's date series triggers a warning."""
        dates = list(pd.date_range("2024-01-01", periods=45, freq="D"))
        # Insert a 5-day gap by skipping dates 46-49 and then continuing.
        dates += list(pd.date_range("2024-02-20", periods=50, freq="D"))
        df = pd.DataFrame({
            "date": dates,
            "product_id": "SKU_001",
            "demand": range(len(dates)),
        })
        result = validator.validate(df)
        assert any("gap" in w.lower() for w in result.warnings)


class TestPerProductSufficiency:
    def test_low_product_count_warning(self, validator: DataValidator) -> None:
        """A product with fewer than 30 days triggers a warning."""
        dates_long = pd.date_range("2024-01-01", periods=90, freq="D")
        dates_short = pd.date_range("2024-01-01", periods=10, freq="D")

        rows_long = [
            {"date": d, "product_id": "SKU_001", "demand": 100.0} for d in dates_long
        ]
        rows_short = [
            {"date": d, "product_id": "SKU_002", "demand": 50.0} for d in dates_short
        ]
        df = pd.DataFrame(rows_long + rows_short)
        result = validator.validate(df)
        assert any("SKU_002" in w for w in result.warnings)


class TestOutlierDetection:
    def test_outlier_warning(self, validator: DataValidator, valid_df: pd.DataFrame) -> None:
        """Extreme demand values beyond 3x IQR produce a warning."""
        df = valid_df.copy()
        # Inject a value far outside the normal range.
        df.loc[0, "demand"] = 10_000.0
        result = validator.validate(df)
        assert any("outlier" in w.lower() for w in result.warnings)
