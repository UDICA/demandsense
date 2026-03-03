"""Data validation for the training pipeline.

Runs a battery of checks against a demand DataFrame before it enters the
training pipeline, catching common data quality issues early: missing
columns, insufficient history, gaps, negative demand, excessive NaN values,
per-product sparsity, and statistical outliers.
"""

from __future__ import annotations

import pandas as pd
from pydantic import BaseModel


class ValidationResult(BaseModel):
    """Outcome of a full validation pass over a demand DataFrame.

    Attributes:
        is_valid: ``True`` when no *errors* were found.  Warnings do not
            affect validity.
        warnings: Non-critical issues that deserve attention but do not
            block training.
        errors: Critical problems that must be fixed before training.
    """

    is_valid: bool
    warnings: list[str] = []
    errors: list[str] = []


class DataValidator:
    """Validates demand data before it enters the training pipeline.

    Checks for minimum history length, date gaps, non-negative demand,
    excessive NaN values, and per-product sufficiency.

    Args:
        min_history_days: Minimum number of unique dates required in the
            dataset.  Defaults to ``90``.
        max_nan_fraction: Maximum allowed fraction of NaN values in any
            column.  Defaults to ``0.1`` (10 %).
    """

    _REQUIRED_COLUMNS = {"date", "product_id", "demand"}

    def __init__(
        self,
        min_history_days: int = 90,
        max_nan_fraction: float = 0.1,
    ) -> None:
        self.min_history_days = min_history_days
        self.max_nan_fraction = max_nan_fraction

    def validate(self, df: pd.DataFrame) -> ValidationResult:
        """Run all validation checks on the input DataFrame.

        Expected columns: ``date``, ``product_id``, ``demand``.
        Optional columns: ``price``, ``promotion``.

        Checks (in order):
            1. Required columns exist.
            2. Minimum history length (unique dates).
            3. No date gaps greater than 3 days within any product's series.
            4. Non-negative demand.
            5. NaN fraction per column within threshold.
            6. Per-product sufficiency (>= 30 days each).
            7. Outlier flagging (demand beyond 3x IQR from median).

        Args:
            df: The raw demand DataFrame to validate.

        Returns:
            A :class:`ValidationResult` summarising all findings.
        """
        warnings: list[str] = []
        errors: list[str] = []

        # 1. Required columns.
        missing = self._REQUIRED_COLUMNS - set(df.columns)
        if missing:
            errors.append(f"Missing required columns: {sorted(missing)}")
            # Cannot continue with structural checks if columns are absent.
            return ValidationResult(is_valid=False, warnings=warnings, errors=errors)

        # 2. Minimum history.
        unique_dates = pd.to_datetime(df["date"]).dt.date.nunique()
        if unique_dates < self.min_history_days:
            errors.append(
                f"Insufficient history: {unique_dates} unique dates "
                f"(minimum {self.min_history_days})."
            )

        # 3. Date gaps per product.
        for pid, grp in df.groupby("product_id"):
            dates = pd.to_datetime(grp["date"]).sort_values()
            gaps = dates.diff().dt.days
            max_gap = gaps.max()
            if pd.notna(max_gap) and max_gap > 3:
                warnings.append(
                    f"Product '{pid}' has a date gap of {int(max_gap)} days."
                )

        # 4. Non-negative demand.
        if (df["demand"] < 0).any():
            neg_count = int((df["demand"] < 0).sum())
            errors.append(f"Negative demand values found ({neg_count} rows).")

        # 5. NaN fraction per column.
        for col in df.columns:
            nan_frac = df[col].isna().mean()
            if nan_frac > self.max_nan_fraction:
                errors.append(
                    f"Column '{col}' has {nan_frac:.1%} NaN values "
                    f"(threshold {self.max_nan_fraction:.0%})."
                )

        # 6. Per-product sufficiency.
        for pid, grp in df.groupby("product_id"):
            n_days = pd.to_datetime(grp["date"]).dt.date.nunique()
            if n_days < 30:
                warnings.append(
                    f"Product '{pid}' has only {n_days} days of data "
                    f"(recommended minimum 30)."
                )

        # 7. Outlier flagging.
        q1 = df["demand"].quantile(0.25)
        q3 = df["demand"].quantile(0.75)
        iqr = q3 - q1
        lower_fence = q1 - 3.0 * iqr
        upper_fence = q3 + 3.0 * iqr
        outlier_count = int(((df["demand"] < lower_fence) | (df["demand"] > upper_fence)).sum())
        if outlier_count > 0:
            warnings.append(
                f"{outlier_count} demand values lie beyond 3x IQR from the "
                f"median (potential outliers)."
            )

        return ValidationResult(
            is_valid=len(errors) == 0,
            warnings=warnings,
            errors=errors,
        )
