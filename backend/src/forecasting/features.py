"""Feature engineering pipeline for demand forecasting.

Transforms raw demand time series into a tabular feature matrix suitable for
tree-based and other supervised learning models.  Features include lagged
demand values, rolling window statistics, calendar attributes, and optional
external regressors such as price and promotion flags.
"""

from __future__ import annotations

import pandas as pd


class FeatureEngineer:
    """Transforms raw demand data into features for the forecasting model.

    Creates lag features, rolling statistics, calendar features, and passes
    through external regressors (price, promotion) when available.

    Args:
        lag_windows: Lag offsets in days for demand history features.
            Defaults to ``[7, 14, 28]``.
        rolling_windows: Window sizes in days for rolling aggregation
            statistics.  Defaults to ``[7, 14, 28]``.
    """

    _TARGET = "demand"

    def __init__(
        self,
        lag_windows: list[int] | None = None,
        rolling_windows: list[int] | None = None,
    ) -> None:
        self.lag_windows: list[int] = lag_windows if lag_windows is not None else [7, 14, 28]
        self.rolling_windows: list[int] = (
            rolling_windows if rolling_windows is not None else [7, 14, 28]
        )

    # ── Public API ────────────────────────────────────────────────────────

    def create_features(
        self,
        df: pd.DataFrame,
        product_id: str | None = None,
    ) -> pd.DataFrame:
        """Build the full feature matrix from raw demand data.

        Args:
            df: Raw data with columns ``date``, ``product_id``, ``demand``,
                and optionally ``price`` and ``promotion``.
            product_id: If provided, filter to this product before building
                features.

        Returns:
            DataFrame with all engineered features.  Rows containing NaN
            values from the lag / rolling warm-up period are dropped.
        """
        work = df.copy()

        # 1. Filter to a single product when requested.
        if product_id is not None:
            work = work.loc[work["product_id"] == product_id].copy()

        # 2. Sort chronologically.
        work = work.sort_values("date").reset_index(drop=True)

        # 3. Lag features.
        for lag in self.lag_windows:
            work[f"demand_lag_{lag}"] = work[self._TARGET].shift(lag)

        # 4. Rolling window statistics.
        for window in self.rolling_windows:
            rolling = work[self._TARGET].rolling(window=window)
            work[f"demand_rolling_mean_{window}"] = rolling.mean()
            work[f"demand_rolling_std_{window}"] = rolling.std()
            work[f"demand_rolling_min_{window}"] = rolling.min()
            work[f"demand_rolling_max_{window}"] = rolling.max()

        # 5. Calendar features.
        dt = pd.to_datetime(work["date"])
        work["day_of_week"] = dt.dt.dayofweek  # 0 = Monday … 6 = Sunday
        work["month"] = dt.dt.month
        work["quarter"] = dt.dt.quarter
        work["week_of_year"] = dt.dt.isocalendar().week.astype(int)
        work["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)
        work["is_month_start"] = dt.dt.is_month_start.astype(int)
        work["is_month_end"] = dt.dt.is_month_end.astype(int)

        # 6. Holiday flag: pass through if present, otherwise default to 0.
        if "is_holiday" not in work.columns:
            work["is_holiday"] = 0

        # 7. External regressors — keep price and promotion when available.
        #    (They already exist in *work* if the input contained them.)

        # 8. Drop warm-up rows that contain NaN from lag / rolling operations.
        feature_cols = self.get_feature_names()
        cols_present = [c for c in feature_cols if c in work.columns]
        work = work.dropna(subset=cols_present).reset_index(drop=True)

        # 9. Return only relevant columns: date, target, and features.
        keep = ["date", self._TARGET] + [c for c in feature_cols if c in work.columns]
        return pd.DataFrame(work[keep])

    def get_feature_names(self) -> list[str]:
        """Return an ordered list of all feature column names this engineer produces.

        The list does **not** include the target column (``demand``) or the
        ``date`` column.
        """
        names: list[str] = []

        # Lag features.
        for lag in self.lag_windows:
            names.append(f"demand_lag_{lag}")

        # Rolling statistics.
        for window in self.rolling_windows:
            names.append(f"demand_rolling_mean_{window}")
            names.append(f"demand_rolling_std_{window}")
            names.append(f"demand_rolling_min_{window}")
            names.append(f"demand_rolling_max_{window}")

        # Calendar features.
        names.extend([
            "day_of_week",
            "month",
            "quarter",
            "week_of_year",
            "is_weekend",
            "is_month_start",
            "is_month_end",
        ])

        # Holiday flag.
        names.append("is_holiday")

        # External regressors (always listed; present only when the input has them).
        names.append("price")
        names.append("promotion")

        return names

    def get_target_column(self) -> str:
        """Return the target column name."""
        return self._TARGET
