"""Forecast evaluation metrics and model comparison utilities.

Provides individual metric functions (MAE, MAPE, RMSE, coverage) as well as
a convenience wrapper that computes all metrics in one call.  The
:func:`compare_models` helper implements the champion/challenger promotion
logic used by the retraining pipeline.
"""

from __future__ import annotations

import numpy as np


def compute_mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean Absolute Error.

    Args:
        actual: Observed demand values.
        predicted: Model predictions aligned with *actual*.

    Returns:
        The mean of absolute differences between actual and predicted.
    """
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))


def compute_mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean Absolute Percentage Error.

    Observations where ``actual == 0`` are excluded to avoid division by
    zero.  If *all* values are zero the function returns 0.0.

    Args:
        actual: Observed demand values.
        predicted: Model predictions aligned with *actual*.

    Returns:
        MAPE expressed as a percentage (e.g. 7.5 means 7.5 %).
    """
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    mask = a != 0.0
    if not mask.any():
        return 0.0
    return float(np.mean(np.abs((a[mask] - p[mask]) / a[mask])) * 100.0)


def compute_rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Root Mean Squared Error.

    Args:
        actual: Observed demand values.
        predicted: Model predictions aligned with *actual*.

    Returns:
        Square root of the mean squared differences.
    """
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def compute_coverage(
    actual: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    """Fraction of actuals that fall within a prediction interval.

    Args:
        actual: Observed demand values.
        lower: Lower bound of the prediction interval.
        upper: Upper bound of the prediction interval.

    Returns:
        Coverage fraction in ``[0.0, 1.0]``.
    """
    a = np.asarray(actual)
    lo = np.asarray(lower)
    hi = np.asarray(upper)
    if len(a) == 0:
        return 0.0
    return float(np.mean((a >= lo) & (a <= hi)))


def evaluate_forecast(
    actual: np.ndarray,
    predicted: np.ndarray,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute all standard forecast metrics in one call.

    Args:
        actual: Observed demand values.
        predicted: Model predictions aligned with *actual*.
        lower: Optional lower bound of the 90 % prediction interval.
        upper: Optional upper bound of the 90 % prediction interval.

    Returns:
        Dictionary with keys ``mae``, ``mape``, ``rmse``, and — when both
        *lower* and *upper* are provided — ``coverage_90``.
    """
    metrics: dict[str, float] = {
        "mae": compute_mae(actual, predicted),
        "mape": compute_mape(actual, predicted),
        "rmse": compute_rmse(actual, predicted),
    }
    if lower is not None and upper is not None:
        metrics["coverage_90"] = compute_coverage(actual, lower, upper)
    return metrics


def compare_models(
    champion_metrics: dict[str, float],
    challenger_metrics: dict[str, float],
    metric: str = "mae",
    margin: float = 0.05,
) -> str:
    """Determine if the challenger outperforms the champion by the required margin.

    Both *champion_metrics* and *challenger_metrics* must contain the key
    specified by *metric*.  Lower values are assumed to be better.

    Args:
        champion_metrics: Metrics dict for the current production model.
        challenger_metrics: Metrics dict for the new candidate model.
        metric: Which metric to compare on (lower is better).
        margin: Required improvement fraction.  ``0.05`` means the
            challenger must be at least 5 % better than the champion.

    Returns:
        ``"challenger"`` if the challenger wins by at least *margin*,
        ``"champion"`` if the challenger does not improve enough, or
        ``"tie"`` if the two are within 1 % of each other.
    """
    champ_val = champion_metrics[metric]
    chall_val = challenger_metrics[metric]

    # Guard against a zero champion value to avoid division by zero.
    if champ_val == 0.0:
        if chall_val == 0.0:
            return "tie"
        return "champion"  # Can't beat zero.

    improvement = (champ_val - chall_val) / champ_val

    if abs(improvement) < 0.01:
        return "tie"
    if improvement >= margin:
        return "challenger"
    return "champion"
