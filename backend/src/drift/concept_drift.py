"""Concept drift detection via prediction error stream analysis.

Monitors whether the relationship between input features and the target
variable has changed, by looking at how prediction errors evolve over time.
Two complementary methods are used:

- **ADWIN** (ADaptive WINdowing): detects abrupt changes by finding a split
  point where the error distribution's mean is statistically different on
  each side.
- **Page-Hinkley**: detects gradual upward trends in the error mean via a
  cumulative-sum statistic.

If either test fires, the model may be producing forecasts based on
patterns that no longer hold in the real data.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class ConceptDriftResult:
    """Result of concept drift detection on the error stream."""

    drift_detected: bool
    method: str  # "adwin" or "page_hinkley" or "adwin+page_hinkley"
    status: str  # "healthy", "warning", "critical"
    current_error_mean: float
    baseline_error_mean: float | None = None
    details: dict[str, Any] | None = None


class ConceptDriftDetector:
    """Detects concept drift by monitoring prediction error patterns.

    Uses two complementary methods:
    - ADWIN: detects abrupt changes in the error distribution.
    - Page-Hinkley: detects gradual trends in the error mean.

    Args:
        adwin_delta: Confidence parameter for the ADWIN test.  Smaller values
            make the test more sensitive (more false positives).
        ph_delta: Minimum magnitude of change to detect in Page-Hinkley.
        ph_threshold: Cumulative-sum threshold that triggers the
            Page-Hinkley alarm.
        ph_alpha: Exponential moving-average decay for the running mean
            used in Page-Hinkley.
    """

    def __init__(
        self,
        adwin_delta: float = 0.002,
        ph_delta: float = 0.005,
        ph_threshold: float = 50.0,
        ph_alpha: float = 0.9999,
    ) -> None:
        self.adwin_delta = adwin_delta
        self.ph_delta = ph_delta
        self.ph_threshold = ph_threshold
        self.ph_alpha = ph_alpha

    def adwin_test(self, errors: np.ndarray) -> tuple[bool, int | None]:
        """Simplified ADWIN (ADaptive WINdowing) change detection.

        Scans the error stream looking for a split point where the two
        sub-windows (before and after the cut) have statistically different
        means according to a Hoeffding-style bound.

        Args:
            errors: Array of prediction errors (e.g., absolute errors).

        Returns:
            Tuple of ``(drift_detected, change_point_index)``.  If no
            change is found, ``change_point_index`` is ``None``.
        """
        n = len(errors)
        if n < 10:
            return False, None

        # Slide through candidate cut points in the central portion of the
        # window to avoid degenerate tiny sub-windows.
        for cut in range(max(5, n // 4), min(n - 5, 3 * n // 4)):
            left = errors[:cut]
            right = errors[cut:]

            mean_diff = abs(float(left.mean()) - float(right.mean()))

            # Harmonic-mean-like effective sample size.
            m = 1.0 / (1.0 / len(left) + 1.0 / len(right))
            eps_cut = np.sqrt((1.0 / (2.0 * m)) * np.log(4.0 / self.adwin_delta))

            if mean_diff >= eps_cut:
                return True, cut

        return False, None

    def page_hinkley_test(self, errors: np.ndarray) -> tuple[bool, float]:
        """Page-Hinkley test for gradual drift detection.

        Monitors the cumulative sum of deviations from an exponentially
        weighted running mean.  When the statistic exceeds the configured
        threshold, drift is signalled.

        Args:
            errors: Array of prediction errors.

        Returns:
            Tuple of ``(drift_detected, max_deviation)`` where
            *max_deviation* is the peak value of the Page-Hinkley statistic
            observed during the scan.
        """
        n = len(errors)
        if n < 5:
            return False, 0.0

        cumulative = 0.0
        running_mean = 0.0
        min_cumulative = float("inf")
        max_deviation = 0.0

        for i in range(n):
            running_mean = self.ph_alpha * running_mean + (1 - self.ph_alpha) * errors[i]
            cumulative += errors[i] - running_mean - self.ph_delta
            min_cumulative = min(min_cumulative, cumulative)
            deviation = cumulative - min_cumulative
            max_deviation = max(max_deviation, deviation)

            if deviation > self.ph_threshold:
                return True, max_deviation

        return False, max_deviation

    def check_concept_drift(
        self,
        predictions: np.ndarray,
        actuals: np.ndarray,
        baseline_errors: np.ndarray | None = None,
    ) -> ConceptDriftResult:
        """Run both ADWIN and Page-Hinkley on the error stream.

        Args:
            predictions: Recent model predictions.
            actuals: Corresponding actual demand values.
            baseline_errors: Error distribution captured at deployment time
                (optional).  Used only for reporting the baseline mean.

        Returns:
            ``ConceptDriftResult`` with a combined assessment.  Status is
            ``"critical"`` if both tests fire, ``"warning"`` if only one,
            and ``"healthy"`` if neither.
        """
        errors = np.abs(np.asarray(actuals) - np.asarray(predictions))
        current_mean = float(errors.mean()) if len(errors) > 0 else 0.0
        baseline_mean = float(baseline_errors.mean()) if baseline_errors is not None else None

        adwin_drift, adwin_point = self.adwin_test(errors)
        ph_drift, ph_deviation = self.page_hinkley_test(errors)

        # Combine: either test triggering counts.
        if adwin_drift and ph_drift:
            status = "critical"
        elif adwin_drift or ph_drift:
            status = "warning"
        else:
            status = "healthy"

        return ConceptDriftResult(
            drift_detected=adwin_drift or ph_drift,
            method="adwin+page_hinkley",
            status=status,
            current_error_mean=current_mean,
            baseline_error_mean=baseline_mean,
            details={
                "adwin_drift": adwin_drift,
                "adwin_change_point": adwin_point,
                "page_hinkley_drift": ph_drift,
                "page_hinkley_deviation": ph_deviation,
            },
        )
