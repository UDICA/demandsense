"""Tests for the concept drift detector (ADWIN, Page-Hinkley)."""

import numpy as np
import pytest

from src.drift.concept_drift import ConceptDriftDetector, ConceptDriftResult


@pytest.fixture()
def detector() -> ConceptDriftDetector:
    """Return a ConceptDriftDetector with default thresholds."""
    return ConceptDriftDetector()


# ── ADWIN ────────────────────────────────────────────────────────────────────


class TestADWIN:
    """ADWIN adaptive windowing change detection tests."""

    def test_adwin_no_change(self, detector: ConceptDriftDetector) -> None:
        """Stable error stream should not trigger ADWIN."""
        rng = np.random.default_rng(42)
        errors = rng.normal(5.0, 1.0, size=100)
        drift, point = detector.adwin_test(errors)
        assert drift is False
        assert point is None

    def test_adwin_detects_change(self, detector: ConceptDriftDetector) -> None:
        """A clear mean shift mid-stream should be detected by ADWIN.

        First 50 errors ~ N(5, 1), next 50 errors ~ N(15, 1).
        """
        rng = np.random.default_rng(42)
        low_errors = rng.normal(5.0, 1.0, size=50)
        high_errors = rng.normal(15.0, 1.0, size=50)
        errors = np.concatenate([low_errors, high_errors])

        drift, point = detector.adwin_test(errors)
        assert drift is True
        assert point is not None
        # The detected change point should be somewhere near the true split at 50.
        assert 25 <= point <= 75, f"Change point {point} too far from true split at 50"

    def test_adwin_short_sequence(self, detector: ConceptDriftDetector) -> None:
        """Sequences shorter than 10 elements should return False."""
        short = np.array([1.0, 2.0, 3.0])
        drift, point = detector.adwin_test(short)
        assert drift is False
        assert point is None


# ── Page-Hinkley ─────────────────────────────────────────────────────────────


class TestPageHinkley:
    """Page-Hinkley gradual drift detection tests."""

    def test_page_hinkley_no_drift(self) -> None:
        """Stable error stream should not trigger Page-Hinkley.

        Uses a high threshold relative to the error magnitude to ensure
        that random variation in a stable stream does not trip the alarm.
        """
        rng = np.random.default_rng(42)
        # Small zero-centered fluctuations — no sustained upward trend.
        errors = rng.normal(0.0, 1.0, size=100)
        # Use a threshold that is generous relative to these fluctuations.
        detector = ConceptDriftDetector(
            ph_delta=0.005, ph_threshold=50.0, ph_alpha=0.9999
        )
        drift, deviation = detector.page_hinkley_test(errors)
        assert drift is False
        assert deviation < detector.ph_threshold

    def test_page_hinkley_detects_drift(self) -> None:
        """Gradually increasing errors should trigger Page-Hinkley.

        Uses a deliberately sensitive detector (low threshold) so that the
        upward ramp is guaranteed to fire the alarm.
        """
        # Build a ramp: errors grow linearly from 5 to 55 over 200 points.
        errors = np.linspace(5.0, 55.0, 200)
        sensitive_detector = ConceptDriftDetector(
            ph_delta=0.001,
            ph_threshold=10.0,  # lower threshold so the ramp fires it
            ph_alpha=0.9999,
        )
        drift, deviation = sensitive_detector.page_hinkley_test(errors)
        assert drift is True
        assert deviation > sensitive_detector.ph_threshold

    def test_page_hinkley_short_sequence(
        self, detector: ConceptDriftDetector
    ) -> None:
        """Sequences shorter than 5 elements should return False."""
        short = np.array([1.0, 2.0])
        drift, deviation = detector.page_hinkley_test(short)
        assert drift is False
        assert deviation == 0.0


# ── Combined Concept Drift ───────────────────────────────────────────────────


class TestConceptDriftCombined:
    """End-to-end concept drift checks combining ADWIN and Page-Hinkley."""

    def test_concept_drift_combined_healthy(self) -> None:
        """Stable predictions and actuals should produce a 'healthy' result.

        Uses a high PH threshold so that the small, stable absolute errors
        do not accumulate past the alarm.  ADWIN also does not fire because
        the error mean is constant.
        """
        rng = np.random.default_rng(42)
        actuals = rng.normal(100, 10, size=100)
        # Predictions close to actuals with some noise.
        predictions = actuals + rng.normal(0, 2, size=100)

        detector = ConceptDriftDetector(
            adwin_delta=0.002,
            ph_delta=0.005,
            ph_threshold=500.0,  # high enough that small stable errors won't trip it
            ph_alpha=0.9999,
        )
        result = detector.check_concept_drift(predictions, actuals)
        assert result.status == "healthy"
        assert result.drift_detected is False

    def test_concept_drift_combined_critical(self) -> None:
        """Both ADWIN and Page-Hinkley firing should produce 'critical'.

        First half: predictions very close to actuals (low error).
        Second half: predictions wildly off (high error).
        """
        rng = np.random.default_rng(42)
        n = 100

        actuals = rng.normal(100, 10, size=n)

        # First half: good predictions.  Second half: terrible predictions.
        predictions = actuals.copy()
        predictions[n // 2 :] += 50.0  # large sudden bias

        # Use a sensitive detector to ensure both tests fire.
        sensitive = ConceptDriftDetector(
            adwin_delta=0.002,
            ph_delta=0.001,
            ph_threshold=10.0,
            ph_alpha=0.9999,
        )
        result = sensitive.check_concept_drift(predictions, actuals)
        assert result.drift_detected is True
        assert result.status == "critical"
        assert result.details is not None
        assert result.details["adwin_drift"] is True
        assert result.details["page_hinkley_drift"] is True

    def test_concept_drift_combined_warning(self) -> None:
        """Only one test firing should produce 'warning'.

        Construct errors where ADWIN detects a change but Page-Hinkley
        does not exceed its threshold (use a high PH threshold).
        """
        rng = np.random.default_rng(42)
        low = rng.normal(5.0, 1.0, size=50)
        high = rng.normal(15.0, 1.0, size=50)
        errors_abs = np.concatenate([low, high])

        # Make actuals and predictions such that abs(actuals - predictions) = errors_abs.
        actuals = np.full(100, 100.0)
        predictions = actuals - errors_abs  # so |a - p| = errors_abs

        # ADWIN should fire, but make PH threshold very high so it won't.
        detector = ConceptDriftDetector(
            adwin_delta=0.002,
            ph_delta=0.005,
            ph_threshold=1e6,  # effectively disable PH
            ph_alpha=0.9999,
        )
        result = detector.check_concept_drift(predictions, actuals)
        assert result.drift_detected is True
        assert result.status == "warning"
        assert result.details is not None
        assert result.details["adwin_drift"] is True
        assert result.details["page_hinkley_drift"] is False

    def test_concept_drift_with_baseline(
        self, detector: ConceptDriftDetector
    ) -> None:
        """Baseline error mean should be included in the result when provided."""
        rng = np.random.default_rng(42)
        actuals = rng.normal(100, 10, size=50)
        predictions = actuals + rng.normal(0, 2, size=50)
        baseline = np.abs(rng.normal(0, 3, size=200))

        result = detector.check_concept_drift(
            predictions, actuals, baseline_errors=baseline
        )
        assert result.baseline_error_mean is not None
        assert result.baseline_error_mean == pytest.approx(
            float(baseline.mean()), abs=0.01
        )
