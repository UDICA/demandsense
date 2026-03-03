"""Tests for the data drift detector (PSI, KS, JS divergence)."""

import numpy as np
import pytest

from src.drift.data_drift import DataDriftDetector, DataDriftResult


@pytest.fixture()
def detector() -> DataDriftDetector:
    """Return a DataDriftDetector with default thresholds."""
    return DataDriftDetector()


# ── PSI ──────────────────────────────────────────────────────────────────────


class TestPSI:
    """Population Stability Index tests."""

    def test_psi_identical_distributions(self, detector: DataDriftDetector) -> None:
        """PSI of the same distribution sampled twice should be close to zero."""
        rng = np.random.default_rng(42)
        data = rng.normal(100, 15, size=500)
        psi = detector.compute_psi(data, data.copy())
        assert psi < 0.01, f"PSI of identical data should be ~0, got {psi}"

    def test_psi_different_distributions(self, detector: DataDriftDetector) -> None:
        """PSI of clearly different distributions should exceed the threshold."""
        rng = np.random.default_rng(42)
        reference = rng.normal(100, 15, size=500)
        current = rng.normal(200, 15, size=500)
        psi = detector.compute_psi(reference, current)
        assert psi > detector.psi_threshold, (
            f"PSI should exceed {detector.psi_threshold} for very different "
            f"distributions, got {psi}"
        )

    def test_psi_empty_arrays(self, detector: DataDriftDetector) -> None:
        """Empty arrays should return PSI of 0."""
        assert detector.compute_psi(np.array([]), np.array([1, 2])) == 0.0
        assert detector.compute_psi(np.array([1, 2]), np.array([])) == 0.0


# ── KS Test ──────────────────────────────────────────────────────────────────


class TestKS:
    """Kolmogorov-Smirnov two-sample test."""

    def test_ks_test_identical(self, detector: DataDriftDetector) -> None:
        """KS p-value should be high (> 0.05) for identically distributed samples."""
        rng = np.random.default_rng(42)
        a = rng.normal(100, 15, size=300)
        b = rng.normal(100, 15, size=300)
        _, p_value = detector.compute_ks_test(a, b)
        assert p_value > 0.05, (
            f"KS p-value for same distribution should be > 0.05, got {p_value}"
        )

    def test_ks_test_different(self, detector: DataDriftDetector) -> None:
        """KS p-value should be very low for clearly different distributions."""
        rng = np.random.default_rng(42)
        a = rng.normal(100, 15, size=300)
        b = rng.normal(200, 15, size=300)
        _, p_value = detector.compute_ks_test(a, b)
        assert p_value < 0.05, (
            f"KS p-value for different distributions should be < 0.05, got {p_value}"
        )

    def test_ks_test_empty(self, detector: DataDriftDetector) -> None:
        """Empty arrays should return stat=0, p_value=1."""
        stat, p = detector.compute_ks_test(np.array([]), np.array([1, 2]))
        assert stat == 0.0
        assert p == 1.0


# ── JS Divergence ────────────────────────────────────────────────────────────


class TestJSDivergence:
    """Jensen-Shannon divergence tests."""

    def test_js_divergence_identical(self, detector: DataDriftDetector) -> None:
        """JS divergence should be approximately zero for identical data."""
        rng = np.random.default_rng(42)
        data = rng.normal(100, 15, size=500)
        js = detector.compute_js_divergence(data, data.copy())
        assert js < 0.01, f"JS for identical data should be ~0, got {js}"

    def test_js_divergence_different(self, detector: DataDriftDetector) -> None:
        """JS divergence should exceed the threshold for very different data."""
        rng = np.random.default_rng(42)
        reference = rng.normal(100, 15, size=500)
        current = rng.normal(200, 15, size=500)
        js = detector.compute_js_divergence(reference, current)
        assert js > detector.js_threshold, (
            f"JS should exceed {detector.js_threshold} for different "
            f"distributions, got {js}"
        )

    def test_js_divergence_empty(self, detector: DataDriftDetector) -> None:
        """Empty arrays should return JS of 0."""
        assert detector.compute_js_divergence(np.array([]), np.array([1, 2])) == 0.0


# ── Feature-level Drift ─────────────────────────────────────────────────────


class TestFeatureDrift:
    """Per-feature drift checks."""

    def test_check_feature_drift_healthy(self, detector: DataDriftDetector) -> None:
        """Same distribution should produce a 'healthy' status."""
        rng = np.random.default_rng(42)
        a = rng.normal(100, 15, size=500)
        b = rng.normal(100, 15, size=500)
        result = detector.check_feature_drift("price", a, b)
        assert result.status == "healthy"
        assert result.feature == "price"

    def test_check_feature_drift_critical(self, detector: DataDriftDetector) -> None:
        """Very different distribution should produce a 'critical' status."""
        rng = np.random.default_rng(42)
        a = rng.normal(50, 5, size=500)
        b = rng.normal(200, 5, size=500)
        result = detector.check_feature_drift("price", a, b)
        assert result.status == "critical"


# ── Multi-feature Drift ─────────────────────────────────────────────────────


class TestMultiFeatureDrift:
    """Overall drift checks across multiple features."""

    def test_check_drift_multi_feature(self, detector: DataDriftDetector) -> None:
        """Mix of healthy and drifted features: overall = worst (critical)."""
        rng = np.random.default_rng(42)
        ref = {
            "price": rng.normal(30, 3, size=500),
            "promo": rng.normal(0.1, 0.05, size=500),
        }
        cur = {
            "price": rng.normal(30, 3, size=500),   # same -> healthy
            "promo": rng.normal(0.9, 0.05, size=500),  # shifted -> critical
        }
        result = detector.check_drift(ref, cur)
        assert result.overall_status == "critical"
        # The price feature should be healthy, promo should be critical.
        statuses = {r.feature: r.status for r in result.feature_results}
        assert statuses["price"] == "healthy"
        assert statuses["promo"] == "critical"

    def test_check_drift_empty_features(self, detector: DataDriftDetector) -> None:
        """Empty feature dictionaries should produce a healthy result with no feature details."""
        result = detector.check_drift({}, {})
        assert isinstance(result, DataDriftResult)
        assert result.overall_status == "healthy"
        assert len(result.feature_results) == 0

    def test_check_drift_missing_feature_in_current(
        self, detector: DataDriftDetector
    ) -> None:
        """Features only in reference but not in current should be skipped."""
        rng = np.random.default_rng(42)
        ref = {"price": rng.normal(30, 3, size=200)}
        cur: dict[str, np.ndarray] = {}  # missing price entirely
        result = detector.check_drift(ref, cur)
        assert result.overall_status == "healthy"
        assert len(result.feature_results) == 0
