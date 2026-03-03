"""Data drift detection using statistical tests on feature distributions.

Compares a reference distribution (captured from training data) against a
current distribution (from recent incoming data) using three complementary
statistical tests: Population Stability Index (PSI), Kolmogorov-Smirnov, and
Jensen-Shannon divergence.  Each test captures a different aspect of
distributional shift, and the combined assessment gives a robust signal.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy import stats


@dataclass
class FeatureDriftResult:
    """Drift result for a single feature."""

    feature: str
    psi: float
    ks_statistic: float
    ks_p_value: float
    js_divergence: float
    status: str  # "healthy", "warning", "critical"


@dataclass
class DataDriftResult:
    """Overall data drift result across all features."""

    overall_status: str  # "healthy", "warning", "critical"
    feature_results: list[FeatureDriftResult] = field(default_factory=list)


class DataDriftDetector:
    """Detects distribution shift in input features.

    Compares a reference distribution (from training data) against a
    current distribution (from recent incoming data) using three
    complementary statistical tests.

    Args:
        psi_threshold: PSI value above which drift is critical.
        psi_warning: PSI value above which drift is a warning.
        ks_threshold: KS test p-value below which drift is signalled.
        js_threshold: JS divergence above which drift is critical.
        js_warning: JS divergence above which drift is a warning.
        n_bins: Number of histogram bins for PSI and JS computation.
    """

    def __init__(
        self,
        psi_threshold: float = 0.2,
        psi_warning: float = 0.1,
        ks_threshold: float = 0.05,
        js_threshold: float = 0.1,
        js_warning: float = 0.05,
        n_bins: int = 10,
    ) -> None:
        self.psi_threshold = psi_threshold
        self.psi_warning = psi_warning
        self.ks_threshold = ks_threshold
        self.js_threshold = js_threshold
        self.js_warning = js_warning
        self.n_bins = n_bins

    def compute_psi(self, reference: np.ndarray, current: np.ndarray) -> float:
        """Population Stability Index between two distributions.

        PSI = sum((current_pct - reference_pct) * ln(current_pct / reference_pct))

        Interpretation:
            < 0.1: no significant shift
            0.1 - 0.2: moderate shift (warning)
            > 0.2: significant shift (drift)

        Args:
            reference: Array of values from the training/reference period.
            current: Array of values from the recent/monitoring period.

        Returns:
            PSI value (non-negative float).
        """
        if len(reference) == 0 or len(current) == 0:
            return 0.0

        eps = 1e-6

        # Create bins from combined data range so both histograms share edges.
        combined = np.concatenate([reference, current])
        bins = np.linspace(combined.min(), combined.max() + eps, self.n_bins + 1)

        ref_counts, _ = np.histogram(reference, bins=bins)
        cur_counts, _ = np.histogram(current, bins=bins)

        ref_pct = ref_counts / len(reference) + eps
        cur_pct = cur_counts / len(current) + eps

        psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
        return psi

    def compute_ks_test(
        self, reference: np.ndarray, current: np.ndarray
    ) -> tuple[float, float]:
        """Two-sample Kolmogorov-Smirnov test.

        Args:
            reference: Array of values from the training/reference period.
            current: Array of values from the recent/monitoring period.

        Returns:
            Tuple of (ks_statistic, p_value).
        """
        if len(reference) == 0 or len(current) == 0:
            return 0.0, 1.0

        stat, p_value = stats.ks_2samp(reference, current)
        return float(stat), float(p_value)

    def compute_js_divergence(
        self, reference: np.ndarray, current: np.ndarray
    ) -> float:
        """Jensen-Shannon divergence (symmetric KL divergence).

        Computes JSD over histogram approximations of the two distributions.
        The result is in [0, ln(2)]; values closer to 0 mean identical
        distributions.

        Args:
            reference: Array of values from the training/reference period.
            current: Array of values from the recent/monitoring period.

        Returns:
            JS divergence value (non-negative float).
        """
        if len(reference) == 0 or len(current) == 0:
            return 0.0

        eps = 1e-6
        combined = np.concatenate([reference, current])
        bins = np.linspace(combined.min(), combined.max() + eps, self.n_bins + 1)

        ref_hist, _ = np.histogram(reference, bins=bins, density=True)
        cur_hist, _ = np.histogram(current, bins=bins, density=True)

        ref_hist = ref_hist + eps
        cur_hist = cur_hist + eps

        # Normalize to probability distributions.
        ref_prob = ref_hist / ref_hist.sum()
        cur_prob = cur_hist / cur_hist.sum()

        # JS = 0.5 * KL(P||M) + 0.5 * KL(Q||M) where M = 0.5*(P+Q)
        m = 0.5 * (ref_prob + cur_prob)
        js = 0.5 * stats.entropy(ref_prob, m) + 0.5 * stats.entropy(cur_prob, m)
        return float(js)

    def check_feature_drift(
        self, feature: str, reference: np.ndarray, current: np.ndarray
    ) -> FeatureDriftResult:
        """Run all three tests on a single feature.

        Args:
            feature: Name of the feature being tested.
            reference: Reference distribution values.
            current: Current distribution values.

        Returns:
            A ``FeatureDriftResult`` with individual test scores and an
            overall status derived from the worst-case test.
        """
        psi = self.compute_psi(reference, current)
        ks_stat, ks_p = self.compute_ks_test(reference, current)
        js = self.compute_js_divergence(reference, current)

        # Determine status: worst of all tests wins.
        status = "healthy"
        if psi > self.psi_threshold or ks_p < self.ks_threshold or js > self.js_threshold:
            status = "critical"
        elif psi > self.psi_warning or js > self.js_warning:
            status = "warning"

        return FeatureDriftResult(
            feature=feature,
            psi=psi,
            ks_statistic=ks_stat,
            ks_p_value=ks_p,
            js_divergence=js,
            status=status,
        )

    def check_drift(
        self,
        reference_data: dict[str, np.ndarray],
        current_data: dict[str, np.ndarray],
    ) -> DataDriftResult:
        """Check drift across all features.

        Only features present in *both* ``reference_data`` and
        ``current_data`` are tested.  Missing features are silently skipped.

        Args:
            reference_data: Mapping of feature name to value array from the
                training distribution.
            current_data: Mapping of feature name to value array from the
                recent monitoring period.

        Returns:
            ``DataDriftResult`` with per-feature results and an overall
            status equal to the worst status across all features.
        """
        results: list[FeatureDriftResult] = []
        for feature in reference_data:
            if feature not in current_data:
                continue
            result = self.check_feature_drift(
                feature, reference_data[feature], current_data[feature]
            )
            results.append(result)

        # Overall status: worst across all features.
        statuses = [r.status for r in results]
        if "critical" in statuses:
            overall = "critical"
        elif "warning" in statuses:
            overall = "warning"
        else:
            overall = "healthy"

        return DataDriftResult(overall_status=overall, feature_results=results)
