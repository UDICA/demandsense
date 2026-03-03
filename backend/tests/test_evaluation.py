"""Tests for forecast evaluation metrics and model comparison."""

import numpy as np
import pytest

from src.forecasting.evaluation import (
    compare_models,
    compute_coverage,
    compute_mae,
    compute_mape,
    compute_rmse,
    evaluate_forecast,
)


# ── Individual Metric Tests ───────────────────────────────────────────────


class TestMAE:
    def test_mae_known_values(self) -> None:
        """MAE([100,200], [110,190]) = 10.0."""
        actual = np.array([100, 200])
        predicted = np.array([110, 190])
        assert compute_mae(actual, predicted) == pytest.approx(10.0)

    def test_mae_perfect(self) -> None:
        """MAE is 0.0 when predictions match actuals exactly."""
        v = np.array([50.0, 60.0, 70.0])
        assert compute_mae(v, v) == pytest.approx(0.0)


class TestMAPE:
    def test_mape_known_values(self) -> None:
        """MAPE([100,200], [110,190]) = 7.5 %."""
        actual = np.array([100, 200])
        predicted = np.array([110, 190])
        assert compute_mape(actual, predicted) == pytest.approx(7.5)

    def test_mape_skips_zeros(self) -> None:
        """Zeros in actual are excluded — no division-by-zero error."""
        actual = np.array([0, 100, 200])
        predicted = np.array([5, 110, 190])
        # Only non-zero actuals considered: |10/100|+|10/200| / 2 * 100 = 7.5
        assert compute_mape(actual, predicted) == pytest.approx(7.5)

    def test_mape_all_zeros(self) -> None:
        """Returns 0.0 when all actuals are zero."""
        actual = np.array([0, 0, 0])
        predicted = np.array([1, 2, 3])
        assert compute_mape(actual, predicted) == pytest.approx(0.0)


class TestRMSE:
    def test_rmse_known_values(self) -> None:
        """RMSE([100,200], [110,190]) = 10.0."""
        actual = np.array([100, 200])
        predicted = np.array([110, 190])
        assert compute_rmse(actual, predicted) == pytest.approx(10.0)

    def test_rmse_perfect(self) -> None:
        v = np.array([42.0, 43.0])
        assert compute_rmse(v, v) == pytest.approx(0.0)


# ── Coverage Tests ────────────────────────────────────────────────────────


class TestCoverage:
    def test_coverage_all_inside(self) -> None:
        """Coverage = 1.0 when all actuals lie within the interval."""
        actual = np.array([50, 60, 70])
        lower = np.array([40, 50, 60])
        upper = np.array([60, 70, 80])
        assert compute_coverage(actual, lower, upper) == pytest.approx(1.0)

    def test_coverage_none_inside(self) -> None:
        """Coverage = 0.0 when no actuals lie within the interval."""
        actual = np.array([10, 20, 30])
        lower = np.array([40, 50, 60])
        upper = np.array([60, 70, 80])
        assert compute_coverage(actual, lower, upper) == pytest.approx(0.0)

    def test_coverage_partial(self) -> None:
        """Correct fraction when some actuals are inside, some outside."""
        actual = np.array([50, 100, 70, 200])
        lower = np.array([40, 40, 60, 40])
        upper = np.array([60, 60, 80, 60])
        # 50 in [40,60] ✓, 100 in [40,60] ✗, 70 in [60,80] ✓, 200 in [40,60] ✗
        assert compute_coverage(actual, lower, upper) == pytest.approx(0.5)

    def test_coverage_boundary_values(self) -> None:
        """Values exactly on the boundary count as inside."""
        actual = np.array([40, 60])
        lower = np.array([40, 40])
        upper = np.array([60, 60])
        assert compute_coverage(actual, lower, upper) == pytest.approx(1.0)


# ── evaluate_forecast ────────────────────────────────────────────────────


class TestEvaluateForecast:
    def test_evaluate_forecast_all_metrics(self) -> None:
        """Returns dict with mae, mape, rmse when no bounds are provided."""
        actual = np.array([100, 200])
        predicted = np.array([110, 190])
        result = evaluate_forecast(actual, predicted)

        assert "mae" in result
        assert "mape" in result
        assert "rmse" in result
        assert "coverage_90" not in result
        assert result["mae"] == pytest.approx(10.0)

    def test_evaluate_forecast_with_coverage(self) -> None:
        """Includes coverage_90 when lower and upper bounds are provided."""
        actual = np.array([100, 200])
        predicted = np.array([110, 190])
        lower = np.array([90, 180])
        upper = np.array([120, 210])
        result = evaluate_forecast(actual, predicted, lower=lower, upper=upper)

        assert "coverage_90" in result
        assert result["coverage_90"] == pytest.approx(1.0)


# ── compare_models ───────────────────────────────────────────────────────


class TestCompareModels:
    def test_compare_models_challenger_wins(self) -> None:
        """Challenger that is 5%+ better on MAE wins."""
        champion = {"mae": 20.0, "mape": 10.0}
        challenger = {"mae": 18.0, "mape": 9.0}
        # Improvement = (20 - 18) / 20 = 0.10 → 10 % > 5 % margin
        assert compare_models(champion, challenger, metric="mae", margin=0.05) == "challenger"

    def test_compare_models_champion_wins(self) -> None:
        """Challenger not better enough → champion retains."""
        champion = {"mae": 20.0}
        challenger = {"mae": 19.5}
        # Improvement = (20 - 19.5) / 20 = 0.025 → 2.5 % < 5 % margin
        assert compare_models(champion, challenger, metric="mae", margin=0.05) == "champion"

    def test_compare_models_tie(self) -> None:
        """Models within 1 % of each other → tie."""
        champion = {"mae": 20.0}
        challenger = {"mae": 19.9}
        # Improvement = 0.5 % → within 1 % → tie
        assert compare_models(champion, challenger, metric="mae", margin=0.05) == "tie"

    def test_compare_models_challenger_worse(self) -> None:
        """Challenger with higher MAE → champion retains."""
        champion = {"mae": 20.0}
        challenger = {"mae": 25.0}
        assert compare_models(champion, challenger, metric="mae", margin=0.05) == "champion"

    def test_compare_models_custom_metric(self) -> None:
        """Comparison works on a different metric key (rmse)."""
        champion = {"rmse": 15.0}
        challenger = {"rmse": 13.0}
        # Improvement = (15 - 13) / 15 ≈ 13.3 % > 5 %
        assert compare_models(champion, challenger, metric="rmse", margin=0.05) == "challenger"
