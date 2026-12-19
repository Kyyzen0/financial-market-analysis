from __future__ import annotations

import json
import statistics
import unittest
from datetime import datetime, timedelta, timezone
from math import sqrt

from market_analysis.metrics import (
    BenchmarkComparisonAccumulator,
    ExitMetricsAccumulator,
    OnlineCorrelationMatrix,
    ReturnMetricsAccumulator,
    WelfordAccumulator,
)
from market_analysis.models import PriceBar


def make_bars(closes: dict[str, float]) -> dict[str, PriceBar]:
    timestamp = datetime(2024, 1, 1, tzinfo=timezone.utc)
    return {
        symbol: PriceBar(timestamp, close, close + 1.0, close - 1.0, close, 1_000.0)
        for symbol, close in closes.items()
    }


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    mean_x = statistics.mean(xs)
    mean_y = statistics.mean(ys)
    m2_x = sum((value - mean_x) ** 2 for value in xs)
    m2_y = sum((value - mean_y) ** 2 for value in ys)
    if m2_x <= 0.0 or m2_y <= 0.0:
        return None
    co_moment = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    return co_moment / sqrt(m2_x * m2_y)


def sample_covariance(xs: list[float], ys: list[float]) -> float:
    mean_x = statistics.mean(xs)
    mean_y = statistics.mean(ys)
    return sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / (len(xs) - 1)


class WelfordTests(unittest.TestCase):
    def test_matches_statistics_including_large_offset(self) -> None:
        values = [1e9 + delta for delta in (0.1, -0.2, 0.3, 0.05, -0.15, 0.25)]
        accumulator = WelfordAccumulator()
        for value in values:
            accumulator.update(value)
        self.assertEqual(accumulator.count, len(values))
        self.assertAlmostEqual(accumulator.mean, statistics.mean(values), delta=1e-6)
        self.assertAlmostEqual(accumulator.variance(), statistics.variance(values), delta=1e-6)
        self.assertAlmostEqual(accumulator.std(), statistics.stdev(values), delta=1e-6)

    def test_insufficient_observations_return_none(self) -> None:
        accumulator = WelfordAccumulator()
        self.assertIsNone(accumulator.variance())
        accumulator.update(1.0)
        self.assertIsNone(accumulator.variance())
        accumulator.update(1.0)
        self.assertEqual(accumulator.variance(), 0.0)
        self.assertEqual(accumulator.std(), 0.0)


class OnlineCorrelationTests(unittest.TestCase):
    def test_synchronized_series_match_offline_pearson(self) -> None:
        matrix = OnlineCorrelationMatrix(("A", "B", "C"))
        closes = (
            {"A": 100.0, "B": 200.0, "C": 100.0},
            {"A": 101.0, "B": 198.0, "C": 102.0},
            {"A": 103.0, "B": 194.0, "C": 105.0},
            {"A": 106.0, "B": 190.0, "C": 109.0},
        )
        for slice_idx, values in enumerate(closes):
            matrix.update(slice_idx, make_bars(values))

        returns = {
            symbol: [
                values[symbol] / closes[index - 1][symbol] - 1.0
                for index, values in enumerate(closes)
                if index > 0
            ]
            for symbol in ("A", "B", "C")
        }
        result = matrix.correlation_matrix()
        for left, right in (("A", "B"), ("A", "C"), ("B", "C")):
            expected = pearson(returns[left], returns[right])
            self.assertAlmostEqual(result[left][right], expected, delta=1e-12)
            self.assertEqual(result[left][right], result[right][left])
            self.assertGreaterEqual(result[left][right], -1.0)
            self.assertLessEqual(result[left][right], 1.0)
        self.assertEqual(result["A"]["A"], 1.0)
        self.assertEqual(matrix.sample_counts()["A"]["B"], 3)
        self.assertEqual(matrix.sample_counts()["A"]["A"], 3)

    def test_missing_bars_and_following_interval_are_excluded(self) -> None:
        matrix = OnlineCorrelationMatrix(("A", "B"))
        matrix.update(0, make_bars({"A": 100.0, "B": 100.0}))
        matrix.update(1, make_bars({"A": 101.0, "B": 101.0}))
        matrix.update(2, make_bars({"A": 102.0}))
        matrix.update(3, make_bars({"A": 103.0, "B": 103.0}))
        matrix.update(4, make_bars({"A": 104.0, "B": 104.0}))
        counts = matrix.sample_counts()
        self.assertEqual(counts["A"]["B"], 2)
        self.assertEqual(counts["A"]["A"], 4)
        self.assertEqual(counts["B"]["B"], 2)

    def test_insufficient_or_zero_variance_is_none_and_json_safe(self) -> None:
        matrix = OnlineCorrelationMatrix(("A", "B"))
        matrix.update(0, make_bars({"A": 100.0, "B": 100.0}))
        self.assertIsNone(matrix.correlation_matrix()["A"]["A"])
        self.assertIsNone(matrix.correlation_matrix()["A"]["B"])
        matrix.update(1, make_bars({"A": 100.0, "B": 100.0}))
        matrix.update(2, make_bars({"A": 100.0, "B": 100.0}))
        result = matrix.correlation_matrix()
        self.assertIsNone(result["A"]["A"])
        self.assertIsNone(result["A"]["B"])
        json.dumps(result, allow_nan=False)

    def test_slice_index_must_increase(self) -> None:
        matrix = OnlineCorrelationMatrix()
        matrix.update(1, make_bars({"A": 100.0}))
        with self.assertRaisesRegex(ValueError, "strictement croissant"):
            matrix.update(1, make_bars({"A": 101.0}))


class ReturnMetricsTests(unittest.TestCase):
    def test_drawdown_duration_calmar_and_annualized_turnover(self) -> None:
        start = datetime(2024, 1, 1, tzinfo=timezone.utc)
        accumulator = ReturnMetricsAccumulator(1_000.0, periods_per_year=252)
        navs = (1_000.0, 1_100.0, 990.0, 1_089.0, 1_089.0, 1_100.0)
        for index, nav in enumerate(navs):
            accumulator.update(start + timedelta(days=index), nav, 0.5, 0.5)
        self.assertAlmostEqual(accumulator.max_drawdown, 0.1)
        self.assertEqual(accumulator.max_drawdown_duration_bars, 3)
        self.assertEqual(accumulator.current_dd_duration_bars, 0)
        self.assertAlmostEqual(accumulator.total_return, 0.1)
        self.assertAlmostEqual(accumulator.avg_nav, statistics.mean(navs))
        self.assertAlmostEqual(accumulator.calmar, accumulator.cagr / 0.1)
        self.assertAlmostEqual(accumulator.avg_gross_exposure, 0.5)
        self.assertAlmostEqual(accumulator.avg_cash_weight, 0.5)
        self.assertAlmostEqual(accumulator.turnover(accumulator.avg_nav * 0.5), 0.5)
        self.assertAlmostEqual(
            accumulator.annualized_turnover(accumulator.avg_nav * 0.5),
            0.5 * 252 / len(navs),
        )

    def test_empty_accumulator_is_defined(self) -> None:
        accumulator = ReturnMetricsAccumulator(500.0)
        self.assertEqual(accumulator.final_nav, 500.0)
        self.assertEqual(accumulator.total_return, 0.0)
        self.assertEqual(accumulator.avg_nav, 500.0)
        self.assertIsNone(accumulator.cagr)
        self.assertIsNone(accumulator.calmar)
        self.assertEqual(accumulator.annualized_turnover(100.0), 0.0)


class ExitMetricsTests(unittest.TestCase):
    def test_exit_statistics_and_loss_streaks(self) -> None:
        accumulator = ExitMetricsAccumulator()
        self.assertIsNone(accumulator.win_rate)
        self.assertIsNone(accumulator.profit_factor)
        for pnl in (100.0, -50.0, -25.0, 0.0, 200.0, -100.0):
            accumulator.update(pnl)
        self.assertEqual(accumulator.exits_count, 6)
        self.assertEqual(accumulator.winning_exits, 2)
        self.assertEqual(accumulator.losing_exits, 3)
        self.assertEqual(accumulator.breakeven_exits, 1)
        self.assertEqual(accumulator.gross_profit, 300.0)
        self.assertEqual(accumulator.gross_loss, -175.0)
        self.assertEqual(accumulator.total_realized_pnl, 125.0)
        self.assertAlmostEqual(accumulator.win_rate, 2 / 6)
        self.assertAlmostEqual(accumulator.profit_factor, 300 / 175)
        self.assertAlmostEqual(accumulator.avg_win, 150.0)
        self.assertAlmostEqual(accumulator.avg_loss, -175 / 3)
        self.assertAlmostEqual(accumulator.expectancy_per_exit, 125 / 6)
        self.assertEqual(accumulator.max_consecutive_losses, 2)
        self.assertEqual(accumulator.current_loss_streak, 1)

    def test_no_losses_means_undefined_profit_factor(self) -> None:
        accumulator = ExitMetricsAccumulator()
        accumulator.update(100.0)
        accumulator.update(200.0)
        self.assertIsNone(accumulator.profit_factor)


class BenchmarkComparisonTests(unittest.TestCase):
    def test_tracking_error_information_ratio_beta_and_excess_returns(self) -> None:
        accumulator = BenchmarkComparisonAccumulator(periods_per_year=252)
        portfolio = (0.10, 0.20, -0.05)
        benchmark = (0.05, 0.10, -0.02)
        start = datetime(2024, 1, 1, tzinfo=timezone.utc)
        for index, (r_p, r_b) in enumerate(zip(portfolio, benchmark)):
            accumulator.update(r_p, r_b, start + timedelta(days=index))
        active = [r_p - r_b for r_p, r_b in zip(portfolio, benchmark)]
        expected_te = statistics.stdev(active) * sqrt(252)
        self.assertAlmostEqual(accumulator.tracking_error, expected_te)
        self.assertAlmostEqual(
            accumulator.information_ratio,
            statistics.mean(active) * 252 / expected_te,
        )
        expected_beta = sample_covariance(portfolio, benchmark) / statistics.variance(benchmark)
        self.assertAlmostEqual(accumulator.beta, expected_beta)
        expected_excess = (1.10 * 1.20 * 0.95) - (1.05 * 1.10 * 0.98)
        self.assertAlmostEqual(accumulator.excess_total_return, expected_excess)
        years = 2 / 365.25
        expected_cagr = (1.10 * 1.20 * 0.95) ** (1 / years) - (1.05 * 1.10 * 0.98) ** (1 / years)
        self.assertAlmostEqual(accumulator.excess_cagr, expected_cagr)

    def test_zero_variance_and_insufficient_observations_return_none(self) -> None:
        accumulator = BenchmarkComparisonAccumulator()
        accumulator.update(0.03, 0.01)
        self.assertIsNone(accumulator.tracking_error)
        self.assertIsNone(accumulator.information_ratio)
        self.assertIsNone(accumulator.beta)
        accumulator.update(0.03, 0.01)
        accumulator.update(0.03, 0.01)
        self.assertEqual(accumulator.tracking_error, 0.0)
        self.assertIsNone(accumulator.information_ratio)
        self.assertIsNone(accumulator.beta)


if __name__ == "__main__":
    unittest.main()
