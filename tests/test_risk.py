from __future__ import annotations

import unittest
from datetime import datetime, timezone
from pathlib import Path

from market_analysis.models import AssetSpec
from market_analysis.risk import (
    normalize_target_weights,
    passes_rebalance_threshold,
    quantize_order_qty,
    should_rebalance,
)
from market_analysis.universe import (
    BenchmarkSettings,
    ExecutionSettings,
    PortfolioSettings,
    RiskSettings,
    UniverseSpec,
)


def make_universe(max_weight: float = 0.4, cash_buffer: float = 0.1) -> UniverseSpec:
    return UniverseSpec(
        portfolio=PortfolioSettings(),
        execution=ExecutionSettings(cash_buffer=cash_buffer),
        risk=RiskSettings(max_weight=max_weight),
        strategy=None,
        assets=(
            AssetSpec("A", Path("a.csv"), "USD"),
            AssetSpec("B", Path("b.csv"), "USD"),
            AssetSpec("C", Path("c.csv"), "USD"),
        ),
        benchmark=BenchmarkSettings(),
    )


class ShouldRebalanceTests(unittest.TestCase):
    def test_every_bar_and_first_bar(self) -> None:
        timestamp = datetime(2024, 1, 1, tzinfo=timezone.utc)
        self.assertTrue(should_rebalance(timestamp, None, "every_bar"))
        self.assertTrue(should_rebalance(timestamp, timestamp, "every_bar"))
        self.assertTrue(should_rebalance(timestamp, None, "weekly"))
        self.assertTrue(should_rebalance(timestamp, None, "monthly"))

    def test_weekly_uses_utc_iso_year_and_week(self) -> None:
        previous = datetime(2020, 12, 31, tzinfo=timezone.utc)
        same_week = datetime(2021, 1, 1, tzinfo=timezone.utc)
        next_week = datetime(2021, 1, 4, tzinfo=timezone.utc)
        self.assertFalse(should_rebalance(same_week, previous, "weekly"))
        self.assertTrue(should_rebalance(next_week, previous, "weekly"))

    def test_monthly_uses_year_and_month(self) -> None:
        previous = datetime(2024, 12, 31, tzinfo=timezone.utc)
        self.assertFalse(
            should_rebalance(datetime(2024, 12, 30, tzinfo=timezone.utc), previous, "monthly")
        )
        self.assertTrue(
            should_rebalance(datetime(2025, 1, 1, tzinfo=timezone.utc), previous, "monthly")
        )

    def test_invalid_schedule_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "schedule"):
            should_rebalance(datetime(2024, 1, 1, tzinfo=timezone.utc), None, "daily")


class NormalizeTargetWeightsTests(unittest.TestCase):
    def test_caps_weights_and_preserves_cash_below_budget(self) -> None:
        universe = make_universe(max_weight=0.5, cash_buffer=0.1)
        weights = normalize_target_weights({"a": 0.8, "B": 0.2}, universe)
        self.assertEqual(weights, {"A": 0.5, "B": 0.2, "C": 0.0})
        self.assertAlmostEqual(sum(weights.values()), 0.7)

    def test_scales_proportionally_above_investable_budget(self) -> None:
        universe = make_universe(max_weight=1.0, cash_buffer=0.1)
        weights = normalize_target_weights({"A": 0.8, "B": 0.8}, universe)
        self.assertAlmostEqual(weights["A"], 0.45)
        self.assertAlmostEqual(weights["B"], 0.45)
        self.assertAlmostEqual(sum(weights.values()), 0.9)

    def test_cap_is_applied_before_scaling(self) -> None:
        universe = make_universe(max_weight=0.5, cash_buffer=0.1)
        weights = normalize_target_weights({"A": 1.0, "B": 1.0}, universe)
        self.assertAlmostEqual(weights["A"], 0.45)
        self.assertAlmostEqual(weights["B"], 0.45)

    def test_rejects_unknown_duplicate_negative_and_non_finite_weights(self) -> None:
        universe = make_universe()
        cases = (
            {"UNKNOWN": 0.1},
            {"A": -0.1},
            {"A": float("nan")},
            {"A": float("inf")},
            {"A": True},
        )
        for raw_weights in cases:
            with self.subTest(raw_weights=raw_weights):
                with self.assertRaises(ValueError):
                    normalize_target_weights(raw_weights, universe)
        with self.assertRaisesRegex(ValueError, "dupliqué"):
            normalize_target_weights({"a": 0.1, " A ": 0.2}, universe)


class ThresholdAndQuantizeTests(unittest.TestCase):
    def test_threshold_and_full_exit_bypass(self) -> None:
        self.assertFalse(passes_rebalance_threshold("A", 0.5, 0.45, 1.0, 0.1))
        self.assertTrue(passes_rebalance_threshold("A", 0.5, 0.25, 1.0, 0.25))
        self.assertTrue(passes_rebalance_threshold("A", 0.5, 0.3, 1.0, 0.1))
        self.assertTrue(passes_rebalance_threshold("A", 0.0, 0.2, 1.0, 1.0))
        self.assertFalse(passes_rebalance_threshold("A", 0.0, 0.0, 0.0, 0.1))

    def test_quantize_fractional_and_integer_with_float_tolerance(self) -> None:
        self.assertEqual(quantize_order_qty(1.25, True), 1.25)
        self.assertEqual(quantize_order_qty(10.0 - 1e-14, False), 10.0)
        self.assertEqual(quantize_order_qty(10.9, False), 10.0)
        self.assertEqual(quantize_order_qty(-10.9, False), -10.0)
        self.assertEqual(quantize_order_qty(0.9, False), 0.0)


if __name__ == "__main__":
    unittest.main()
