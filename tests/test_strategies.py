from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from market_analysis.data import DataValidationError
from market_analysis.models import AssetSpec, MarketSlice, PriceBar
from market_analysis.portfolio import PortfolioStrategy, build_portfolio_strategy, run_portfolio
from market_analysis.strategy import (
    CrossSectionalMomentumStrategy,
    InverseVolatilityStrategy,
    PortfolioStrategy as StrategyProtocol,
)
from market_analysis.universe import (
    BenchmarkSettings,
    ExecutionSettings,
    PortfolioSettings,
    RiskSettings,
    StrategySettings,
    UniverseSpec,
)


def make_slice(day: int, prices: dict[str, float]) -> MarketSlice:
    timestamp = datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(days=day - 1)
    return MarketSlice(
        timestamp,
        {
            symbol: PriceBar(
                timestamp,
                price,
                price + 1.0,
                max(0.01, price - 1.0),
                price,
                1_000.0,
            )
            for symbol, price in prices.items()
        },
    )


def make_universe(strategy_name: str, params: dict[str, object]) -> UniverseSpec:
    return UniverseSpec(
        portfolio=PortfolioSettings(initial_cash=1_000.0),
        execution=ExecutionSettings(cash_buffer=0.0),
        risk=RiskSettings(max_weight=1.0),
        strategy=StrategySettings(strategy_name, params),
        assets=(
            AssetSpec("A", Path("a.csv"), "USD"),
            AssetSpec("B", Path("b.csv"), "USD"),
        ),
        benchmark=BenchmarkSettings(),
    )


class CrossSectionalMomentumTests(unittest.TestCase):
    def test_warmup_ranking_and_positive_only_exit_to_cash(self) -> None:
        strategy = CrossSectionalMomentumStrategy(("A", "B"), {"lookback": 2})
        self.assertIsNone(strategy.on_slice(make_slice(1, {"A": 100.0, "B": 200.0}), {}))
        self.assertIsNone(strategy.on_slice(make_slice(2, {"A": 101.0, "B": 198.0}), {}))
        targets = strategy.on_slice(make_slice(3, {"A": 102.0, "B": 196.0}), {})
        self.assertEqual(targets, {"A": 1.0, "B": 0.0})
        targets = strategy.on_slice(make_slice(4, {"A": 90.0, "B": 180.0}), {})
        self.assertEqual(targets, {"A": 0.0, "B": 0.0})

    def test_top_k_and_deterministic_symbol_tie_break(self) -> None:
        strategy = CrossSectionalMomentumStrategy(
            ("B", "A", "C"),
            {"lookback": 1, "top_k": 2},
        )
        strategy.on_slice(make_slice(1, {"A": 100.0, "B": 100.0, "C": 100.0}), {})
        targets = strategy.on_slice(
            make_slice(2, {"A": 110.0, "B": 105.0, "C": 99.0}),
            {},
        )
        self.assertEqual(targets, {"A": 0.5, "B": 0.5, "C": 0.0})

        tied = CrossSectionalMomentumStrategy(
            ("B", "A"),
            {"lookback": 1, "top_k": 1, "positive_only": False},
        )
        tied.on_slice(make_slice(1, {"A": 100.0, "B": 100.0}), {})
        self.assertEqual(
            tied.on_slice(make_slice(2, {"A": 110.0, "B": 110.0}), {}),
            {"A": 1.0, "B": 0.0},
        )

    def test_positive_only_false_keeps_negative_scores(self) -> None:
        strategy = CrossSectionalMomentumStrategy(
            ("A", "B"),
            {"lookback": 1, "positive_only": False},
        )
        strategy.on_slice(make_slice(1, {"A": 100.0, "B": 100.0}), {})
        self.assertEqual(
            strategy.on_slice(make_slice(2, {"A": 110.0, "B": 95.0}), {}),
            {"A": 0.5, "B": 0.5},
        )

    def test_skip_recent_uses_older_close(self) -> None:
        strategy = CrossSectionalMomentumStrategy(
            ("A",),
            {"lookback": 1, "skip_recent": 1},
        )
        strategy.on_slice(make_slice(1, {"A": 100.0}), {})
        self.assertIsNone(strategy.on_slice(make_slice(2, {"A": 200.0}), {}))
        self.assertEqual(strategy.on_slice(make_slice(3, {"A": 100.0}), {}), {"A": 1.0})

    def test_proportional_weighting_uses_positive_scores(self) -> None:
        strategy = CrossSectionalMomentumStrategy(
            ("A", "B"),
            {"lookback": 1, "weighting": "proportional"},
        )
        strategy.on_slice(make_slice(1, {"A": 100.0, "B": 100.0}), {})
        targets = strategy.on_slice(make_slice(2, {"A": 110.0, "B": 120.0}), {})
        self.assertAlmostEqual(targets["A"], 1 / 3)
        self.assertAlmostEqual(targets["B"], 2 / 3)

    def test_absent_asset_is_not_eligible_and_its_window_does_not_advance(self) -> None:
        strategy = CrossSectionalMomentumStrategy(("A", "B"), {"lookback": 1})
        strategy.on_slice(make_slice(1, {"A": 100.0, "B": 100.0}), {})
        self.assertEqual(strategy.on_slice(make_slice(2, {"A": 110.0}), {}), {"A": 1.0, "B": 0.0})
        self.assertEqual(len(strategy.prices["A"]), 2)
        self.assertEqual(len(strategy.prices["B"]), 1)
        self.assertEqual(strategy.on_slice(make_slice(3, {"B": 99.0}), {}), {"A": 0.0, "B": 0.0})

    def test_invalid_parameters_are_rejected(self) -> None:
        invalid = (
            {"lookback": 0},
            {"lookback": True},
            {"lookback": 1.0},
            {"skip_recent": -1},
            {"skip_recent": False},
            {"top_k": 0},
            {"top_k": True},
            {"positive_only": 1},
            {"weighting": "invalid"},
            {"weighting": "proportional", "positive_only": False},
            {"unknown": 1},
        )
        for params in invalid:
            with self.subTest(params=params), self.assertRaises(DataValidationError):
                CrossSectionalMomentumStrategy(("A", "B"), params)


class InverseVolatilityTests(unittest.TestCase):
    def test_warmup_and_low_volatility_asset_gets_larger_weight(self) -> None:
        strategy = InverseVolatilityStrategy(("A", "B"), {"lookback": 2})
        self.assertIsNone(strategy.on_slice(make_slice(1, {"A": 100.0, "B": 100.0}), {}))
        self.assertIsNone(strategy.on_slice(make_slice(2, {"A": 101.0, "B": 110.0}), {}))
        targets = strategy.on_slice(make_slice(3, {"A": 102.0, "B": 99.0}), {})
        self.assertIsNotNone(targets)
        self.assertGreater(targets["A"], targets["B"])
        self.assertAlmostEqual(sum(targets.values()), 1.0)

    def test_zero_or_low_volatility_is_excluded(self) -> None:
        strategy = InverseVolatilityStrategy(("A", "B"), {"lookback": 2})
        strategy.on_slice(make_slice(1, {"A": 100.0, "B": 100.0}), {})
        strategy.on_slice(make_slice(2, {"A": 100.0, "B": 110.0}), {})
        targets = strategy.on_slice(make_slice(3, {"A": 100.0, "B": 99.0}), {})
        self.assertEqual(targets, {"A": 0.0, "B": 1.0})

        excluded = InverseVolatilityStrategy(
            ("A", "B"),
            {"lookback": 2, "min_volatility": 0.2},
        )
        excluded.on_slice(make_slice(1, {"A": 100.0, "B": 100.0}), {})
        excluded.on_slice(make_slice(2, {"A": 101.0, "B": 110.0}), {})
        self.assertIsNone(excluded.on_slice(make_slice(3, {"A": 102.0, "B": 99.0}), {}))

    def test_atr_mode_uses_existing_wilder_indicator(self) -> None:
        atr_strategy = InverseVolatilityStrategy(
            ("A",),
            {"lookback": 2, "use_atr": True},
        )
        returns_strategy = InverseVolatilityStrategy(("A",), {"lookback": 2})
        self.assertIsNone(atr_strategy.on_slice(make_slice(1, {"A": 100.0}), {}))
        self.assertIsNone(returns_strategy.on_slice(make_slice(1, {"A": 100.0}), {}))
        self.assertEqual(atr_strategy.on_slice(make_slice(2, {"A": 100.0}), {}), {"A": 1.0})
        self.assertIsNone(returns_strategy.on_slice(make_slice(2, {"A": 100.0}), {}))

    def test_absent_asset_is_excluded_from_current_targets(self) -> None:
        strategy = InverseVolatilityStrategy(("A", "B"), {"lookback": 2})
        strategy.on_slice(make_slice(1, {"A": 100.0, "B": 100.0}), {})
        strategy.on_slice(make_slice(2, {"A": 101.0, "B": 110.0}), {})
        strategy.on_slice(make_slice(3, {"A": 102.0, "B": 99.0}), {})
        targets = strategy.on_slice(make_slice(4, {"A": 103.0}), {})
        self.assertEqual(targets, {"A": 1.0, "B": 0.0})

    def test_invalid_parameters_are_rejected(self) -> None:
        invalid = (
            {"lookback": 1},
            {"lookback": True},
            {"min_volatility": 0.0},
            {"min_volatility": -1.0},
            {"min_volatility": float("nan")},
            {"min_volatility": float("inf")},
            {"min_volatility": False},
            {"use_atr": 1},
            {"unknown": 1},
        )
        for params in invalid:
            with self.subTest(params=params), self.assertRaises(DataValidationError):
                InverseVolatilityStrategy(("A", "B"), params)


class StrategyRegistryTests(unittest.TestCase):
    def test_registry_builds_new_strategies_and_preserves_protocol_import(self) -> None:
        momentum = build_portfolio_strategy(
            make_universe("cross_sectional_momentum", {"lookback": 2})
        )
        inverse = build_portfolio_strategy(make_universe("inverse_volatility", {"lookback": 2}))
        self.assertIsInstance(momentum, CrossSectionalMomentumStrategy)
        self.assertIsInstance(inverse, InverseVolatilityStrategy)
        self.assertIs(PortfolioStrategy, StrategyProtocol)

    def test_windows_advance_on_every_slice_with_monthly_schedule(self) -> None:
        universe = make_universe("cross_sectional_momentum", {"lookback": 5})
        universe = UniverseSpec(
            portfolio=universe.portfolio,
            execution=universe.execution,
            risk=RiskSettings(max_weight=1.0, rebalance_schedule="monthly"),
            strategy=universe.strategy,
            assets=universe.assets,
            benchmark=universe.benchmark,
        )

        class CountingStrategy:
            def __init__(self) -> None:
                self.inner = CrossSectionalMomentumStrategy(("A", "B"), {"lookback": 5})
                self.calls = 0

            def on_slice(self, market_slice, indicators):
                self.calls += 1
                return self.inner.on_slice(market_slice, indicators)

        strategy = CountingStrategy()
        slices = [
            make_slice(day, {"A": 100.0 + day, "B": 200.0 - day})
            for day in range(1, 5)
        ]
        run_portfolio(universe, strategy=strategy, slices=slices)
        self.assertEqual(strategy.calls, len(slices))
        self.assertEqual(len(strategy.inner.prices["A"]), len(slices))

    def test_existing_strategies_reject_unknown_keys_and_boolean_numbers(self) -> None:
        invalid = (
            ("equal_weight", {"unknown": 1}),
            ("equal_weight", {"active_only": 1}),
            ("fixed_weights", {"weights": {"A": 1.0}, "unknown": 1}),
            ("sma_rsi", {"fast": True}),
            ("sma_rsi", {"unknown": 1}),
        )
        for name, params in invalid:
            with self.subTest(name=name, params=params), self.assertRaises(DataValidationError):
                build_portfolio_strategy(make_universe(name, params))


if __name__ == "__main__":
    unittest.main()
