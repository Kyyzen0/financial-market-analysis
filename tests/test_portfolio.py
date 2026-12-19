from __future__ import annotations

import json
import unittest
from datetime import datetime, timedelta, timezone
from math import sqrt
from pathlib import Path

from market_analysis.backtest import BacktestConfig, BacktestEngine
from market_analysis.data import DataValidationError
from market_analysis.indicators import IndicatorConfig, IndicatorSnapshot
from market_analysis.models import AssetSpec, Fill, MarketSlice, PriceBar
from market_analysis.portfolio import run_portfolio
from market_analysis.universe import (
    BenchmarkSettings,
    ExecutionSettings,
    PortfolioSettings,
    RiskSettings,
    StrategySettings,
    UniverseSpec,
)


def make_universe(
    symbols: tuple[str, ...] = ("A",),
    strategy_name: str | None = "equal_weight",
    strategy_params: dict[str, object] | None = None,
    initial_cash: float = 1_000.0,
    cash_buffer: float = 0.0,
    max_weight: float = 1.0,
    schedule: str = "every_bar",
    threshold: float = 0.0,
    allow_fractional: bool = True,
    missing_policy: str = "carry",
    close_on_end: bool = False,
    allow_short: bool = False,
    fee_bps: float = 0.0,
    slippage_bps: float = 0.0,
    asset_costs: dict[str, tuple[float, float]] | None = None,
    risk_free_rate: float = 0.0,
) -> UniverseSpec:
    assets = []
    for symbol in symbols:
        asset_fee, asset_slippage = (asset_costs or {}).get(
            symbol,
            (fee_bps, slippage_bps),
        )
        assets.append(
            AssetSpec(
                symbol,
                Path(f"{symbol.lower()}.csv"),
                "USD",
                asset_fee,
                asset_slippage,
            )
        )
    return UniverseSpec(
        portfolio=PortfolioSettings(
            initial_cash=initial_cash,
            risk_free_rate=risk_free_rate,
            allow_short=allow_short,
            allow_fractional=allow_fractional,
            missing_order_policy=missing_policy,
            close_on_end=close_on_end,
        ),
        execution=ExecutionSettings(
            default_fee_bps=fee_bps,
            default_slippage_bps=slippage_bps,
            cash_buffer=cash_buffer,
        ),
        risk=RiskSettings(
            max_weight=max_weight,
            rebalance_schedule=schedule,
            rebalance_threshold=threshold,
        ),
        strategy=(
            StrategySettings(strategy_name, strategy_params or {})
            if strategy_name is not None
            else None
        ),
        assets=tuple(assets),
        benchmark=BenchmarkSettings(),
    )


def make_slice(
    timestamp: datetime,
    prices: dict[str, float | tuple[float, float]],
) -> MarketSlice:
    bars = {}
    for symbol, values in prices.items():
        open_price, close = values if isinstance(values, tuple) else (values, values)
        bars[symbol] = PriceBar(
            timestamp=timestamp,
            open=open_price,
            high=max(open_price, close) + 1.0,
            low=min(open_price, close) - 1.0,
            close=close,
            volume=1_000.0,
        )
    return MarketSlice(timestamp, bars)


def day_slice(day: int, prices: dict[str, float | tuple[float, float]]) -> MarketSlice:
    return make_slice(datetime(2024, 1, day, tzinfo=timezone.utc), prices)


class SequenceStrategy:
    def __init__(self, *targets: dict[str, float] | None) -> None:
        self.targets = iter(targets)

    def on_slice(
        self,
        market_slice: MarketSlice,
        indicators: dict[str, IndicatorSnapshot],
    ) -> dict[str, float] | None:
        return next(self.targets, None)


class PortfolioRegressionTests(unittest.TestCase):
    def test_single_asset_sma_rsi_matches_backtest_exactly(self) -> None:
        slices = [
            day_slice(1, {"A": (100.0, 100.0)}),
            day_slice(2, {"A": (110.0, 110.0)}),
            day_slice(3, {"A": (100.0, 120.0)}),
            day_slice(4, {"A": (120.0, 90.0)}),
            day_slice(5, {"A": (80.0, 80.0)}),
        ]
        bars = [market_slice.bars["A"] for market_slice in slices]
        indicator_config = IndicatorConfig(
            fast_period=1,
            slow_period=2,
            rsi_period=2,
            atr_period=2,
            bollinger_period=2,
            macd_fast_period=1,
            macd_slow_period=2,
            macd_signal_period=2,
        )
        backtest = BacktestEngine(
            BacktestConfig(
                initial_cash=1_000.0,
                fee_bps=5.0,
                slippage_bps=1.0,
                rsi_threshold=None,
            ),
            indicator_config,
        ).run(bars)
        universe = make_universe(
            strategy_name="sma_rsi",
            strategy_params={"fast": 1, "slow": 2, "rsi": 2, "use_rsi_filter": False},
            fee_bps=5.0,
            slippage_bps=1.0,
        )
        result = run_portfolio(universe, slices=slices)

        expected_fills = 2 * len(backtest.trades) + int(backtest.open_position)
        self.assertEqual(result.fills_count, expected_fills)
        self.assertAlmostEqual(result.final_nav, backtest.final_value, delta=1e-6)
        self.assertAlmostEqual(result.final_cash, backtest.final_value, delta=1e-6)
        self.assertAlmostEqual(result.total_return_pct, backtest.total_return_pct, delta=1e-6)
        self.assertAlmostEqual(result.cagr_pct, backtest.cagr_pct, delta=1e-6)
        self.assertAlmostEqual(result.max_drawdown_pct, backtest.max_drawdown_pct, delta=1e-6)
        self.assertAlmostEqual(result.sharpe_ratio, backtest.sharpe_ratio, delta=1e-6)
        self.assertAlmostEqual(result.sortino_ratio, backtest.sortino_ratio, delta=1e-6)
        self.assertAlmostEqual(
            result.annualized_volatility_pct,
            backtest.annualized_volatility_pct,
            delta=1e-6,
        )
        self.assertAlmostEqual(result.exposure_pct, backtest.exposure_pct, delta=1e-6)

        trade = backtest.trades[0]
        fee_rate = 5.0 / 10_000.0
        expected_fees = (
            trade.quantity * trade.entry_price * fee_rate
            + trade.quantity * trade.exit_price * fee_rate
        )
        self.assertAlmostEqual(result.total_fees, expected_fees, delta=1e-6)
        self.assertEqual(result.fills[0].fill_price, trade.entry_price)
        self.assertEqual(result.fills[1].fill_price, trade.exit_price)
        self.assertEqual(result.fills[0].quantity, trade.quantity)
        self.assertEqual(result.fills[1].quantity, trade.quantity)


class PortfolioExecutionTests(unittest.TestCase):
    def test_sells_finance_scaled_buys_on_opening_gap(self) -> None:
        universe = make_universe(
            symbols=("A", "B"),
            fee_bps=100.0,
            slippage_bps=100.0,
        )
        slices = [
            day_slice(1, {"A": 100.0, "B": 200.0}),
            day_slice(2, {"A": 100.0, "B": 200.0}),
            day_slice(3, {"A": 120.0, "B": 1_000.0}),
        ]
        strategy = SequenceStrategy({"A": 1.0}, {"A": 0.0, "B": 1.0}, None)
        result = run_portfolio(universe, strategy=strategy, slices=slices)

        self.assertEqual([fill.side for fill in result.fills], ["buy", "sell", "buy"])
        self.assertEqual([fill.symbol for fill in result.fills], ["A", "A", "B"])
        initial_buy, sale, purchase = result.fills
        self.assertEqual(sale.quantity, initial_buy.quantity)
        exec_nav = sale.quantity * sale.market_price
        cash_after_sale = sale.notional - sale.fee
        fee_rate = 0.01
        slippage_rate = 0.01
        raw_buy_qty = exec_nav / (
            purchase.market_price * (1.0 + slippage_rate) * (1.0 + fee_rate)
        )
        expected_qty = raw_buy_qty * cash_after_sale / exec_nav
        self.assertAlmostEqual(purchase.quantity, expected_qty, delta=1e-6)
        self.assertLess(purchase.quantity, raw_buy_qty)
        self.assertGreaterEqual(result.final_cash, 0.0)

    def test_missing_order_policy_carry_vs_drop(self) -> None:
        slices = [
            day_slice(1, {"A": 100.0, "B": 200.0}),
            day_slice(2, {"B": 201.0}),
            day_slice(3, {"A": 105.0, "B": 202.0}),
        ]
        carry_universe = make_universe(symbols=("A", "B"), missing_policy="carry")
        carry = run_portfolio(
            carry_universe,
            strategy=SequenceStrategy({"A": 1.0}, None, None),
            slices=slices,
        )
        self.assertEqual(len(carry.fills), 1)
        self.assertEqual(carry.fills[0].symbol, "A")
        self.assertEqual(carry.fills[0].timestamp.day, 3)

        drop_universe = make_universe(symbols=("A", "B"), missing_policy="drop")
        drop = run_portfolio(
            drop_universe,
            strategy=SequenceStrategy({"A": 1.0}, None, None),
            slices=slices,
        )
        self.assertEqual(drop.fills, ())
        for result in (carry, drop):
            self.assertTrue(all(fill.timestamp.day != 2 for fill in result.fills))

    def test_monthly_schedule_blocks_intra_month_rebalance(self) -> None:
        universe = make_universe(schedule="monthly")
        slices = [day_slice(1, {"A": 100.0}), day_slice(2, {"A": 110.0}), day_slice(3, {"A": 120.0})]
        result = run_portfolio(
            universe,
            strategy=SequenceStrategy({"A": 1.0}, {"A": 0.0}, {"A": 0.0}),
            slices=slices,
        )
        self.assertEqual(result.fills_count, 1)
        self.assertEqual(result.fills[0].side, "buy")
        self.assertGreater(result.final_positions[0].quantity, 0.0)

    def test_threshold_blocks_micro_orders(self) -> None:
        universe = make_universe(threshold=0.6)
        slices = [day_slice(1, {"A": 100.0}), day_slice(2, {"A": 110.0}), day_slice(3, {"A": 120.0})]
        result = run_portfolio(
            universe,
            strategy=SequenceStrategy({"A": 1.0}, {"A": 0.5}, None),
            slices=slices,
        )
        self.assertEqual(result.fills_count, 1)
        self.assertEqual(result.fills[0].side, "buy")

    def test_integer_quantities_and_cash_invariant(self) -> None:
        universe = make_universe(
            symbols=("A", "B"),
            allow_fractional=False,
            fee_bps=5.0,
            slippage_bps=1.0,
        )
        slices = [
            day_slice(1, {"A": 100.0, "B": 200.0}),
            day_slice(2, {"A": 101.0, "B": 201.0}),
            day_slice(3, {"A": 102.0, "B": 202.0}),
        ]
        result = run_portfolio(
            universe,
            strategy=SequenceStrategy(
                {"A": 0.6, "B": 0.6},
                {"A": 0.0, "B": 0.0},
                None,
            ),
            slices=slices,
        )
        self.assertEqual(result.fills_count, 4)
        for fill in result.fills:
            self.assertTrue(fill.quantity.is_integer())
        for position in result.final_positions:
            self.assertTrue(position.quantity.is_integer())
        self.assertGreaterEqual(result.final_cash, 0.0)
        self.assertAlmostEqual(
            result.final_cash + sum(position.market_value for position in result.final_positions),
            result.final_nav,
            delta=1e-6,
        )

    def test_asset_fee_and_slippage_overrides(self) -> None:
        universe = make_universe(
            symbols=("A", "B"),
            fee_bps=5.0,
            slippage_bps=1.0,
            asset_costs={"A": (50.0, 10.0)},
        )
        slices = [day_slice(1, {"A": 100.0, "B": 200.0}), day_slice(2, {"A": 100.0, "B": 200.0})]
        result = run_portfolio(
            universe,
            strategy=SequenceStrategy({"A": 0.5, "B": 0.5}, None),
            slices=slices,
        )
        self.assertEqual(result.fills_count, 2)
        for fill in result.fills:
            fee_bps, slippage_bps = (50.0, 10.0) if fill.symbol == "A" else (5.0, 1.0)
            self.assertAlmostEqual(fill.fee, fill.notional * fee_bps / 10_000.0)
            self.assertAlmostEqual(
                fill.fill_price,
                fill.market_price * (1.0 + slippage_bps / 10_000.0),
            )

    def test_close_on_end_true_vs_false(self) -> None:
        slices = [day_slice(1, {"A": 100.0}), day_slice(2, {"A": 110.0})]
        open_universe = make_universe(close_on_end=False, fee_bps=5.0, slippage_bps=1.0)
        open_result = run_portfolio(
            open_universe,
            strategy=SequenceStrategy({"A": 1.0}, None),
            slices=slices,
        )
        self.assertEqual(open_result.fills_count, 1)
        self.assertEqual(len(open_result.final_positions), 1)

        closed_universe = make_universe(close_on_end=True, fee_bps=5.0, slippage_bps=1.0)
        closed_result = run_portfolio(
            closed_universe,
            strategy=SequenceStrategy({"A": 1.0}, None),
            slices=slices,
        )
        self.assertEqual(closed_result.fills_count, 2)
        self.assertEqual(closed_result.final_positions, ())
        self.assertEqual(closed_result.fills[-1].reason, "close_on_end")
        self.assertGreater(closed_result.total_fees, open_result.total_fees)
        self.assertGreater(closed_result.total_slippage_cost, open_result.total_slippage_cost)
        self.assertAlmostEqual(closed_result.final_cash, closed_result.final_nav, delta=1e-6)

    def test_multi_asset_accounting_and_json_serialization(self) -> None:
        universe = make_universe(symbols=("A", "B"), fee_bps=5.0, slippage_bps=1.0)
        slices = [
            day_slice(1, {"A": 100.0, "B": 200.0}),
            day_slice(2, {"A": 105.0, "B": 198.0}),
            day_slice(3, {"A": 110.0}),
            day_slice(4, {"A": 108.0, "B": 205.0}),
        ]
        result = run_portfolio(
            universe,
            strategy=SequenceStrategy(
                {"A": 0.5, "B": 0.5},
                {"A": 0.7, "B": 0.3},
                None,
                {"A": 0.0, "B": 0.0},
            ),
            slices=slices,
        )
        self.assertGreaterEqual(result.final_cash, 0.0)
        self.assertAlmostEqual(
            result.final_cash + sum(position.market_value for position in result.final_positions),
            result.final_nav,
            delta=1e-6,
        )
        self.assertGreater(result.total_fees, 0.0)
        self.assertGreater(result.total_slippage_cost, 0.0)
        json.dumps(result.to_dict(), allow_nan=False)

    def test_empty_flow_and_explicit_rejections(self) -> None:
        empty = run_portfolio(make_universe(), slices=[])
        self.assertEqual(empty.final_nav, empty.initial_cash)
        self.assertEqual(empty.total_return, 0.0)
        self.assertEqual(empty.fills_count, 0)
        self.assertEqual(empty.bar_count, 0)
        self.assertIsNone(empty.sharpe)
        json.dumps(empty.to_dict(), allow_nan=False)

        short_empty = run_portfolio(make_universe(allow_short=True), slices=[])
        self.assertEqual(short_empty.final_nav, short_empty.initial_cash)
        self.assertEqual(short_empty.fills_count, 0)
        with self.assertRaisesRegex(DataValidationError, "non supportée"):
            run_portfolio(make_universe(strategy_name="unknown"), slices=[])


class PortfolioStrategyTests(unittest.TestCase):
    def test_fixed_weights_are_normalized_and_leave_cash(self) -> None:
        universe = make_universe(
            symbols=("A", "B"),
            strategy_name="fixed_weights",
            strategy_params={"weights": {"a": 0.25, "B": 0.25}},
        )
        slices = [day_slice(1, {"A": 100.0, "B": 200.0}), day_slice(2, {"A": 100.0, "B": 200.0})]
        result = run_portfolio(universe, slices=slices)
        self.assertEqual(result.fills_count, 2)
        self.assertAlmostEqual(result.final_cash, 500.0, delta=1e-6)
        self.assertEqual(len(result.final_positions), 2)
        for position in result.final_positions:
            self.assertAlmostEqual(position.weight, 0.25, delta=1e-6)

    def test_fixed_weights_rejects_unknown_symbols(self) -> None:
        universe = make_universe(
            strategy_name="fixed_weights",
            strategy_params={"weights": {"UNKNOWN": 1.0}},
        )
        with self.assertRaisesRegex(ValueError, "inconnu"):
            run_portfolio(universe, slices=[])

    def test_equal_weight_active_only_uses_seen_assets(self) -> None:
        universe = make_universe(
            symbols=("A", "B", "C"),
            strategy_params={"active_only": True},
        )
        slices = [
            day_slice(1, {"A": 100.0, "B": 200.0}),
            day_slice(2, {"A": 100.0, "B": 200.0, "C": 300.0}),
            day_slice(3, {"A": 100.0, "B": 200.0, "C": 300.0}),
        ]
        result = run_portfolio(universe, slices=slices)
        self.assertIn("C", [fill.symbol for fill in result.fills])
        self.assertEqual(len(result.final_positions), 3)
        for position in result.final_positions:
            self.assertAlmostEqual(position.weight, 1.0 / 3.0, delta=1e-6)

    def test_risk_free_rate_is_converted_per_period(self) -> None:
        universe = make_universe(risk_free_rate=0.252)
        slices = [day_slice(1, {"A": 100.0}), day_slice(2, {"A": 100.0}), day_slice(3, {"A": 100.0})]
        result = run_portfolio(universe, slices=slices)
        self.assertIsNone(result.sharpe)
        self.assertEqual(result.volatility, 0.0)
        self.assertAlmostEqual(result.sortino, -sqrt(252.0), delta=1e-6)

    def test_avg_entry_price_excludes_fees(self) -> None:
        universe = make_universe(fee_bps=100.0)
        slices = [day_slice(1, {"A": 100.0}), day_slice(2, {"A": 100.0}), day_slice(3, {"A": 200.0})]
        result = run_portfolio(
            universe,
            strategy=SequenceStrategy({"A": 0.5}, {"A": 1.0}, None),
            slices=slices,
        )
        self.assertEqual(result.fills_count, 2)
        quantity = sum(fill.quantity for fill in result.fills)
        expected_average = sum(
            fill.quantity * fill.fill_price for fill in result.fills
        ) / quantity
        cost_including_fees = sum(fill.notional + fill.fee for fill in result.fills) / quantity
        position = result.final_positions[0]
        self.assertAlmostEqual(position.avg_entry_price, expected_average, delta=1e-6)
        self.assertAlmostEqual(position.avg_entry_price, 400.0 / 3.0, delta=1e-6)
        self.assertNotAlmostEqual(position.avg_entry_price, cost_including_fees, delta=1e-6)
        self.assertGreater(result.total_fees, 0.0)


class FillTests(unittest.TestCase):
    def make_fill(self, **overrides: object) -> Fill:
        values = {
            "timestamp": datetime(2024, 1, 1, tzinfo=timezone.utc),
            "symbol": " a ",
            "side": "buy",
            "quantity": 1.0,
            "market_price": 100.0,
            "fill_price": 101.0,
            "notional": 101.0,
            "fee": 0.1,
            "slippage_cost": 1.0,
            "reason": "signal",
        }
        values.update(overrides)
        return Fill(**values)

    def test_fill_normalization_and_serialization(self) -> None:
        fill = self.make_fill()
        self.assertEqual(fill.symbol, "A")
        self.assertEqual(fill.to_dict()["timestamp"], "2024-01-01T00:00:00+00:00")

    def test_fill_rejects_invalid_side_quantity_and_numbers(self) -> None:
        with self.assertRaisesRegex(ValueError, "side"):
            self.make_fill(side="hold")
        with self.assertRaisesRegex(ValueError, "quantity"):
            self.make_fill(quantity=0.0)
        with self.assertRaisesRegex(ValueError, "fini"):
            self.make_fill(fee=float("nan"))


if __name__ == "__main__":
    unittest.main()
