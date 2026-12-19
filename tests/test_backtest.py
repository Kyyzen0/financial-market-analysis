from __future__ import annotations

import json
import unittest
from datetime import datetime, timedelta

from market_analysis.backtest import BacktestConfig, BacktestEngine
from market_analysis.indicators import IndicatorConfig
from market_analysis.models import PriceBar


def make_bars(closes: list[float], opens: list[float] | None = None) -> list[PriceBar]:
    bars = []
    for index, close in enumerate(closes):
        open_price = close if opens is None else opens[index]
        bars.append(
            PriceBar(
                timestamp=datetime(2024, 1, 1) + timedelta(days=index),
                open=open_price,
                high=max(open_price, close) + 1.0,
                low=min(open_price, close) - 1.0,
                close=close,
                volume=1_000.0,
            )
        )
    return bars


def indicator_config() -> IndicatorConfig:
    return IndicatorConfig(
        fast_period=1,
        slow_period=2,
        rsi_period=2,
        atr_period=2,
        bollinger_period=2,
        macd_fast_period=1,
        macd_slow_period=2,
        macd_signal_period=2,
    )


def backtest_config(**overrides: float) -> BacktestConfig:
    values: dict[str, float] = {
        "initial_cash": 1_000.0,
        "fee_bps": 0.0,
        "slippage_bps": 0.0,
        "rsi_threshold": None,
    }
    values.update(overrides)
    return BacktestConfig(**values)


class BacktestTests(unittest.TestCase):
    def test_buy_signal_is_executed_at_next_open(self) -> None:
        bars = make_bars([100.0, 110.0, 120.0], [100.0, 110.0, 100.0])
        result = BacktestEngine(backtest_config(), indicator_config()).run(bars)
        self.assertEqual(result.final_value, 1_200.0)
        self.assertAlmostEqual(result.total_return_pct, 20.0)
        self.assertTrue(result.open_position)
        self.assertEqual(len(result.trades), 0)
        self.assertEqual(len(result.signals), 1)
        self.assertEqual(result.signals[0].timestamp, bars[1].timestamp)

    def test_round_trip_executes_sale_at_next_open(self) -> None:
        bars = make_bars(
            [100.0, 110.0, 120.0, 90.0, 80.0],
            [100.0, 110.0, 100.0, 120.0, 80.0],
        )
        result = BacktestEngine(backtest_config(), indicator_config()).run(bars)
        self.assertEqual(result.final_value, 800.0)
        self.assertFalse(result.open_position)
        self.assertEqual(len(result.trades), 1)
        trade = result.trades[0]
        self.assertEqual(trade.entry_price, 100.0)
        self.assertEqual(trade.exit_price, 80.0)
        self.assertEqual(trade.quantity, 10.0)
        self.assertEqual(trade.net_pnl, -200.0)
        self.assertEqual(trade.return_pct, -20.0)
        self.assertEqual(result.win_rate_pct, 0.0)
        self.assertAlmostEqual(result.max_drawdown_pct, 100.0 / 3.0)
        json.dumps(result.to_dict(), allow_nan=False)

    def test_fees_reduce_final_value(self) -> None:
        bars = make_bars(
            [100.0, 110.0, 120.0, 90.0, 80.0],
            [100.0, 110.0, 100.0, 120.0, 80.0],
        )
        without_fees = BacktestEngine(backtest_config(), indicator_config()).run(bars)
        with_fees = BacktestEngine(
            backtest_config(fee_bps=100.0),
            indicator_config(),
        ).run(bars)
        self.assertLess(with_fees.final_value, without_fees.final_value)
        self.assertLess(with_fees.trades[0].net_pnl, without_fees.trades[0].net_pnl)

    def test_flat_market_does_not_trade(self) -> None:
        result = BacktestEngine(backtest_config(), indicator_config()).run(
            make_bars([100.0, 100.0, 100.0])
        )
        self.assertEqual(result.final_value, 1_000.0)
        self.assertEqual(result.total_return_pct, 0.0)
        self.assertEqual(result.exposure_pct, 0.0)
        self.assertEqual(result.max_drawdown_pct, 0.0)
        self.assertEqual(result.trades, ())
        self.assertIsNone(result.sharpe_ratio)
        self.assertIsNone(result.sortino_ratio)

    def test_empty_input_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "au moins une barre"):
            BacktestEngine(backtest_config(), indicator_config()).run([])

    def test_invalid_financial_config_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "initial_cash"):
            BacktestConfig(initial_cash=0.0)
        with self.assertRaisesRegex(ValueError, "fee_bps"):
            BacktestConfig(fee_bps=-1.0)
        with self.assertRaisesRegex(ValueError, "rsi_threshold"):
            BacktestConfig(rsi_threshold=101.0)


if __name__ == "__main__":
    unittest.main()
