from __future__ import annotations

import unittest
from datetime import datetime, timedelta
from math import sqrt

from market_analysis.indicators import (
    ATR,
    EMA,
    MACD,
    RSI,
    SMA,
    BollingerBands,
    IndicatorConfig,
    IndicatorSuite,
)
from market_analysis.models import PriceBar


def make_bar(
    day: int,
    close: float,
    open_price: float | None = None,
    high: float | None = None,
    low: float | None = None,
) -> PriceBar:
    open_value = close if open_price is None else open_price
    return PriceBar(
        timestamp=datetime(2024, 1, 1) + timedelta(days=day),
        open=open_value,
        high=max(open_value, close) + 1 if high is None else high,
        low=min(open_value, close) - 1 if low is None else low,
        close=close,
        volume=1_000.0,
    )


class IndicatorTests(unittest.TestCase):
    def test_sma_uses_a_bounded_rolling_window(self) -> None:
        indicator = SMA(3)
        self.assertIsNone(indicator.update(1.0))
        self.assertIsNone(indicator.update(2.0))
        self.assertEqual(indicator.update(3.0), 2.0)
        self.assertEqual(indicator.update(4.0), 3.0)
        self.assertEqual(indicator.update(5.0), 4.0)

    def test_ema_is_seeded_with_sma(self) -> None:
        indicator = EMA(3)
        self.assertIsNone(indicator.update(1.0))
        self.assertIsNone(indicator.update(2.0))
        self.assertEqual(indicator.update(3.0), 2.0)
        self.assertEqual(indicator.update(4.0), 3.0)
        self.assertEqual(indicator.update(5.0), 4.0)

    def test_rsi_uses_wilder_smoothing(self) -> None:
        indicator = RSI(3)
        values = [100.0, 101.0, 100.0, 102.0, 103.0]
        results = [indicator.update(value) for value in values]
        self.assertIsNone(results[2])
        self.assertAlmostEqual(results[3], 75.0)
        self.assertAlmostEqual(results[4], 81.81818181818181)

    def test_rsi_handles_flat_rising_and_falling_series(self) -> None:
        flat = RSI(2)
        rising = RSI(2)
        falling = RSI(2)
        for value in (100.0, 100.0, 100.0):
            flat_result = flat.update(value)
        for value in (100.0, 101.0, 102.0):
            rising_result = rising.update(value)
        for value in (102.0, 101.0, 100.0):
            falling_result = falling.update(value)
        self.assertEqual(flat_result, 50.0)
        self.assertEqual(rising_result, 100.0)
        self.assertEqual(falling_result, 0.0)

    def test_atr_uses_true_range_and_wilder_smoothing(self) -> None:
        indicator = ATR(2)
        self.assertIsNone(indicator.update(10.0, 8.0, 9.0))
        self.assertEqual(indicator.update(11.0, 9.0, 10.0), 2.0)
        self.assertEqual(indicator.update(15.0, 11.0, 14.0), 3.5)

    def test_bollinger_bands_use_population_deviation(self) -> None:
        indicator = BollingerBands(3, 2.0)
        self.assertIsNone(indicator.update(1.0))
        self.assertIsNone(indicator.update(2.0))
        result = indicator.update(3.0)
        self.assertIsNotNone(result)
        deviation = sqrt(2.0 / 3.0)
        self.assertAlmostEqual(result.middle, 2.0)
        self.assertAlmostEqual(result.upper, 2.0 + 2.0 * deviation)
        self.assertAlmostEqual(result.lower, 2.0 - 2.0 * deviation)

    def test_macd_waits_for_slow_and_signal_periods(self) -> None:
        indicator = MACD(2, 3, 2)
        self.assertIsNone(indicator.update(1.0))
        self.assertIsNone(indicator.update(2.0))
        third = indicator.update(3.0)
        self.assertIsNotNone(third)
        self.assertAlmostEqual(third.line, 0.5)
        self.assertIsNone(third.signal)
        fourth = indicator.update(4.0)
        self.assertIsNotNone(fourth)
        self.assertAlmostEqual(fourth.line, 0.5)
        self.assertAlmostEqual(fourth.signal, 0.5)
        self.assertAlmostEqual(fourth.histogram, 0.0)

    def test_suite_produces_a_complete_snapshot_after_warm_up(self) -> None:
        config = IndicatorConfig(
            fast_period=1,
            slow_period=2,
            rsi_period=2,
            atr_period=2,
            bollinger_period=2,
            macd_fast_period=1,
            macd_slow_period=2,
            macd_signal_period=2,
        )
        suite = IndicatorSuite(config)
        suite.update(make_bar(0, 100.0))
        suite.update(make_bar(1, 110.0))
        snapshot = suite.update(make_bar(2, 120.0))
        self.assertEqual(snapshot.sma_fast, 120.0)
        self.assertEqual(snapshot.sma_slow, 115.0)
        self.assertEqual(snapshot.rsi, 100.0)
        self.assertIsNotNone(snapshot.atr)
        self.assertIsNotNone(snapshot.bollinger)
        self.assertIsNotNone(snapshot.macd)

    def test_config_rejects_inverted_periods(self) -> None:
        with self.assertRaisesRegex(ValueError, "fast_period"):
            IndicatorConfig(fast_period=20, slow_period=10)


if __name__ == "__main__":
    unittest.main()
