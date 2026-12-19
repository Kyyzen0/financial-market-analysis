from __future__ import annotations

import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone
from pathlib import Path

from market_analysis.models import AssetSpec, MarketSlice, PriceBar


def make_bar(timestamp: datetime) -> PriceBar:
    return PriceBar(
        timestamp=timestamp,
        open=100.0,
        high=101.0,
        low=99.0,
        close=100.5,
        volume=1_000.0,
    )


class AssetSpecTests(unittest.TestCase):
    def test_normalizes_symbol_currency_path_and_optional_numbers(self) -> None:
        asset = AssetSpec(" spy ", "data/spy.csv", " usd ", 3, 1)
        self.assertEqual(asset.symbol, "SPY")
        self.assertEqual(asset.currency, "USD")
        self.assertEqual(asset.path, Path("data/spy.csv"))
        self.assertEqual(asset.fee_bps, 3.0)
        self.assertEqual(asset.slippage_bps, 1.0)

    def test_rejects_empty_symbol_and_currency(self) -> None:
        with self.assertRaisesRegex(ValueError, "symbol"):
            AssetSpec("  ", Path("spy.csv"), "USD")
        with self.assertRaisesRegex(ValueError, "currency"):
            AssetSpec("SPY", Path("spy.csv"), " ")

    def test_rejects_invalid_fee_and_slippage_values(self) -> None:
        values = (-1.0, float("nan"), float("inf"), True)
        for value in values:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    AssetSpec("SPY", Path("spy.csv"), "USD", fee_bps=value)
                with self.assertRaises(ValueError):
                    AssetSpec("SPY", Path("spy.csv"), "USD", slippage_bps=value)

    def test_is_frozen(self) -> None:
        asset = AssetSpec("SPY", Path("spy.csv"), "USD")
        with self.assertRaises(FrozenInstanceError):
            asset.symbol = "OTHER"


class MarketSliceTests(unittest.TestCase):
    def test_rejects_naive_timestamp(self) -> None:
        timestamp = datetime(2024, 1, 1)
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            MarketSlice(timestamp, {"SPY": make_bar(timestamp)})

    def test_normalizes_aware_timestamp_and_symbols_to_utc(self) -> None:
        utc_timestamp = datetime(2024, 1, 1, tzinfo=timezone.utc)
        local_timestamp = datetime(
            2024,
            1,
            1,
            2,
            tzinfo=timezone(timedelta(hours=2)),
        )
        market_slice = MarketSlice(local_timestamp, {" spy ": make_bar(utc_timestamp)})
        self.assertEqual(market_slice.timestamp, utc_timestamp)
        self.assertEqual(market_slice.timestamp.tzinfo, timezone.utc)
        self.assertEqual(list(market_slice.bars), ["SPY"])

    def test_rejects_bar_with_different_timestamp(self) -> None:
        timestamp = datetime(2024, 1, 1, tzinfo=timezone.utc)
        other = datetime(2024, 1, 2, tzinfo=timezone.utc)
        with self.assertRaisesRegex(ValueError, "même horodatage"):
            MarketSlice(timestamp, {"SPY": make_bar(other)})

    def test_rejects_duplicate_normalized_keys(self) -> None:
        timestamp = datetime(2024, 1, 1, tzinfo=timezone.utc)
        bar = make_bar(timestamp)
        with self.assertRaisesRegex(ValueError, "dupliqué"):
            MarketSlice(timestamp, {"spy": bar, "SPY": bar})

    def test_rejects_non_price_bar_values(self) -> None:
        timestamp = datetime(2024, 1, 1, tzinfo=timezone.utc)
        with self.assertRaisesRegex(ValueError, "PriceBar"):
            MarketSlice(timestamp, {"SPY": object()})


if __name__ == "__main__":
    unittest.main()
