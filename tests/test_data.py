from __future__ import annotations

import tempfile
import textwrap
import unittest
from datetime import datetime, timezone
from pathlib import Path

from market_analysis.data import DataValidationError, load_bars


class DataTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary_directory.name) / "prices.csv"

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def write_csv(self, content: str) -> None:
        self.path.write_text(textwrap.dedent(content).lstrip(), encoding="utf-8")

    def test_reads_date_alias_and_normalizes_timestamp(self) -> None:
        self.write_csv(
            """
            date,open,high,low,close,volume
            2024-01-01T00:00:00Z,100,102,99,101,1500
            """
        )
        bars = load_bars(self.path)
        self.assertEqual(len(bars), 1)
        self.assertEqual(bars[0].timestamp, datetime(2024, 1, 1, tzinfo=timezone.utc))
        self.assertEqual(bars[0].close, 101.0)
        self.assertEqual(bars[0].volume, 1500.0)

    def test_volume_is_optional(self) -> None:
        self.write_csv(
            """
            timestamp,open,high,low,close
            2024-01-01,100,102,99,101
            """
        )
        self.assertEqual(load_bars(self.path)[0].volume, 0.0)

    def test_rejects_missing_columns(self) -> None:
        self.write_csv(
            """
            timestamp,open,high,low
            2024-01-01,100,102,99
            """
        )
        with self.assertRaisesRegex(DataValidationError, "close"):
            load_bars(self.path)

    def test_rejects_invalid_ohlc(self) -> None:
        self.write_csv(
            """
            timestamp,open,high,low,close,volume
            2024-01-01,100,99,98,100,1500
            """
        )
        with self.assertRaisesRegex(DataValidationError, "Ligne 2"):
            load_bars(self.path)

    def test_rejects_non_finite_prices(self) -> None:
        self.write_csv(
            """
            timestamp,open,high,low,close,volume
            2024-01-01,100,102,99,NaN,1500
            """
        )
        with self.assertRaisesRegex(DataValidationError, "fini"):
            load_bars(self.path)

    def test_rejects_non_increasing_timestamps(self) -> None:
        self.write_csv(
            """
            timestamp,open,high,low,close,volume
            2024-01-02,100,102,99,101,1500
            2024-01-01,101,103,100,102,1600
            """
        )
        with self.assertRaisesRegex(DataValidationError, "strictement croissants"):
            load_bars(self.path)

    def test_rejects_header_without_data(self) -> None:
        self.write_csv("timestamp,open,high,low,close,volume\n")
        with self.assertRaisesRegex(DataValidationError, "aucune barre"):
            load_bars(self.path)


if __name__ == "__main__":
    unittest.main()
