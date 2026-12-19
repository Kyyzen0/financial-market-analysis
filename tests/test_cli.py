from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta
from math import sin
from pathlib import Path

from market_analysis.cli import main


class CLITests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary_directory.name)
        self.csv_path = self.directory / "prices.csv"
        self.write_sample(self.csv_path, 60)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def write_sample(self, path: Path, count: int) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["timestamp", "open", "high", "low", "close", "volume"])
            previous_close = 100.0
            for index in range(count):
                close = 100.0 + index * 0.5 + 5.0 * sin(index / 5.0)
                open_price = previous_close
                writer.writerow(
                    [
                        (datetime(2024, 1, 1) + timedelta(days=index)).isoformat(),
                        open_price,
                        max(open_price, close) + 1.0,
                        min(open_price, close) - 1.0,
                        close,
                        1_000 + index,
                    ]
                )
                previous_close = close

    def run_cli(self, arguments: list[str]) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = main(arguments)
        return status, stdout.getvalue(), stderr.getvalue()

    def test_validate_command(self) -> None:
        status, stdout, stderr = self.run_cli(["validate", str(self.csv_path)])
        self.assertEqual(status, 0, stderr)
        self.assertIn("60 barres valides", stdout)

    def test_analyze_command_writes_json_report(self) -> None:
        output = self.directory / "report.json"
        status, stdout, stderr = self.run_cli(
            [
                "analyze",
                str(self.csv_path),
                "--fast",
                "2",
                "--slow",
                "5",
                "--rsi",
                "3",
                "--atr",
                "3",
                "--bollinger",
                "5",
                "--macd-fast",
                "2",
                "--macd-slow",
                "5",
                "--macd-signal",
                "2",
                "--no-rsi-filter",
                "--output",
                str(output),
                "--json",
            ]
        )
        self.assertEqual(status, 0, stderr)
        payload = json.loads(stdout)
        self.assertEqual(payload["period"]["bars"], 60)
        self.assertGreater(payload["performance"]["final_value"], 0.0)
        self.assertIsNotNone(payload["latest_indicators"]["sma_slow"])
        self.assertEqual(json.loads(output.read_text(encoding="utf-8")), payload)

    def test_analyze_command_prints_human_summary(self) -> None:
        status, stdout, stderr = self.run_cli(
            [
                "analyze",
                str(self.csv_path),
                "--fast",
                "2",
                "--slow",
                "5",
                "--macd-fast",
                "2",
                "--macd-slow",
                "5",
            ]
        )
        self.assertEqual(status, 0, stderr)
        self.assertIn("Analyse de marché", stdout)
        self.assertIn("Performance", stdout)

    def test_invalid_periods_return_an_error(self) -> None:
        status, stdout, stderr = self.run_cli(
            ["analyze", str(self.csv_path), "--fast", "10", "--slow", "5"]
        )
        self.assertEqual(status, 2)
        self.assertEqual(stdout, "")
        self.assertIn("fast_period", stderr)

    def test_invalid_csv_returns_an_error(self) -> None:
        invalid = self.directory / "invalid.csv"
        invalid.write_text("timestamp,open,high,low\n2024-01-01,1,2,0\n", encoding="utf-8")
        status, stdout, stderr = self.run_cli(["validate", str(invalid)])
        self.assertEqual(status, 2)
        self.assertEqual(stdout, "")
        self.assertIn("close", stderr)


if __name__ == "__main__":
    unittest.main()
