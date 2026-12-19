from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from lot4_utils import write_price_csv
from market_analysis.cli import main
from market_analysis.data import read_bars
from market_analysis.indicators import IndicatorConfig, IndicatorSuite


FIELDS = [
    "timestamp",
    "symbol",
    "close",
    "sma_fast",
    "sma_slow",
    "rsi",
    "atr",
    "macd_line",
    "macd_signal",
    "macd_histogram",
    "bollinger_middle",
    "bollinger_upper",
    "bollinger_lower",
]


class IndicatorCLITests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.csv_path = self.root / "prices.csv"
        write_price_csv(
            self.csv_path,
            [(day, float(90 + day * 10), float(90 + day * 10)) for day in range(1, 6)],
        )
        self.small_parameters = [
            "--fast",
            "1",
            "--slow",
            "2",
            "--rsi",
            "2",
            "--atr",
            "2",
            "--macd-fast",
            "1",
            "--macd-slow",
            "2",
            "--macd-signal",
            "2",
            "--bb-period",
            "2",
            "--bb-stddev",
            "2",
        ]

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def run_cli(self, arguments: list[str]) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = main(arguments)
        return status, stdout.getvalue(), stderr.getvalue()

    def test_single_csv_export_matches_indicator_suite_and_warmup(self) -> None:
        status, stdout, stderr = self.run_cli(
            ["indicators", str(self.csv_path), *self.small_parameters, "--format", "csv"]
        )
        self.assertEqual(status, 0, stderr)
        reader = csv.DictReader(io.StringIO(stdout))
        self.assertEqual(reader.fieldnames, FIELDS)
        rows = list(reader)
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[0]["symbol"], "PRICES")
        self.assertEqual(rows[0]["sma_slow"], "")
        self.assertEqual(rows[0]["rsi"], "")
        self.assertEqual(rows[0]["atr"], "")
        self.assertEqual(rows[0]["macd_line"], "")
        self.assertEqual(rows[0]["bollinger_middle"], "")

        config = IndicatorConfig(
            fast_period=1,
            slow_period=2,
            rsi_period=2,
            atr_period=2,
            bollinger_period=2,
            bollinger_std=2.0,
            macd_fast_period=1,
            macd_slow_period=2,
            macd_signal_period=2,
        )
        suite = IndicatorSuite(config)
        snapshots = [suite.update(bar) for bar in read_bars(self.csv_path)]
        for index, (row, snapshot) in enumerate(zip(rows, snapshots)):
            with self.subTest(index=index):
                self.assertAlmostEqual(float(row["close"]), snapshot.close)
                for field, value in (
                    ("sma_fast", snapshot.sma_fast),
                    ("sma_slow", snapshot.sma_slow),
                    ("rsi", snapshot.rsi),
                    ("atr", snapshot.atr),
                    ("macd_line", snapshot.macd.line if snapshot.macd else None),
                    ("macd_signal", snapshot.macd.signal if snapshot.macd else None),
                    (
                        "macd_histogram",
                        snapshot.macd.histogram if snapshot.macd else None,
                    ),
                    (
                        "bollinger_middle",
                        snapshot.bollinger.middle if snapshot.bollinger else None,
                    ),
                    (
                        "bollinger_upper",
                        snapshot.bollinger.upper if snapshot.bollinger else None,
                    ),
                    (
                        "bollinger_lower",
                        snapshot.bollinger.lower if snapshot.bollinger else None,
                    ),
                ):
                    if value is None:
                        self.assertEqual(row[field], "")
                    else:
                        self.assertAlmostEqual(float(row[field]), value)

    def test_jsonl_output_file_has_null_warmup_and_no_non_finite_values(self) -> None:
        output = self.root / "indicators.jsonl"
        status, stdout, stderr = self.run_cli(
            [
                "indicators",
                str(self.csv_path),
                *self.small_parameters,
                "--format",
                "jsonl",
                "--output",
                str(output),
            ]
        )
        self.assertEqual(status, 0, stderr)
        self.assertEqual(stdout, "")
        lines = output.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 5)
        payloads = [json.loads(line) for line in lines]
        self.assertIsNone(payloads[0]["sma_slow"])
        self.assertIsNone(payloads[0]["macd_signal"])
        self.assertIsNone(payloads[0]["bollinger_upper"])
        self.assertAlmostEqual(payloads[1]["sma_slow"], 105.0)
        self.assertNotIn("NaN", output.read_text(encoding="utf-8"))
        self.assertNotIn("Infinity", output.read_text(encoding="utf-8"))

    def test_manifest_exports_all_assets_or_one_symbol(self) -> None:
        manifest = Path(__file__).resolve().parents[1] / "examples" / "portfolio.toml"
        status, stdout, stderr = self.run_cli(
            ["indicators", str(manifest), *self.small_parameters, "--format", "csv"]
        )
        self.assertEqual(status, 0, stderr)
        rows = list(csv.DictReader(io.StringIO(stdout)))
        self.assertEqual(len(rows), 11)
        self.assertEqual({row["symbol"] for row in rows}, {"ASSET_A", "ASSET_B", "ASSET_C"})
        timestamps = [row["timestamp"] for row in rows]
        self.assertEqual(timestamps, sorted(timestamps))

        status, stdout, stderr = self.run_cli(
            [
                "indicators",
                str(manifest),
                *self.small_parameters,
                "--symbol",
                "asset_a",
                "--format",
                "jsonl",
            ]
        )
        self.assertEqual(status, 0, stderr)
        payloads = [json.loads(line) for line in stdout.splitlines()]
        self.assertEqual(len(payloads), 4)
        self.assertEqual({payload["symbol"] for payload in payloads}, {"ASSET_A"})
        self.assertIsNone(payloads[0]["sma_slow"])

    def test_unknown_symbol_and_invalid_periods_return_errors(self) -> None:
        manifest = Path(__file__).resolve().parents[1] / "examples" / "portfolio.toml"
        status, stdout, stderr = self.run_cli(
            ["indicators", str(manifest), "--symbol", "UNKNOWN"]
        )
        self.assertEqual(status, 2)
        self.assertEqual(stdout, "")
        self.assertIn("UNKNOWN", stderr)

        status, stdout, stderr = self.run_cli(
            ["indicators", str(self.csv_path), "--fast", "10", "--slow", "5"]
        )
        self.assertEqual(status, 2)
        self.assertIn("fast_period", stderr)


if __name__ == "__main__":
    unittest.main()
