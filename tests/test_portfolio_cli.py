from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from shutil import copytree

from market_analysis.cli import main


class PortfolioCLITests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary_directory.name)
        self.repository_root = Path(__file__).resolve().parents[1]
        self.manifest = self.repository_root / "examples" / "portfolio.toml"

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def run_cli(self, arguments: list[str]) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = main(arguments)
        return status, stdout.getvalue(), stderr.getvalue()

    def test_portfolio_summary(self) -> None:
        status, stdout, stderr = self.run_cli(["portfolio", str(self.manifest)])
        self.assertEqual(status, 0, stderr)
        self.assertIn("Portfolio multi-actifs", stdout)
        self.assertIn("NAV finale", stdout)
        self.assertIn("Turnover two-way", stdout)
        self.assertIn("ASSET_A", stdout)

    def test_portfolio_json(self) -> None:
        status, stdout, stderr = self.run_cli(["portfolio", str(self.manifest), "--json"])
        self.assertEqual(status, 0, stderr)
        payload = json.loads(stdout)
        self.assertEqual(payload["config"]["strategy"]["name"], "equal_weight")
        self.assertEqual(payload["period"]["bars"], 5)
        self.assertGreater(payload["performance"]["final_nav"], 0.0)
        self.assertEqual(payload["performance"]["fills_count"], len(payload["fills"]))
        self.assertEqual(len(payload["assets"]), 3)
        self.assertEqual(
            payload["performance"]["turnover_convention"],
            "two_way_traded_notional_over_avg_nav",
        )

    def test_portfolio_output_file(self) -> None:
        output = self.directory / "portfolio.json"
        status, stdout, stderr = self.run_cli(
            ["portfolio", str(self.manifest), "--json", "--output", str(output)]
        )
        self.assertEqual(status, 0, stderr)
        self.assertEqual(json.loads(output.read_text(encoding="utf-8")), json.loads(stdout))

    def test_invalid_manifest_returns_nonzero(self) -> None:
        invalid = self.directory / "invalid.toml"
        invalid.write_text("[portfolio\n", encoding="utf-8")
        status, stdout, stderr = self.run_cli(["portfolio", str(invalid)])
        self.assertEqual(status, 2)
        self.assertEqual(stdout, "")
        self.assertIn("Erreur", stderr)
        self.assertIn("TOML", stderr)

    def test_unknown_strategy_returns_nonzero(self) -> None:
        copytree(self.manifest.parent / "data", self.directory / "data")
        invalid = self.directory / "unknown.toml"
        content = self.manifest.read_text(encoding="utf-8").replace(
            'name = "equal_weight"',
            'name = "not_implemented"',
        )
        invalid.write_text(content, encoding="utf-8")
        status, stdout, stderr = self.run_cli(["portfolio", str(invalid)])
        self.assertEqual(status, 2)
        self.assertEqual(stdout, "")
        self.assertIn("non supportée", stderr)

    def test_streaming_flags_and_no_fills(self) -> None:
        equity = self.directory / "equity.csv"
        trades = self.directory / "trades.csv"
        status, stdout, stderr = self.run_cli(
            [
                "portfolio",
                str(self.manifest),
                "--json",
                "--equity-csv",
                str(equity),
                "--trades-csv",
                str(trades),
                "--no-fills",
            ]
        )
        self.assertEqual(status, 0, stderr)
        payload = json.loads(stdout)
        self.assertEqual(payload["fills"], [])
        self.assertGreater(payload["performance"]["fills_count"], 0)
        self.assertEqual(payload["benchmark"]["mode"], "equal_weight")
        self.assertIn("calmar", payload["performance"])
        self.assertIn("annualized_turnover", payload["performance"])
        self.assertIn("correlation_matrix", payload)
        with equity.open(newline="", encoding="utf-8") as handle:
            equity_rows = list(csv.DictReader(handle))
        with trades.open(newline="", encoding="utf-8") as handle:
            trade_rows = list(csv.DictReader(handle))
        self.assertEqual(len(equity_rows), payload["period"]["bars"])
        self.assertEqual(len(trade_rows), payload["performance"]["fills_count"])
        self.assertNotEqual(equity_rows[-1]["benchmark_nav"], "")

    def test_summary_includes_lot3_metrics_and_export_paths(self) -> None:
        equity = self.directory / "summary-equity.csv"
        trades = self.directory / "summary-trades.csv"
        status, stdout, stderr = self.run_cli(
            [
                "portfolio",
                str(self.manifest),
                "--equity-csv",
                str(equity),
                "--trades-csv",
                str(trades),
            ]
        )
        self.assertEqual(status, 0, stderr)
        for expected in (
            "Calmar",
            "Profit Factor",
            "Win Rate (sorties)",
            "Max Pertes Consécutives",
            "Turnover annualisé",
            "Benchmark (equal_weight)",
            "Tracking error",
            "Information ratio",
            "Beta",
            "Contribution",
            "Matrice de corrélation",
            str(equity),
            str(trades),
        ):
            self.assertIn(expected, stdout)

    def test_advanced_strategy_end_to_end_with_benchmark(self) -> None:
        copytree(self.manifest.parent / "data", self.directory / "data")
        manifest = self.directory / "momentum.toml"
        content = self.manifest.read_text(encoding="utf-8").replace(
            'name = "equal_weight"',
            'name = "cross_sectional_momentum"',
        ).replace(
            "active_only = false",
            "lookback = 1\ntop_k = 2\npositive_only = true",
        )
        manifest.write_text(content, encoding="utf-8")
        status, stdout, stderr = self.run_cli(
            ["portfolio", str(manifest), "--json", "--no-fills"]
        )
        self.assertEqual(status, 0, stderr)
        payload = json.loads(stdout)
        self.assertEqual(
            payload["config"]["strategy"]["name"],
            "cross_sectional_momentum",
        )
        self.assertEqual(payload["benchmark"]["mode"], "equal_weight")
        self.assertGreater(payload["performance"]["fills_count"], 0)
        self.assertEqual(payload["fills"], [])


if __name__ == "__main__":
    unittest.main()
