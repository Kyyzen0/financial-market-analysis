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


class WalkForwardCLITests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.examples = Path(__file__).resolve().parents[1] / "examples"
        self.manifest = self.examples / "walkforward.toml"

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def run_cli(self, arguments: list[str]) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = main(arguments)
        return status, stdout.getvalue(), stderr.getvalue()

    def test_summary_contains_folds_and_aggregate(self) -> None:
        status, stdout, stderr = self.run_cli(
            ["walk-forward", str(self.manifest)]
        )
        self.assertEqual(status, 0, stderr)
        for expected in (
            "Walk-forward rolling",
            "Train : 4",
            "Test : 3",
            "Step : 3",
            "Objectif : total_return",
            "Plis",
            "Agrégat OOS",
            "close_on_end=True",
        ):
            self.assertIn(expected, stdout)

    def test_json_output_and_oos_equity(self) -> None:
        report = self.root / "walkforward.json"
        equity = self.root / "oos.csv"
        status, stdout, stderr = self.run_cli(
            [
                "walk-forward",
                str(self.manifest),
                "--json",
                "--output",
                str(report),
                "--equity-csv",
                str(equity),
            ]
        )
        self.assertEqual(status, 0, stderr)
        payload = json.loads(stdout)
        self.assertEqual(payload["config"]["test_bars"], 3)
        self.assertEqual(len(payload["folds"]), 2)
        self.assertTrue(payload["oos"]["aggregated"])
        self.assertEqual(json.loads(report.read_text(encoding="utf-8")), payload)
        with equity.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
        self.assertEqual(len(rows), payload["oos"]["bar_count"])
        self.assertEqual(len(reader.fieldnames or []), 16)
        self.assertTrue(any(fold["oos"]["fills_count"] > 0 for fold in payload["folds"]))

    def test_overlap_summary_and_missing_configuration_error(self) -> None:
        copytree(self.examples / "data", self.root / "data")
        overlap = self.root / "overlap.toml"
        overlap.write_text(
            self.manifest.read_text(encoding="utf-8").replace(
                "step_bars = 3",
                "step_bars = 1",
            ),
            encoding="utf-8",
        )
        status, stdout, stderr = self.run_cli(["walk-forward", str(overlap)])
        self.assertEqual(status, 0, stderr)
        self.assertIn("Agrégation OOS omise", stdout)

        status, stdout, stderr = self.run_cli(
            ["walk-forward", str(self.examples / "portfolio.toml")]
        )
        self.assertEqual(status, 2)
        self.assertEqual(stdout, "")
        self.assertIn("walk_forward", stderr)


class FxShortCLITests(unittest.TestCase):
    def test_portfolio_summary_and_json_include_fx_and_short_fields(self) -> None:
        manifest = Path(__file__).resolve().parents[1] / "examples" / "portfolio_fx_short.toml"
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = main(["portfolio", str(manifest)])
        self.assertEqual(status, 0, stderr.getvalue())
        summary = stdout.getvalue()
        for expected in ("Net Exposure", "Borrow Fees", "FX Fees", "Devise", "EUR"):
            self.assertIn(expected, summary)

        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = main(["portfolio", str(manifest), "--json"])
        self.assertEqual(status, 0, stderr.getvalue())
        payload = json.loads(stdout.getvalue())
        performance = payload["performance"]
        self.assertIn("avg_net_exposure", performance)
        self.assertGreater(performance["total_borrow_fees"], 0.0)
        self.assertGreater(performance["total_fx_fees"], 0.0)
        self.assertEqual(payload["assets"][0]["currency"], "EUR")


if __name__ == "__main__":
    unittest.main()
