from __future__ import annotations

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


if __name__ == "__main__":
    unittest.main()
