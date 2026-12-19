from __future__ import annotations

import tempfile
import textwrap
import unittest
from contextlib import chdir
from pathlib import Path

from market_analysis.data import DataValidationError, iter_asset_slices
from market_analysis.universe import load_universe


class UniverseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.data_directory = self.root / "data"
        self.data_directory.mkdir()
        self.other_cwd = self.root / "other_cwd"
        self.other_cwd.mkdir()
        for name in ("asset_a.csv", "asset_b.csv", "bench.csv"):
            self.write_price_file(self.data_directory / name)
        self.manifest_path = self.root / "portfolio.toml"

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def write_price_file(self, path: Path) -> None:
        path.write_text(
            "timestamp,open,high,low,close,volume\n"
            "2024-01-01T00:00:00Z,100,101,99,100.5,1000\n",
            encoding="utf-8",
        )

    def manifest(
        self,
        portfolio: str = "",
        execution: str = "",
        risk: str = "",
        strategy: str = "",
        asset: str = "",
        benchmark: str = "",
    ) -> str:
        parts = ["[portfolio]\nbase_currency = \"USD\"\n", portfolio]
        if execution:
            parts.extend(["\n[execution]\n", execution])
        if risk:
            parts.extend(["\n[risk]\n", risk])
        if strategy:
            parts.extend(["\n[strategy]\n", strategy])
        parts.extend(
            [
                "\n[[assets]]\n",
                "symbol = \"ASSET_A\"\n",
                "path = \"data/asset_a.csv\"\n",
                asset,
            ]
        )
        if benchmark:
            parts.extend(["\n[benchmark]\n", benchmark])
        return "".join(parts)

    def write_manifest(self, content: str) -> None:
        self.manifest_path.write_text(
            textwrap.dedent(content).lstrip(),
            encoding="utf-8",
        )

    def assert_invalid(self, content: str, *expected: str) -> None:
        self.write_manifest(content)
        with self.assertRaises(DataValidationError) as context:
            load_universe(self.manifest_path)
        message = str(context.exception)
        for part in expected:
            self.assertIn(part, message)

    def test_loads_full_manifest_from_a_different_cwd(self) -> None:
        content = self.manifest(
            portfolio=(
                "initial_cash = 50000.0\n"
                "periods_per_year = 365\n"
                "risk_free_rate = 0.01\n"
                "calendar_mode = \"intersection\"\n"
                "allow_short = true\n"
                "allow_fractional = false\n"
                "missing_order_policy = \"drop\"\n"
                "close_on_end = true\n"
            ).replace('base_currency = "USD"', 'base_currency = "usd"'),
            execution=(
                "default_fee_bps = 7.0\n"
                "default_slippage_bps = 2.0\n"
                "cash_buffer = 0.05\n"
            ),
            risk=(
                "max_weight = 0.5\n"
                "rebalance_schedule = \"weekly\"\n"
                "rebalance_threshold = 0.1\n"
            ),
            strategy=(
                "name = \"inverse_volatility\"\n"
                "lookback = 20\n"
                "thresholds = { low = 0.1, high = 0.5 }\n"
            ),
            asset=(
                "currency = \"usd\"\n"
                "fee_bps = 3.0\n"
                "slippage_bps = 0.5\n"
                "\n[[assets]]\n"
                "symbol = \" asset_b \"\n"
                "path = \"data/asset_b.csv\"\n"
            ),
            benchmark=(
                "mode = \"asset\"\n"
                "symbol = \"bench\"\n"
                "path = \"data/bench.csv\"\n"
                "currency = \"usd\"\n"
            ),
        ).replace('base_currency = "USD"', 'base_currency = "usd"')
        self.write_manifest(content)
        with chdir(self.other_cwd):
            universe = load_universe(self.manifest_path)

        self.assertEqual(universe.portfolio.base_currency, "USD")
        self.assertEqual(universe.portfolio.initial_cash, 50_000.0)
        self.assertEqual(universe.portfolio.periods_per_year, 365)
        self.assertEqual(universe.portfolio.calendar_mode, "intersection")
        self.assertTrue(universe.portfolio.allow_short)
        self.assertFalse(universe.portfolio.allow_fractional)
        self.assertEqual(universe.portfolio.missing_order_policy, "drop")
        self.assertTrue(universe.portfolio.close_on_end)
        self.assertEqual(universe.execution.default_fee_bps, 7.0)
        self.assertEqual(universe.execution.default_slippage_bps, 2.0)
        self.assertEqual(universe.execution.cash_buffer, 0.05)
        self.assertEqual(universe.risk.max_weight, 0.5)
        self.assertEqual(universe.risk.rebalance_schedule, "weekly")
        self.assertEqual(universe.risk.rebalance_threshold, 0.1)

        self.assertEqual(len(universe.assets), 2)
        first, second = universe.assets
        self.assertEqual(first.symbol, "ASSET_A")
        self.assertEqual(second.symbol, "ASSET_B")
        self.assertEqual(first.path, (self.data_directory / "asset_a.csv").resolve())
        self.assertEqual(second.path, (self.data_directory / "asset_b.csv").resolve())
        self.assertEqual(second.currency, "USD")
        self.assertEqual(universe.effective_fee_bps(first), 3.0)
        self.assertEqual(universe.effective_slippage_bps(first), 0.5)
        self.assertEqual(universe.effective_fee_bps(second), 7.0)
        self.assertEqual(universe.effective_slippage_bps(second), 2.0)

        self.assertIsNotNone(universe.strategy)
        self.assertEqual(universe.strategy.name, "inverse_volatility")
        self.assertEqual(universe.strategy.params["lookback"], 20)
        self.assertEqual(
            universe.strategy.params["thresholds"],
            {"low": 0.1, "high": 0.5},
        )
        self.assertEqual(universe.benchmark.mode, "asset")
        self.assertEqual(universe.benchmark.symbol, "BENCH")
        self.assertEqual(
            universe.benchmark.path,
            (self.data_directory / "bench.csv").resolve(),
        )
        self.assertEqual(universe.benchmark.currency, "USD")

    def test_minimal_manifest_uses_existing_defaults(self) -> None:
        self.write_manifest(self.manifest())
        universe = load_universe(self.manifest_path)
        self.assertEqual(universe.portfolio.base_currency, "USD")
        self.assertEqual(universe.portfolio.initial_cash, 100_000.0)
        self.assertEqual(universe.portfolio.periods_per_year, 252)
        self.assertEqual(universe.portfolio.risk_free_rate, 0.0)
        self.assertEqual(universe.portfolio.calendar_mode, "union")
        self.assertFalse(universe.portfolio.allow_short)
        self.assertTrue(universe.portfolio.allow_fractional)
        self.assertEqual(universe.portfolio.missing_order_policy, "carry")
        self.assertFalse(universe.portfolio.close_on_end)
        self.assertEqual(universe.execution.default_fee_bps, 5.0)
        self.assertEqual(universe.execution.default_slippage_bps, 1.0)
        self.assertEqual(universe.execution.cash_buffer, 0.01)
        self.assertEqual(universe.risk.max_weight, 0.40)
        self.assertEqual(universe.risk.rebalance_schedule, "monthly")
        self.assertEqual(universe.risk.rebalance_threshold, 0.02)
        self.assertIsNone(universe.strategy)
        self.assertEqual(universe.benchmark.mode, "none")
        self.assertIsNone(universe.benchmark.symbol)
        self.assertIsNone(universe.benchmark.path)
        self.assertIsNone(universe.benchmark.currency)
        asset = universe.assets[0]
        self.assertEqual(asset.currency, "USD")
        self.assertIsNone(asset.fee_bps)
        self.assertIsNone(asset.slippage_bps)
        self.assertEqual(universe.effective_fee_bps(asset), 5.0)
        self.assertEqual(universe.effective_slippage_bps(asset), 1.0)

    def test_equal_weight_benchmark_and_custom_strategy_are_supported(self) -> None:
        self.write_manifest(
            self.manifest(
                strategy="name = \"custom\"\ncustom_param = [1, 2, 3]\n",
                benchmark="mode = \"equal_weight\"\n",
            )
        )
        universe = load_universe(self.manifest_path)
        self.assertEqual(universe.benchmark.mode, "equal_weight")
        self.assertEqual(universe.strategy.name, "custom")
        self.assertEqual(universe.strategy.params, {"custom_param": [1, 2, 3]})

    def test_repository_example_loads_and_streams_expected_calendars(self) -> None:
        repository_root = Path(__file__).resolve().parents[1]
        universe = load_universe(repository_root / "examples" / "portfolio.toml")
        self.assertEqual(len(universe.assets), 3)
        union = list(iter_asset_slices(universe.assets, "union"))
        intersection = list(iter_asset_slices(universe.assets, "intersection"))
        self.assertEqual([market_slice.timestamp.day for market_slice in union], [1, 2, 3, 4, 5])
        self.assertEqual([market_slice.timestamp.day for market_slice in intersection], [4])
        self.assertEqual(universe.benchmark.mode, "equal_weight")

    def test_rejects_duplicate_symbols_case_insensitively(self) -> None:
        content = self.manifest().replace('symbol = "ASSET_A"', 'symbol = "spy"')
        content += (
            "\n[[assets]]\n"
            "symbol = \" SPY \"\n"
            "path = \"data/asset_b.csv\"\n"
        )
        self.assert_invalid(content, "[[assets]]", "symbol", "SPY", "dupliqué")

    def test_rejects_heterogeneous_asset_and_benchmark_currencies(self) -> None:
        self.assert_invalid(
            self.manifest(asset="currency = \"EUR\"\n"),
            "[[assets]]",
            "ASSET_A",
            "currency",
            "devise unique",
        )
        self.assert_invalid(
            self.manifest(
                benchmark=(
                    "mode = \"asset\"\n"
                    "symbol = \"BENCH\"\n"
                    "path = \"data/bench.csv\"\n"
                    "currency = \"EUR\"\n"
                )
            ),
            "[benchmark]",
            "BENCH",
            "currency",
            "devise unique",
        )

    def test_rejects_missing_or_empty_assets(self) -> None:
        self.assert_invalid("[portfolio]\nbase_currency = \"USD\"\n", "[[assets]]", "non vide")
        self.assert_invalid("assets = []\n", "[[assets]]", "non vide")

    def test_rejects_invalid_initial_cash_and_non_finite_numbers(self) -> None:
        for value in ("0.0", "-1.0", "nan", "inf", "-inf", "true"):
            with self.subTest(value=value):
                self.assert_invalid(
                    self.manifest(portfolio=f"initial_cash = {value}\n"),
                    "[portfolio]",
                    "initial_cash",
                )
        cases = (
            (self.manifest(portfolio="risk_free_rate = nan\n"), "risk_free_rate"),
            (self.manifest(execution="default_slippage_bps = inf\n"), "default_slippage_bps"),
            (self.manifest(risk="max_weight = nan\n"), "max_weight"),
            (self.manifest(asset="fee_bps = inf\n"), "fee_bps"),
        )
        for content, key in cases:
            with self.subTest(key=key):
                self.assert_invalid(content, key, "fini")

    def test_rejects_booleans_and_non_strict_numeric_types(self) -> None:
        cases = (
            (self.manifest(portfolio="initial_cash = true\n"), "initial_cash"),
            (self.manifest(portfolio="periods_per_year = true\n"), "periods_per_year"),
            (self.manifest(portfolio="periods_per_year = 252.0\n"), "periods_per_year"),
            (self.manifest(execution="default_fee_bps = false\n"), "default_fee_bps"),
            (self.manifest(risk="max_weight = false\n"), "max_weight"),
            (self.manifest(asset="fee_bps = true\n"), "fee_bps"),
            (self.manifest(asset="slippage_bps = false\n"), "slippage_bps"),
        )
        for content, key in cases:
            with self.subTest(key=key):
                self.assert_invalid(content, key)

    def test_rejects_negative_fees_and_slippage(self) -> None:
        cases = (
            (self.manifest(execution="default_fee_bps = -0.1\n"), "default_fee_bps"),
            (self.manifest(execution="default_slippage_bps = -1.0\n"), "default_slippage_bps"),
            (self.manifest(asset="fee_bps = -2.0\n"), "fee_bps"),
            (self.manifest(asset="slippage_bps = -3.0\n"), "slippage_bps"),
        )
        for content, key in cases:
            with self.subTest(key=key):
                self.assert_invalid(content, key, "positif ou nul")

    def test_rejects_out_of_range_buffers_thresholds_and_weights(self) -> None:
        cases = (
            (self.manifest(execution="cash_buffer = -0.01\n"), "cash_buffer"),
            (self.manifest(execution="cash_buffer = 1.0\n"), "cash_buffer"),
            (self.manifest(risk="rebalance_threshold = -0.01\n"), "rebalance_threshold"),
            (self.manifest(risk="rebalance_threshold = 1.0\n"), "rebalance_threshold"),
            (self.manifest(risk="max_weight = 0.0\n"), "max_weight"),
            (self.manifest(risk="max_weight = 1.01\n"), "max_weight"),
        )
        for content, key in cases:
            with self.subTest(key=key):
                self.assert_invalid(content, key)

    def test_rejects_invalid_enums(self) -> None:
        cases = (
            (self.manifest(portfolio="calendar_mode = \"daily\"\n"), "calendar_mode"),
            (self.manifest(portfolio="missing_order_policy = \"ignore\"\n"), "missing_order_policy"),
            (self.manifest(risk="rebalance_schedule = \"daily\"\n"), "rebalance_schedule"),
            (self.manifest(benchmark="mode = \"single\"\n"), "mode"),
        )
        for content, key in cases:
            with self.subTest(key=key):
                self.assert_invalid(content, key, "valeur invalide")

    def test_rejects_unknown_root_sections_and_section_keys(self) -> None:
        cases = (
            (self.manifest() + "\n[unknown]\nvalue = 1\n", "unknown"),
            (self.manifest(portfolio="unknown = 1\n"), "unknown"),
            (self.manifest(execution="unknown = 1\n"), "unknown"),
            (self.manifest(risk="unknown = 1\n"), "unknown"),
            (self.manifest(asset="unknown = 1\n"), "unknown"),
            (self.manifest(benchmark="mode = \"none\"\nunknown = 1\n"), "unknown"),
        )
        for content, key in cases:
            with self.subTest(key=key):
                self.assert_invalid(content, key, "inconnue")

    def test_rejects_invalid_boolean_and_string_types(self) -> None:
        cases = (
            (self.manifest(portfolio="allow_short = 1\n"), "allow_short"),
            (self.manifest(portfolio="allow_fractional = \"yes\"\n"), "allow_fractional"),
            (self.manifest(portfolio="close_on_end = 0\n"), "close_on_end"),
            (self.manifest().replace('base_currency = "USD"', 'base_currency = " "'), "base_currency"),
        )
        for content, key in cases:
            with self.subTest(key=key):
                self.assert_invalid(content, key)

    def test_rejects_malformed_toml_and_invalid_utf8(self) -> None:
        self.assert_invalid("[portfolio\n", "TOML malformé")
        self.manifest_path.write_bytes(b"\xff\xfe\x00")
        with self.assertRaises(DataValidationError) as context:
            load_universe(self.manifest_path)
        self.assertIn("UTF-8", str(context.exception))

    def test_rejects_missing_manifest(self) -> None:
        with self.assertRaises(DataValidationError) as context:
            load_universe(self.root / "missing.toml")
        self.assertIn("lecture impossible", str(context.exception))

    def test_rejects_missing_or_non_file_csv_paths(self) -> None:
        self.assert_invalid(
            self.manifest().replace('path = "data/asset_a.csv"', 'path = "data/missing.csv"'),
            "path",
            "inexistant",
        )
        self.assert_invalid(
            self.manifest().replace('path = "data/asset_a.csv"', 'path = "data"'),
            "path",
            "fichier régulier",
        )

    def test_rejects_missing_asset_symbol_and_path(self) -> None:
        missing_symbol = self.manifest().replace('symbol = "ASSET_A"\n', "")
        self.assert_invalid(missing_symbol, "[[assets]]", "symbol", "obligatoire")
        missing_path = self.manifest().replace('path = "data/asset_a.csv"\n', "")
        self.assert_invalid(missing_path, "[[assets]]", "ASSET_A", "path", "obligatoire")

    def test_rejects_invalid_benchmark_shape(self) -> None:
        cases = (
            ("mode = \"asset\"\npath = \"data/bench.csv\"\n", "symbol"),
            ("mode = \"asset\"\nsymbol = \"BENCH\"\n", "path"),
            ("mode = \"none\"\nsymbol = \"BENCH\"\n", "symbol"),
            ("mode = \"equal_weight\"\npath = \"data/bench.csv\"\n", "path"),
            ("mode = \"none\"\ncurrency = \"USD\"\n", "currency"),
        )
        for benchmark, key in cases:
            with self.subTest(key=key):
                self.assert_invalid(self.manifest(benchmark=benchmark), "[benchmark]", key)

    def test_rejects_missing_or_empty_strategy_name(self) -> None:
        self.assert_invalid(self.manifest(strategy="lookback = 20\n"), "[strategy]", "name")
        self.assert_invalid(self.manifest(strategy="name = \" \"\n"), "[strategy]", "name")

    def test_rejects_non_finite_strategy_params(self) -> None:
        self.assert_invalid(
            self.manifest(strategy="name = \"custom\"\nnested = { value = nan }\n"),
            "[strategy]",
            "nested.value",
            "NaN",
        )


if __name__ == "__main__":
    unittest.main()
