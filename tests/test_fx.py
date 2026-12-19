from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

from lot4_utils import (
    NoTradesStrategy,
    SequenceStrategy,
    day_slice,
    make_universe,
    write_price_csv,
)
from market_analysis.data import DataValidationError
from market_analysis.fx import FxConverter, fx_resolution
from market_analysis.models import AssetSpec, FxPairSpec
from market_analysis.portfolio import run_portfolio
from market_analysis.universe import BenchmarkSettings, load_universe


class FxConverterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_direct_conversion_uses_open_then_last_close_and_parity(self) -> None:
        path = self.root / "eurusd.csv"
        write_price_csv(path, [(1, 1.10, 1.20), (3, 1.30, 1.40)])
        pair = FxPairSpec(" eur ", " usd ", path)
        self.assertEqual((pair.base, pair.quote), ("EUR", "USD"))
        with FxConverter("USD", [pair]) as converter:
            self.assertIsNone(converter.execution_rate("EUR", day_slice(0, {}).timestamp))
            self.assertIsNone(converter.mark_rate("EUR"))
            converter.advance_to(day_slice(1, {}).timestamp)
            self.assertAlmostEqual(converter.execution_rate("EUR", day_slice(1, {}).timestamp), 1.10)
            self.assertAlmostEqual(converter.mark_rate("EUR"), 1.20)
            converter.advance_to(day_slice(2, {}).timestamp)
            self.assertAlmostEqual(converter.execution_rate("EUR", day_slice(2, {}).timestamp), 1.20)
            converter.advance_to(day_slice(3, {}).timestamp)
            self.assertAlmostEqual(converter.execution_rate("EUR", day_slice(3, {}).timestamp), 1.30)
            self.assertAlmostEqual(converter.mark_rate("EUR"), 1.40)
            self.assertEqual(converter.execution_rate("USD", day_slice(3, {}).timestamp), 1.0)
            self.assertEqual(converter.mark_rate("USD"), 1.0)

    def test_execution_age_is_inclusive_and_recovers_on_a_new_quote(self) -> None:
        path = self.root / "eurusd.csv"
        write_price_csv(path, [(1, 1.10, 1.20), (8, 1.30, 1.40)])
        with FxConverter("USD", [FxPairSpec("EUR", "USD", path)], max_age_days=2) as converter:
            converter.advance_to(day_slice(3, {}).timestamp)
            self.assertEqual(converter.execution_rate("EUR", day_slice(3, {}).timestamp), 1.20)
            converter.advance_to(day_slice(4, {}).timestamp)
            self.assertIsNone(converter.execution_rate("EUR", day_slice(4, {}).timestamp))
            self.assertEqual(converter.mark_rate("EUR"), 1.20)
            self.assertTrue(converter.mark_is_stale("EUR"))
            converter.advance_to(day_slice(8, {}).timestamp)
            self.assertEqual(converter.execution_rate("EUR", day_slice(8, {}).timestamp), 1.30)
            self.assertIsNone(converter.execution_rate("EUR", day_slice(7, {}).timestamp))
            self.assertFalse(converter.mark_is_stale("EUR"))

    def test_close_closes_handles_even_with_an_external_stack(self) -> None:
        path = self.root / "eurusd.csv"
        write_price_csv(path, [(1, 1.10, 1.20)])
        handles = []
        real_open = Path.open

        def tracking_open(path_instance, *args, **kwargs):
            handle = real_open(path_instance, *args, **kwargs)
            handles.append(handle)
            return handle

        with mock.patch.object(Path, "open", tracking_open):
            stack = ExitStack()
            converter = FxConverter(
                "USD",
                [FxPairSpec("EUR", "USD", path)],
                stack,
            )
            converter.close()
            self.assertTrue(handles)
            self.assertTrue(all(handle.closed for handle in handles))
            stack.close()

    def test_inverse_conversion_uses_reciprocal(self) -> None:
        path = self.root / "usdeur.csv"
        write_price_csv(path, [(1, 0.90, 0.80)])
        with FxConverter("USD", [FxPairSpec("USD", "EUR", path)]) as converter:
            converter.advance_to(day_slice(1, {}).timestamp)
            self.assertAlmostEqual(
                converter.execution_rate("EUR", day_slice(1, {}).timestamp),
                1.0 / 0.90,
            )
            self.assertAlmostEqual(converter.mark_rate("EUR"), 1.0 / 0.80)

    def test_duplicate_inverse_and_unrelated_pairs_are_rejected(self) -> None:
        pair = FxPairSpec("EUR", "USD", self.root / "fx.csv")
        inverse = FxPairSpec("USD", "EUR", self.root / "fx.csv")
        for pairs in ([pair, pair], [pair, inverse]):
            with self.subTest(pairs=pairs), self.assertRaisesRegex(DataValidationError, "dupliquée|redondante"):
                fx_resolution("USD", pairs)
        with self.assertRaisesRegex(DataValidationError, "triangulation|sans lien"):
            fx_resolution(
                "USD",
                [FxPairSpec("EUR", "GBP", self.root / "fx.csv")],
            )
        with self.assertRaises(ValueError):
            FxPairSpec("EUR", "EUR", self.root / "fx.csv")


class FxPortfolioTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_multi_currency_end_to_end_matches_manual_accounting(self) -> None:
        path = self.root / "eurusd.csv"
        write_price_csv(path, [(1, 1.10, 1.20), (3, 1.40, 1.50)])
        universe = make_universe(
            currencies={"A": "EUR"},
            fx_fee_bps=10.0,
            fx_rates=(FxPairSpec("EUR", "USD", path),),
        )
        result = run_portfolio(
            universe,
            strategy=SequenceStrategy({"A": 1.0}, None, None),
            slices=[
                day_slice(1, {"A": 100.0}),
                day_slice(2, {"A": 100.0}),
                day_slice(3, {"A": 120.0}),
            ],
        )
        fill = result.fills[0]
        expected_quantity = 1_000.0 / (120.0 * 1.001)
        self.assertEqual(fill.timestamp.day, 2)
        self.assertAlmostEqual(fill.market_price, 120.0)
        self.assertAlmostEqual(fill.quantity, expected_quantity)
        self.assertAlmostEqual(fill.fee, expected_quantity * 120.0 * 0.001)
        self.assertAlmostEqual(result.total_fx_fees, fill.fee)
        self.assertAlmostEqual(result.total_fees, fill.fee)
        position = result.final_positions[0]
        self.assertEqual(position.currency, "EUR")
        self.assertAlmostEqual(position.last_close_local, 120.0)
        self.assertAlmostEqual(position.last_fx_rate, 1.50)
        self.assertAlmostEqual(position.mark_price, 180.0)
        expected_nav = expected_quantity * 180.0
        self.assertAlmostEqual(result.final_nav, expected_nav)
        self.assertAlmostEqual(
            result.final_cash + sum(item.market_value for item in result.final_positions),
            result.final_nav,
            delta=1e-6,
        )
        self.assertAlmostEqual(
            result.final_nav - result.initial_cash,
            sum(
                asset.realized_pnl + asset.unrealized_pnl - asset.borrow_fees
                for asset in result.assets
            )
            - result.total_margin_interest,
            delta=1e-6,
        )
        json.dumps(result.to_dict(), allow_nan=False)

    def test_missing_initial_rate_carry_vs_drop_never_invents_parity(self) -> None:
        path = self.root / "eurusd.csv"
        write_price_csv(path, [(3, 1.20, 1.20)])
        slices = [
            day_slice(1, {"A": 100.0}),
            day_slice(2, {"A": 100.0}),
            day_slice(3, {"A": 100.0}),
        ]
        carry = run_portfolio(
            make_universe(
                currencies={"A": "EUR"},
                fx_rates=(FxPairSpec("EUR", "USD", path),),
                missing_policy="carry",
            ),
            strategy=SequenceStrategy({"A": 1.0}, None, None),
            slices=slices,
        )
        self.assertEqual(len(carry.fills), 1)
        self.assertEqual(carry.fills[0].timestamp.day, 3)
        self.assertAlmostEqual(carry.fills[0].market_price, 120.0)

        drop = run_portfolio(
            make_universe(
                currencies={"A": "EUR"},
                fx_rates=(FxPairSpec("EUR", "USD", path),),
                missing_policy="drop",
            ),
            strategy=SequenceStrategy({"A": 1.0}, None, None),
            slices=slices,
        )
        self.assertEqual(drop.fills, ())
        self.assertEqual(drop.final_nav, drop.initial_cash)

    def test_stale_rate_uses_the_existing_carry_or_drop_policy(self) -> None:
        path = self.root / "eurusd.csv"
        write_price_csv(path, [(1, 1.10, 1.20), (8, 1.30, 1.40)])
        for policy in ("carry", "drop"):
            with self.subTest(policy=policy):
                result = run_portfolio(
                    make_universe(
                        currencies={"A": "EUR"},
                        fx_rates=(FxPairSpec("EUR", "USD", path),),
                        missing_policy=policy,
                    ),
                    strategy=SequenceStrategy({"A": 1.0}, None, None),
                    slices=[day_slice(day, {"A": 100.0}) for day in (1, 7, 8)],
                )
                if policy == "carry":
                    self.assertEqual(len(result.fills), 1)
                    self.assertEqual(result.fills[0].timestamp.day, 8)
                    self.assertAlmostEqual(result.fills[0].market_price, 130.0)
                else:
                    self.assertEqual(result.fills, ())

    def test_stale_mark_warns_and_cannot_be_used_to_close(self) -> None:
        path = self.root / "eurusd.csv"
        write_price_csv(path, [(1, 1.0, 1.2)])
        slices = [day_slice(day, {"A": 100.0}) for day in (1, 2, 8, 9)]
        for close_on_end in (False, True):
            with self.subTest(close_on_end=close_on_end), self.assertWarnsRegex(
                RuntimeWarning, "valorisation indicative"
            ):
                universe = make_universe(
                    currencies={"A": "EUR"},
                    fx_rates=(FxPairSpec("EUR", "USD", path),),
                    close_on_end=close_on_end,
                )
                if close_on_end:
                    with self.assertRaisesRegex(DataValidationError, "Clôture de A impossible"):
                        run_portfolio(universe, SequenceStrategy({"A": 1.0}), slices)
                else:
                    result = run_portfolio(universe, SequenceStrategy({"A": 1.0}), slices)
                    self.assertEqual(len(result.fills), 1)
                    self.assertAlmostEqual(result.final_nav, 1000.0)

    def test_standalone_benchmark_uses_fx_at_its_own_open(self) -> None:
        fx_path = self.root / "eurusd.csv"
        write_price_csv(fx_path, [(1, 1.0, 1.0), (3, 1.5, 1.5), (4, 2.0, 2.0)])
        bench_path = self.root / "bench.csv"
        write_price_csv(bench_path, [(3, 100.0, 100.0)])
        universe = make_universe(
            benchmark=BenchmarkSettings("asset", "BENCH", bench_path, "EUR"),
            fx_rates=(FxPairSpec("EUR", "USD", fx_path),),
        )
        result = run_portfolio(
            universe, NoTradesStrategy(),
            [day_slice(day, {"A": 100.0}) for day in (1, 4)],
        )
        assert result.benchmark is not None
        self.assertAlmostEqual(result.benchmark.final_nav, 1000.0 * 2.0 / 1.5)

    def test_standalone_benchmark_cannot_close_using_stale_fx(self) -> None:
        fx_path = self.root / "eurusd.csv"
        write_price_csv(fx_path, [(1, 1.0, 1.0)])
        bench_path = self.root / "bench.csv"
        write_price_csv(bench_path, [(1, 100.0, 100.0), (9, 100.0, 100.0)])
        universe = make_universe(
            benchmark=BenchmarkSettings("asset", "BENCH", bench_path, "EUR"),
            fx_rates=(FxPairSpec("EUR", "USD", fx_path),),
            close_on_end=True,
        )
        with self.assertWarns(RuntimeWarning), self.assertRaisesRegex(
            DataValidationError, "Clôture du benchmark BENCH impossible"
        ):
            run_portfolio(
                universe, NoTradesStrategy(),
                [day_slice(day, {"A": 100.0}) for day in (1, 9)],
            )

    def test_foreign_benchmarks_use_the_same_fx_converter(self) -> None:
        fx_path = self.root / "eurusd.csv"
        write_price_csv(fx_path, [(1, 1.20, 1.30), (2, 1.35, 1.40)])
        bench_path = self.root / "bench.csv"
        write_price_csv(bench_path, [(1, 100.0, 110.0), (2, 110.0, 120.0)])
        slices = [
            day_slice(1, {"A": (100.0, 110.0)}),
            day_slice(2, {"A": (110.0, 120.0)}),
        ]
        for mode in ("equal_weight", "asset"):
            with self.subTest(mode=mode):
                benchmark = (
                    BenchmarkSettings(mode="equal_weight")
                    if mode == "equal_weight"
                    else BenchmarkSettings("asset", "BENCH", bench_path, "EUR")
                )
                universe = make_universe(
                    currencies={"A": "EUR"} if mode == "equal_weight" else {},
                    benchmark=benchmark,
                    fx_rates=(FxPairSpec("EUR", "USD", fx_path),),
                )
                result = run_portfolio(
                    universe,
                    strategy=NoTradesStrategy(),
                    slices=slices,
                )
                report = result.benchmark
                self.assertIsNotNone(report)
                assert report is not None
                expected_quantity = 1_000.0 / (100.0 * 1.20)
                self.assertAlmostEqual(
                    report.final_nav,
                    expected_quantity * 120.0 * 1.40,
                    delta=1e-6,
                )


class FxUniverseTests(unittest.TestCase):
    def test_manifest_accepts_foreign_assets_and_benchmark_with_pair(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("asset.csv", "bench.csv", "fx.csv"):
                write_price_csv(root / name, [(1, 100.0, 100.0)])
            manifest = root / "portfolio.toml"
            manifest.write_text(
                """[portfolio]
base_currency = "USD"
allow_short = true
borrow_rate_annual = 0.05
margin_rate_annual = 0.02

[execution]
fx_fee_bps = 2.0
fx_max_age_days = 0

[risk]
max_gross_exposure = 1.5
max_net_exposure = 0.8

[[assets]]
symbol = "A"
path = "asset.csv"
currency = "EUR"

[benchmark]
mode = "asset"
symbol = "BENCH"
path = "bench.csv"
currency = "EUR"

[[fx_rates]]
base = "EUR"
quote = "USD"
path = "fx.csv"

[walk_forward]
train_bars = 2
test_bars = 2
objective = "total_return"

[walk_forward.param_grid]
lookback = [1, 2]
""",
                encoding="utf-8",
            )
            universe = load_universe(manifest)
            self.assertEqual(universe.assets[0].currency, "EUR")
            self.assertEqual(universe.benchmark.currency, "EUR")
            self.assertEqual(universe.fx_rates[0].base, "EUR")
            self.assertEqual(universe.execution.fx_fee_bps, 2.0)
            self.assertEqual(universe.execution.fx_max_age_days, 0)
            self.assertEqual(universe.portfolio.borrow_rate_annual, 0.05)
            self.assertEqual(universe.portfolio.margin_rate_annual, 0.02)
            self.assertEqual(universe.risk.max_gross_exposure, 1.5)
            self.assertEqual(universe.risk.max_net_exposure, 0.8)
            self.assertIsNotNone(universe.walk_forward)
            assert universe.walk_forward is not None
            self.assertEqual(universe.walk_forward.step_bars, 2)
            self.assertEqual(universe.walk_forward.param_grid, {"lookback": [1, 2]})

    def test_long_only_gross_above_one_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_price_csv(root / "asset.csv", [(1, 100.0, 100.0)])
            manifest = root / "portfolio.toml"
            manifest.write_text(
                """[portfolio]
base_currency = "USD"
allow_short = false

[risk]
max_gross_exposure = 1.2

[[assets]]
symbol = "A"
path = "asset.csv"
""",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(DataValidationError, "max_gross_exposure"):
                load_universe(manifest)


if __name__ == "__main__":
    unittest.main()
