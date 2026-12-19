from __future__ import annotations

import csv
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from lot4_utils import make_universe, write_price_csv
from market_analysis.data import DataValidationError
from market_analysis.models import AssetSpec
from market_analysis.universe import WalkForwardSettings, load_universe
from market_analysis.walkforward import run_walk_forward


def settings(
    *,
    mode: str = "rolling",
    train_bars: int = 4,
    test_bars: int = 2,
    step_bars: int = 2,
    embargo_bars: int = 0,
    objective: str = "total_return",
    min_fills: int = 1,
    param_grid: dict[str, list[object]] | None = None,
) -> WalkForwardSettings:
    return WalkForwardSettings(
        mode=mode,
        train_bars=train_bars,
        test_bars=test_bars,
        step_bars=step_bars,
        embargo_bars=embargo_bars,
        objective=objective,
        min_fills=min_fills,
        param_grid=(
            {"lookback": [1], "top_k": [1]}
            if param_grid is None
            else param_grid
        ),
    )


class WalkForwardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def universe(
        self,
        config: WalkForwardSettings,
        count: int = 12,
        test_prices: dict[int, tuple[float, float]] | None = None,
    ):
        test_prices = test_prices or {}
        paths = []
        for symbol, start, direction in (("A", 100.0, 1.0), ("B", 200.0, -1.0)):
            path = self.root / f"{symbol.lower()}.csv"
            rows = []
            for index in range(count):
                day = index + 1
                if day in test_prices:
                    open_price, close = test_prices[day]
                else:
                    open_price = start + direction * index
                    close = open_price
                rows.append((day, open_price, close))
            write_price_csv(path, rows)
            paths.append(AssetSpec(symbol, path, "USD"))
        universe = make_universe(
            symbols=("A", "B"),
            strategy_name="cross_sectional_momentum",
            strategy_params={"positive_only": True},
            walk_forward=config,
        )
        return replace(universe, assets=tuple(paths))

    def test_rolling_and_expanding_windows_with_embargo(self) -> None:
        for mode in ("rolling", "expanding"):
            with self.subTest(mode=mode):
                result = run_walk_forward(
                    self.universe(
                        settings(mode=mode, embargo_bars=1),
                    )
                )
                self.assertEqual(len(result.folds), 3)
                self.assertEqual(
                    [fold.test_start.day for fold in result.folds],
                    [6, 8, 10],
                )
                self.assertEqual(
                    [fold.test_end.day for fold in result.folds],
                    [7, 9, 11],
                )
                if mode == "rolling":
                    self.assertEqual(
                        [fold.train_start.day for fold in result.folds],
                        [1, 3, 5],
                    )
                else:
                    self.assertEqual(
                        [fold.train_start.day for fold in result.folds],
                        [1, 1, 1],
                    )
                    self.assertEqual(
                        [fold.train_end.day for fold in result.folds],
                        [4, 6, 8],
                    )

    def test_deterministic_tie_break_and_min_fills(self) -> None:
        universe = self.universe(
            settings(param_grid={"lookback": [1], "top_k": [2, 1]})
        )
        result = run_walk_forward(universe)
        self.assertTrue(result.folds)
        for fold in result.folds:
            self.assertEqual(fold.selected_params, {"lookback": 1, "top_k": 1})
            self.assertIsNotNone(fold.is_score)

        excluded = run_walk_forward(
            self.universe(settings(min_fills=99)),
        )
        self.assertTrue(excluded.folds)
        for fold in excluded.folds:
            self.assertEqual(fold.status, "no_candidate")
            self.assertIsNone(fold.selected_params)
            self.assertEqual(fold.oos_total_return, 0.0)
            self.assertEqual(fold.oos_fills_count, 0)
        self.assertEqual(excluded.oos_final_nav, excluded.oos_initial_cash)
        self.assertEqual(excluded.oos_total_return, 0.0)

    def test_test_prices_do_not_change_training_selection(self) -> None:
        config = settings(
            param_grid={"lookback": [1, 2], "top_k": [1]},
        )
        baseline = run_walk_forward(self.universe(config, count=6))
        modified = run_walk_forward(
            self.universe(
                config,
                count=6,
                test_prices={5: (1_000.0, 1.0), 6: (1.0, 1_000.0)},
            )
        )
        self.assertEqual(len(baseline.folds), 1)
        self.assertEqual(len(modified.folds), 1)
        self.assertEqual(
            baseline.folds[0].selected_params,
            modified.folds[0].selected_params,
        )
        self.assertEqual(baseline.folds[0].is_score, modified.folds[0].is_score)

    def test_disjoint_aggregation_and_streaming_equity(self) -> None:
        output = self.root / "oos.csv"
        result = run_walk_forward(
            self.universe(settings(embargo_bars=1)),
            output_oos_equity_csv=output,
        )
        self.assertTrue(result.oos_aggregated)
        self.assertAlmostEqual(
            result.oos_final_nav,
            result.folds[-1].oos_final_nav,
        )
        self.assertAlmostEqual(
            result.oos_total_return,
            result.oos_final_nav / result.oos_initial_cash - 1.0,
        )
        self.assertEqual(
            result.oos_bar_count,
            sum(fold.oos_bar_count for fold in result.folds),
        )
        self.assertAlmostEqual(
            result.oos_total_fees,
            sum(fold.oos_total_fees for fold in result.folds),
        )
        with output.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
        self.assertEqual(len(rows), result.oos_bar_count)
        self.assertEqual(len(reader.fieldnames or []), 16)
        timestamps = [row["timestamp"] for row in rows]
        self.assertEqual(timestamps, sorted(timestamps))
        self.assertEqual(len(timestamps), len(set(timestamps)))
        self.assertAlmostEqual(float(rows[-1]["nav"]), result.oos_final_nav)
        json.dumps(result.to_dict(), allow_nan=False)

    def test_gapped_windows_omit_only_periodic_risk_ratios(self) -> None:
        output = self.root / "oos.csv"
        universe = load_universe(Path(__file__).parents[1] / "examples/walkforward.toml")
        result = run_walk_forward(
            replace(universe, walk_forward=replace(universe.walk_forward, step_bars=5)),
            output_oos_equity_csv=output,
        )
        self.assertTrue(result.oos_aggregated)
        self.assertEqual(len(result.folds), 2)
        self.assertIsNone(result.oos_sharpe)
        self.assertIsNone(result.oos_sortino)
        self.assertIsNone(result.to_dict()["oos"]["sharpe"])
        self.assertIsNone(result.to_dict()["oos"]["sortino"])
        self.assertIsNotNone(result.oos_cagr)
        self.assertIsNotNone(result.oos_calmar)
        self.assertAlmostEqual(
            result.oos_total_return,
            result.oos_final_nav / result.oos_initial_cash - 1.0,
        )
        self.assertEqual(result.folds[1].oos_initial_cash, result.folds[0].oos_final_nav)
        self.assertTrue(all(fold.oos_sharpe is not None for fold in result.folds))
        with output.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(
            [row["timestamp"][8:10] for row in rows],
            ["05", "06", "07", "10", "11", "12"],
        )
        self.assertEqual(result.oos_bar_count, 6)

    def test_contiguous_windows_and_single_fold_keep_risk_ratios(self) -> None:
        universe = load_universe(Path(__file__).parents[1] / "examples/walkforward.toml")
        for step, fold_count in ((3, 2), (6, 1)):
            with self.subTest(step=step):
                result = run_walk_forward(replace(
                    universe, walk_forward=replace(universe.walk_forward, step_bars=step)
                ))
                self.assertEqual(len(result.folds), fold_count)
                self.assertTrue(result.oos_aggregated)
                self.assertIsNotNone(result.oos_sharpe)
                self.assertIsNotNone(result.oos_sortino)

    def test_overlapping_windows_omit_aggregation(self) -> None:
        result = run_walk_forward(
            self.universe(settings(test_bars=2, step_bars=1), count=8)
        )
        self.assertFalse(result.oos_aggregated)
        self.assertEqual(len(result.folds), 3)
        self.assertIsNone(result.oos_initial_cash)
        self.assertIsNone(result.oos_final_nav)
        self.assertIsNone(result.oos_total_return)
        self.assertIsNone(result.oos_sharpe)
        self.assertIsNone(result.oos_total_fees)
        for fold in result.folds:
            self.assertIsNotNone(fold.oos_final_nav)
        json.dumps(result.to_dict(), allow_nan=False)
        with self.assertRaises(DataValidationError):
            run_walk_forward(
                self.universe(settings(test_bars=2, step_bars=1), count=8),
                output_oos_equity_csv=self.root / "overlap.csv",
            )

    def test_errors_and_strict_validation(self) -> None:
        universe = self.universe(settings())
        without_config = replace(universe, walk_forward=None)
        with self.assertRaisesRegex(DataValidationError, "walk_forward"):
            run_walk_forward(without_config)
        with self.assertRaisesRegex(DataValidationError, "T=4"):
            run_walk_forward(self.universe(settings(), count=4))
        with self.assertRaisesRegex(DataValidationError, "param_grid"):
            run_walk_forward(self.universe(settings(param_grid={})))
        with self.assertRaisesRegex(DataValidationError, "benchmark"):
            run_walk_forward(
                self.universe(settings(objective="information_ratio"))
            )

    def test_manifest_rejects_empty_non_finite_and_heterogeneous_grids(self) -> None:
        write_price_csv(self.root / "asset.csv", [(1, 100.0, 100.0)])
        manifest = self.root / "portfolio.toml"
        base = """[portfolio]
base_currency = "USD"

[[assets]]
symbol = "A"
path = "asset.csv"

[walk_forward]
train_bars = 2
test_bars = 1
objective = "total_return"

[walk_forward.param_grid]
"""
        for values, expected in (
            ("", "param_grid"),
            ("lookback = [nan]\n", "NaN"),
            ("lookback = [1, \"x\"]\n", "homogènes"),
        ):
            with self.subTest(values=values):
                manifest.write_text(base + values, encoding="utf-8")
                with self.assertRaisesRegex(DataValidationError, expected):
                    load_universe(manifest)

        manifest.write_text(
            base.replace('objective = "total_return"', 'objective = "information_ratio"')
            + "lookback = [1]\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(DataValidationError, "benchmark"):
            load_universe(manifest)


if __name__ == "__main__":
    unittest.main()
