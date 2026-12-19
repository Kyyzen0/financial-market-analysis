from __future__ import annotations

import csv
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from market_analysis.data import DataValidationError
from market_analysis.models import AssetSpec, MarketSlice, PriceBar
from market_analysis.portfolio import run_portfolio
from market_analysis.universe import (
    BenchmarkSettings,
    ExecutionSettings,
    PortfolioSettings,
    RiskSettings,
    StrategySettings,
    UniverseSpec,
)


EQUITY_HEADER = [
    "timestamp",
    "nav",
    "cash",
    "invested_value",
    "gross_exposure",
    "cash_weight",
    "period_return",
    "drawdown",
    "cumulative_fees",
    "benchmark_nav",
    "benchmark_return",
    "benchmark_drawdown",
    "net_exposure",
    "cumulative_borrow_fees",
    "cumulative_margin_interest",
    "cumulative_fx_fees",
]
TRADES_HEADER = [
    "timestamp",
    "symbol",
    "side",
    "quantity",
    "market_price",
    "fill_price",
    "notional",
    "fee",
    "slippage_cost",
    "realized_pnl",
    "reason",
]


def make_universe(
    symbols: tuple[str, ...] = ("A", "B"),
    initial_cash: float = 1_000.0,
    fee_bps: float = 0.0,
    slippage_bps: float = 0.0,
    asset_costs: dict[str, tuple[float, float]] | None = None,
    close_on_end: bool = False,
    benchmark: BenchmarkSettings | None = None,
) -> UniverseSpec:
    assets = []
    for symbol in symbols:
        asset_fee, asset_slippage = (asset_costs or {}).get(
            symbol,
            (fee_bps, slippage_bps),
        )
        assets.append(
            AssetSpec(
                symbol,
                Path(f"{symbol.lower()}.csv"),
                "USD",
                asset_fee,
                asset_slippage,
            )
        )
    return UniverseSpec(
        portfolio=PortfolioSettings(
            initial_cash=initial_cash,
            close_on_end=close_on_end,
        ),
        execution=ExecutionSettings(
            default_fee_bps=fee_bps,
            default_slippage_bps=slippage_bps,
            cash_buffer=0.0,
        ),
        risk=RiskSettings(max_weight=1.0, rebalance_schedule="every_bar"),
        strategy=StrategySettings("equal_weight"),
        assets=tuple(assets),
        benchmark=benchmark or BenchmarkSettings(),
    )


def day_slice(day: int, prices: dict[str, float | tuple[float, float]]) -> MarketSlice:
    timestamp = datetime(2024, 1, day, tzinfo=timezone.utc)
    bars = {}
    for symbol, values in prices.items():
        open_price, close = values if isinstance(values, tuple) else (values, values)
        bars[symbol] = PriceBar(
            timestamp,
            open_price,
            max(open_price, close) + 1.0,
            min(open_price, close) - 1.0,
            close,
            1_000.0,
        )
    return MarketSlice(timestamp, bars)


class SequenceStrategy:
    def __init__(self, *targets: dict[str, float] | None) -> None:
        self.targets = iter(targets)

    def on_slice(self, market_slice, indicators):
        return next(self.targets, None)


class NoTradesStrategy:
    def on_slice(self, market_slice, indicators):
        return None


def write_benchmark_csv(path: Path, rows: list[tuple[int, float, float]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("timestamp", "open", "high", "low", "close", "volume"))
        for day, open_price, close in rows:
            writer.writerow(
                (
                    f"2024-01-{day:02d}T00:00:00+00:00",
                    open_price,
                    max(open_price, close) + 1.0,
                    min(open_price, close) - 1.0,
                    close,
                    1_000.0,
                )
            )


class BenchmarkTests(unittest.TestCase):
    def test_equal_weight_matches_manual_calculation_with_staggered_starts(self) -> None:
        universe = make_universe(
            fee_bps=10.0,
            slippage_bps=20.0,
            asset_costs={"A": (10.0, 20.0), "B": (20.0, 10.0)},
            benchmark=BenchmarkSettings(mode="equal_weight"),
        )
        slices = [
            day_slice(1, {"A": (100.0, 110.0)}),
            day_slice(2, {"A": (110.0, 120.0), "B": (200.0, 190.0)}),
            day_slice(3, {"A": (120.0, 130.0)}),
        ]
        result = run_portfolio(universe, strategy=NoTradesStrategy(), slices=slices)
        report = result.benchmark
        self.assertIsNotNone(report)
        assert report is not None

        quantity_a = 500.0 / (100.0 * 1.002 * 1.001)
        fee_a = quantity_a * 100.0 * 1.002 * 0.001
        quantity_b = 500.0 / (200.0 * 1.001 * 1.002)
        fee_b = quantity_b * 200.0 * 1.001 * 0.002
        expected_nav = quantity_a * 130.0 + quantity_b * 190.0
        self.assertAlmostEqual(report.final_nav, expected_nav, delta=1e-8)
        self.assertAlmostEqual(report.total_fees, fee_a + fee_b, delta=1e-8)
        self.assertAlmostEqual(
            report.total_slippage_cost,
            quantity_a * 0.2 + quantity_b * 0.2,
            delta=1e-8,
        )
        self.assertAlmostEqual(report.total_return, expected_nav / 1_000.0 - 1.0)
        self.assertIsNone(report.symbol)
        self.assertAlmostEqual(
            report.excess_total_return,
            result.total_return - report.total_return,
        )
        json.dumps(result.to_dict(), allow_nan=False)

    def test_equal_weight_close_on_end_liquidates_at_last_close(self) -> None:
        universe = make_universe(
            fee_bps=10.0,
            slippage_bps=20.0,
            close_on_end=True,
            benchmark=BenchmarkSettings(mode="equal_weight"),
        )
        slices = [
            day_slice(1, {"A": (100.0, 110.0)}),
            day_slice(2, {"A": (110.0, 120.0), "B": (200.0, 190.0)}),
            day_slice(3, {"A": (120.0, 130.0)}),
        ]
        result = run_portfolio(universe, strategy=NoTradesStrategy(), slices=slices)
        report = result.benchmark
        assert report is not None
        quantity_a = 500.0 / (100.0 * 1.002 * 1.001)
        quantity_b = 500.0 / (200.0 * 1.002 * 1.001)
        sale_a = quantity_a * 130.0 * 0.998
        sale_b = quantity_b * 190.0 * 0.998
        expected_nav = sale_a * (1.0 - 0.001) + sale_b * (1.0 - 0.001)
        self.assertAlmostEqual(report.final_nav, expected_nav, delta=1e-8)
        expected_fees = (
            quantity_a * 100.0 * 1.002 * 0.001
            + quantity_b * 200.0 * 1.002 * 0.001
            + sale_a * 0.001
            + sale_b * 0.001
        )
        self.assertAlmostEqual(report.total_fees, expected_fees, delta=1e-8)

    def test_asset_benchmark_is_synchronized_and_has_relative_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "benchmark.csv"
            equity_path = Path(directory) / "equity.csv"
            write_benchmark_csv(
                path,
                [
                    (2, 100.0, 110.0),
                    (3, 110.0, 121.0),
                    (4, 121.0, 133.1),
                    (5, 133.1, 200.0),
                ],
            )
            universe = make_universe(
                symbols=("A",),
                fee_bps=10.0,
                slippage_bps=20.0,
                benchmark=BenchmarkSettings("asset", "BENCH", path, "USD"),
            )
            slices = [day_slice(day, {"A": 100.0}) for day in range(1, 5)]
            result = run_portfolio(
                universe,
                strategy=NoTradesStrategy(),
                slices=slices,
                equity_csv_path=equity_path,
            )
            report = result.benchmark
            assert report is not None
            quantity = 1_000.0 / (100.0 * 1.002 * 1.001)
            self.assertAlmostEqual(report.final_nav, quantity * 133.1, delta=1e-8)
            self.assertEqual(report.symbol, "BENCH")
            self.assertAlmostEqual(
                report.excess_total_return,
                result.total_return - report.total_return,
            )
            self.assertIsNotNone(report.tracking_error)
            self.assertIsNotNone(report.information_ratio)
            self.assertAlmostEqual(report.beta, 0.0)
            self.assertAlmostEqual(report.excess_cagr, -report.cagr)
            with equity_path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["benchmark_nav"], "")
            self.assertEqual(rows[0]["benchmark_return"], "")
            self.assertEqual(rows[0]["benchmark_drawdown"], "")
            self.assertNotEqual(rows[1]["benchmark_nav"], "")
            self.assertEqual(rows[1]["benchmark_return"], "")
            self.assertNotEqual(rows[2]["benchmark_return"], "")
            json.dumps(result.to_dict(), allow_nan=False)

    def test_asset_benchmark_zero_variance_returns_none(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "benchmark.csv"
            write_benchmark_csv(path, [(1, 100.0, 100.0), (2, 100.0, 100.0), (3, 100.0, 100.0)])
            universe = make_universe(
                symbols=("A",),
                benchmark=BenchmarkSettings("asset", "BENCH", path, "USD"),
            )
            slices = [day_slice(day, {"A": 100.0}) for day in range(1, 4)]
            result = run_portfolio(universe, strategy=NoTradesStrategy(), slices=slices)
            assert result.benchmark is not None
            self.assertEqual(result.benchmark.tracking_error, 0.0)
            self.assertIsNone(result.benchmark.information_ratio)
            self.assertIsNone(result.benchmark.beta)
            json.dumps(result.to_dict(), allow_nan=False)


class PortfolioLot3Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.slices = [
            day_slice(1, {"A": 100.0, "B": 200.0}),
            day_slice(2, {"A": 110.0, "B": 190.0}),
            day_slice(3, {"A": 95.0, "B": 220.0}),
            day_slice(4, {"A": 105.0, "B": 210.0}),
        ]

    def strategy(self) -> SequenceStrategy:
        return SequenceStrategy(
            {"A": 0.6, "B": 0.4},
            {"A": 0.2, "B": 0.8},
            {"A": 0.5, "B": 0.5},
            None,
        )

    def test_pnl_contribution_identity_and_exit_metrics(self) -> None:
        universe = make_universe(fee_bps=5.0, slippage_bps=1.0)
        result = run_portfolio(universe, strategy=self.strategy(), slices=self.slices)
        self.assertAlmostEqual(
            sum(asset.total_pnl for asset in result.assets),
            result.final_nav - result.initial_cash,
            delta=1e-6,
        )
        for asset in result.assets:
            self.assertEqual(asset.total_pnl, asset.realized_pnl + asset.unrealized_pnl)
            self.assertAlmostEqual(
                asset.pnl_contribution_pct,
                asset.total_pnl / result.initial_cash,
            )
        sell_count = sum(fill.side == "sell" for fill in result.fills)
        self.assertEqual(result.exits_count, sell_count)
        self.assertEqual(result.fills_count, len(result.fills))
        json.dumps(result.to_dict(), allow_nan=False)

    def test_retain_fills_false_preserves_counters_and_trades_csv(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            universe = make_universe(fee_bps=5.0, slippage_bps=1.0)
            retained_trades = root / "retained.csv"
            unretained_trades = root / "unretained.csv"
            retained = run_portfolio(
                universe,
                strategy=self.strategy(),
                slices=self.slices,
                trades_csv_path=retained_trades,
            )
            unretained = run_portfolio(
                universe,
                strategy=self.strategy(),
                slices=self.slices,
                trades_csv_path=unretained_trades,
                retain_fills=False,
            )
            self.assertEqual(unretained.fills, ())
            self.assertGreater(retained.fills_count, 0)
            self.assertEqual(unretained.fills_count, retained.fills_count)
            self.assertEqual(unretained.total_fees, retained.total_fees)
            self.assertEqual(unretained.total_slippage_cost, retained.total_slippage_cost)
            self.assertEqual(unretained.profit_factor, retained.profit_factor)
            self.assertEqual(unretained.exits_count, retained.exits_count)
            self.assertEqual(retained_trades.read_bytes(), unretained_trades.read_bytes())
            with retained_trades.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), retained.fills_count)
            for row in rows:
                if row["side"] == "buy":
                    self.assertEqual(row["realized_pnl"], "")
                else:
                    self.assertNotEqual(row["realized_pnl"], "")

    def test_streaming_exports_headers_final_row_and_empty_benchmark_columns(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            equity_path = root / "equity.csv"
            trades_path = root / "trades.csv"
            universe = make_universe(
                fee_bps=5.0,
                slippage_bps=1.0,
                close_on_end=True,
            )
            result = run_portfolio(
                universe,
                strategy=self.strategy(),
                slices=self.slices,
                equity_csv_path=equity_path,
                trades_csv_path=trades_path,
            )
            with equity_path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(reader.fieldnames, EQUITY_HEADER)
                rows = list(reader)
            with trades_path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(reader.fieldnames, TRADES_HEADER)
                trade_rows = list(reader)
            self.assertEqual(len(rows), len(self.slices))
            timestamps = [row["timestamp"] for row in rows]
            self.assertEqual(len(timestamps), len(set(timestamps)))
            self.assertEqual(timestamps, sorted(timestamps))
            self.assertEqual(rows[0]["period_return"], "")
            for row in rows:
                self.assertEqual(row["benchmark_nav"], "")
                self.assertEqual(row["benchmark_return"], "")
                self.assertEqual(row["benchmark_drawdown"], "")
            self.assertAlmostEqual(float(rows[-1]["nav"]), result.final_nav)
            self.assertAlmostEqual(float(rows[-1]["cash"]), result.final_cash)
            self.assertAlmostEqual(float(rows[-1]["invested_value"]), 0.0)
            self.assertAlmostEqual(float(rows[-1]["cumulative_fees"]), result.total_fees)
            self.assertEqual(len(trade_rows), result.fills_count)
            self.assertEqual(result.final_positions, ())
            self.assertTrue(
                any(row["reason"] == "close_on_end" for row in trade_rows)
            )

    def test_export_files_close_on_mid_stream_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            handles = []
            real_open = Path.open

            def tracking_open(path, *args, **kwargs):
                handle = real_open(path, *args, **kwargs)
                handles.append(handle)
                return handle

            def broken_slices():
                yield self.slices[0]
                yield self.slices[1]
                raise DataValidationError("erreur de flux")

            with mock.patch.object(Path, "open", tracking_open):
                with self.assertRaisesRegex(DataValidationError, "erreur de flux"):
                    run_portfolio(
                        make_universe(),
                        strategy=self.strategy(),
                        slices=broken_slices(),
                        equity_csv_path=root / "equity.csv",
                        trades_csv_path=root / "trades.csv",
                    )
            self.assertGreaterEqual(len(handles), 2)
            self.assertTrue(all(handle.closed for handle in handles))

    def test_empty_flow_is_strict_json_and_defined(self) -> None:
        result = run_portfolio(make_universe(), strategy=NoTradesStrategy(), slices=[])
        self.assertEqual(result.final_nav, result.initial_cash)
        self.assertEqual(result.total_return, 0.0)
        self.assertEqual(result.fills_count, 0)
        self.assertIsNone(result.calmar)
        self.assertIsNone(result.win_rate)
        self.assertIsNone(result.profit_factor)
        json.dumps(result.to_dict(), allow_nan=False)


if __name__ == "__main__":
    unittest.main()
