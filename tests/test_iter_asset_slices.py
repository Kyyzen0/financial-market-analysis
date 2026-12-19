from __future__ import annotations

import csv
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from market_analysis.data import DataValidationError, iter_asset_slices, read_bars
from market_analysis.models import AssetSpec


class IterAssetSlicesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def write_csv(self, name: str, days: list[int], start_close: float = 100.0) -> Path:
        path = self.root / name
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["timestamp", "open", "high", "low", "close", "volume"])
            for index, day in enumerate(days):
                close = start_close + index
                writer.writerow(
                    [
                        datetime(2024, 1, day, tzinfo=timezone.utc).isoformat(),
                        close,
                        close + 1.0,
                        close - 1.0,
                        close,
                        1_000 + index,
                    ]
                )
        return path

    def write_raw(self, name: str, content: str) -> Path:
        path = self.root / name
        path.write_text(content, encoding="utf-8")
        return path

    def asset(self, symbol: str, path: Path) -> AssetSpec:
        return AssetSpec(symbol, path, "USD")

    def test_three_desynchronized_csv_in_union_and_intersection(self) -> None:
        assets = [
            self.asset("C", self.write_csv("c.csv", [2, 3, 4], 300.0)),
            self.asset("A", self.write_csv("a.csv", [1, 2, 4, 5], 100.0)),
            self.asset("B", self.write_csv("b.csv", [1, 3, 4, 5], 200.0)),
        ]
        union = list(iter_asset_slices(assets, "union"))
        self.assertEqual([market_slice.timestamp.day for market_slice in union], [1, 2, 3, 4, 5])
        self.assertEqual(
            [sorted(market_slice.bars) for market_slice in union],
            [
                ["A", "B"],
                ["A", "C"],
                ["B", "C"],
                ["A", "B", "C"],
                ["A", "B"],
            ],
        )

        intersection = list(iter_asset_slices(assets, "intersection"))
        self.assertEqual(len(intersection), 1)
        self.assertEqual(intersection[0].timestamp.day, 4)
        self.assertEqual(sorted(intersection[0].bars), ["A", "B", "C"])

    def test_empty_asset_sequence_and_single_asset(self) -> None:
        self.assertEqual(list(iter_asset_slices([])), [])
        path = self.write_csv("a.csv", [1, 3])
        for mode in ("union", "intersection"):
            with self.subTest(mode=mode):
                slices = list(iter_asset_slices([self.asset("A", path)], mode))
                self.assertEqual([market_slice.timestamp.day for market_slice in slices], [1, 3])

    def test_empty_csv_is_an_empty_stream_only_for_multi_asset_merge(self) -> None:
        header = "timestamp,open,high,low,close,volume\n"
        for name, content in (("header.csv", header), ("zero.csv", "")):
            with self.subTest(name=name):
                empty = self.write_raw(name, content)
                with self.assertRaises(DataValidationError) as context:
                    list(read_bars(empty))
                self.assertIs(type(context.exception), DataValidationError)
                non_empty = self.write_csv("non_empty.csv", [1, 2])
                assets = [self.asset("EMPTY", empty), self.asset("FULL", non_empty)]
                union = list(iter_asset_slices(assets, "union"))
                self.assertEqual([market_slice.timestamp.day for market_slice in union], [1, 2])
                self.assertTrue(all(list(market_slice.bars) == ["FULL"] for market_slice in union))
                self.assertEqual(list(iter_asset_slices(assets, "intersection")), [])

    def test_invalid_calendar_mode_is_rejected_before_opening_files(self) -> None:
        asset = self.asset("MISSING", self.root / "missing.csv")
        with self.assertRaisesRegex(ValueError, "calendar_mode"):
            list(iter_asset_slices([asset], "invalid"))

    def test_duplicate_symbols_are_rejected_after_normalization(self) -> None:
        path = self.write_csv("a.csv", [1])
        assets = [self.asset("spy", path), self.asset(" SPY ", path)]
        with self.assertRaisesRegex(DataValidationError, "dupliqué"):
            list(iter_asset_slices(assets))

    def test_files_are_closed_after_early_generator_close(self) -> None:
        assets = [
            self.asset("A", self.write_csv("a.csv", [1, 2, 3])),
            self.asset("B", self.write_csv("b.csv", [1, 2, 3], 200.0)),
            self.asset("C", self.write_csv("c.csv", [1, 2, 3], 300.0)),
        ]
        handles = []
        real_open = Path.open

        def tracking_open(path_instance: Path, *args: object, **kwargs: object):
            handle = real_open(path_instance, *args, **kwargs)
            if path_instance.suffix == ".csv":
                handles.append(handle)
            return handle

        with patch.object(Path, "open", tracking_open):
            iterator = iter_asset_slices(assets)
            next(iterator)
            self.assertEqual(len(handles), 3)
            self.assertTrue(all(not handle.closed for handle in handles))
            iterator.close()
            self.assertTrue(all(handle.closed for handle in handles))

    def test_files_are_closed_after_break_with_closing(self) -> None:
        assets = [
            self.asset("A", self.write_csv("a.csv", [1, 2, 3])),
            self.asset("B", self.write_csv("b.csv", [1, 2, 3], 200.0)),
        ]
        handles = []
        real_open = Path.open

        def tracking_open(path_instance: Path, *args: object, **kwargs: object):
            handle = real_open(path_instance, *args, **kwargs)
            if path_instance.suffix == ".csv":
                handles.append(handle)
            return handle

        with patch.object(Path, "open", tracking_open):
            with closing(iter_asset_slices(assets)) as iterator:
                for _ in iterator:
                    break
            self.assertEqual(len(handles), 2)
            self.assertTrue(all(handle.closed for handle in handles))

    def test_files_are_closed_after_mid_file_parse_error(self) -> None:
        good = self.write_csv("good.csv", [1, 2, 3])
        bad = self.write_raw(
            "bad.csv",
            "timestamp,open,high,low,close,volume\n"
            "2024-01-01T00:00:00Z,100,101,99,100,1000\n"
            "2024-01-02T00:00:00Z,100,101,99,100,1000\n"
            "2024-01-03T00:00:00Z,100,101,99,NaN,1000\n",
        )
        assets = [self.asset("GOOD", good), self.asset("BAD", bad)]
        handles = []
        real_open = Path.open

        def tracking_open(path_instance: Path, *args: object, **kwargs: object):
            handle = real_open(path_instance, *args, **kwargs)
            if path_instance.suffix == ".csv":
                handles.append(handle)
            return handle

        with patch.object(Path, "open", tracking_open):
            iterator = iter_asset_slices(assets)
            self.assertEqual(next(iterator).timestamp.day, 1)
            with self.assertRaises(DataValidationError):
                next(iterator)
            self.assertEqual(len(handles), 2)
            self.assertTrue(all(handle.closed for handle in handles))


if __name__ == "__main__":
    unittest.main()
