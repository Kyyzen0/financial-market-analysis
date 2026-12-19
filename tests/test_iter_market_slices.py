from __future__ import annotations

import unittest
from datetime import datetime, timezone

from market_analysis.data import iter_market_slices
from market_analysis.models import PriceBar


def make_bar(day: int, close: float = 100.0) -> PriceBar:
    return PriceBar(
        timestamp=datetime(2024, 1, day, tzinfo=timezone.utc),
        open=close,
        high=close + 1.0,
        low=close - 1.0,
        close=close,
        volume=1_000.0,
    )


def make_streams() -> dict[str, object]:
    return {
        "C": iter([make_bar(2, 302.0), make_bar(3, 303.0), make_bar(4, 304.0)]),
        "A": iter(
            [
                make_bar(1, 101.0),
                make_bar(2, 102.0),
                make_bar(4, 104.0),
                make_bar(5, 105.0),
            ]
        ),
        "B": iter(
            [
                make_bar(1, 201.0),
                make_bar(3, 203.0),
                make_bar(4, 204.0),
                make_bar(5, 205.0),
            ]
        ),
    }


class IterMarketSlicesTests(unittest.TestCase):
    def test_union_merges_desynchronized_streams_without_invented_bars(self) -> None:
        slices = list(iter_market_slices(make_streams()))
        self.assertEqual([market_slice.timestamp.day for market_slice in slices], [1, 2, 3, 4, 5])
        self.assertEqual(
            [sorted(market_slice.bars) for market_slice in slices],
            [
                ["A", "B"],
                ["A", "C"],
                ["B", "C"],
                ["A", "B", "C"],
                ["A", "B"],
            ],
        )
        for market_slice in slices:
            self.assertEqual(list(market_slice.bars), sorted(market_slice.bars))
            for bar in market_slice.bars.values():
                self.assertEqual(bar.timestamp, market_slice.timestamp)

    def test_intersection_emits_only_complete_timestamps(self) -> None:
        slices = list(iter_market_slices(make_streams(), "intersection"))
        self.assertEqual(len(slices), 1)
        self.assertEqual(slices[0].timestamp.day, 4)
        self.assertEqual(sorted(slices[0].bars), ["A", "B", "C"])

    def test_empty_mapping_produces_nothing(self) -> None:
        for mode in ("union", "intersection"):
            with self.subTest(mode=mode):
                self.assertEqual(list(iter_market_slices({}, mode)), [])

    def test_single_asset_has_identical_union_and_intersection(self) -> None:
        for mode in ("union", "intersection"):
            with self.subTest(mode=mode):
                slices = list(iter_market_slices({"A": iter([make_bar(1), make_bar(3)])}, mode))
                self.assertEqual([market_slice.timestamp.day for market_slice in slices], [1, 3])
                self.assertTrue(all(list(market_slice.bars) == ["A"] for market_slice in slices))

    def test_empty_stream_union_continues_and_intersection_stops(self) -> None:
        streams = {"A": iter(()), "B": iter([make_bar(1), make_bar(2)])}
        union = list(iter_market_slices(streams, "union"))
        self.assertEqual([market_slice.timestamp.day for market_slice in union], [1, 2])
        self.assertTrue(all(list(market_slice.bars) == ["B"] for market_slice in union))

        streams = {"A": iter(()), "B": iter([make_bar(1), make_bar(2)])}
        self.assertEqual(list(iter_market_slices(streams, "intersection")), [])

    def test_intersection_emits_nothing_after_one_stream_ends(self) -> None:
        streams = {
            "A": iter([make_bar(1), make_bar(2)]),
            "B": iter([make_bar(1), make_bar(2), make_bar(3)]),
        }
        slices = list(iter_market_slices(streams, "intersection"))
        self.assertEqual([market_slice.timestamp.day for market_slice in slices], [1, 2])

    def test_invalid_calendar_mode_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "calendar_mode"):
            list(iter_market_slices({}, "invalid"))

    def test_unsorted_stream_is_rejected(self) -> None:
        streams = {"A": iter([make_bar(2), make_bar(1)])}
        with self.assertRaisesRegex(ValueError, "strictement croissants"):
            list(iter_market_slices(streams))

    def test_duplicate_normalized_symbols_are_rejected(self) -> None:
        streams = {"spy": iter(()), " SPY ": iter(())}
        with self.assertRaisesRegex(ValueError, "dupliqué"):
            list(iter_market_slices(streams))


if __name__ == "__main__":
    unittest.main()
