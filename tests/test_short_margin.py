from __future__ import annotations

import json
import unittest

from lot4_utils import SequenceStrategy, day_slice, make_universe
from market_analysis.data import DataValidationError
from market_analysis.portfolio import run_portfolio
from market_analysis.risk import normalize_target_weights, passes_rebalance_threshold
from market_analysis.strategy import CrossSectionalMomentumStrategy


class ShortExecutionTests(unittest.TestCase):
    def test_isolated_short_pnl_and_exposures_match_manual_calculation(self) -> None:
        lower = run_portfolio(
            make_universe(allow_short=True),
            strategy=SequenceStrategy({"A": -1.0}, None, None),
            slices=[day_slice(1, {"A": 100.0}), day_slice(2, {"A": 100.0}), day_slice(3, {"A": 90.0})],
        )
        self.assertEqual(len(lower.fills), 1)
        opening = lower.fills[0]
        self.assertEqual(opening.side, "sell")
        self.assertAlmostEqual(opening.quantity, 10.0)
        self.assertAlmostEqual(lower.final_cash, 2_000.0)
        self.assertAlmostEqual(lower.final_nav, 1_100.0)
        self.assertAlmostEqual(lower.final_positions[0].quantity, -10.0)
        self.assertAlmostEqual(lower.final_positions[0].unrealized_pnl, 100.0)
        self.assertAlmostEqual(lower.avg_gross_exposure, 20.0 / 33.0)
        self.assertAlmostEqual(lower.avg_net_exposure, -20.0 / 33.0)
        self.assertEqual(lower.exits_count, 0)

        higher = run_portfolio(
            make_universe(allow_short=True),
            strategy=SequenceStrategy({"A": -1.0}, None, None),
            slices=[day_slice(1, {"A": 100.0}), day_slice(2, {"A": 100.0}), day_slice(3, {"A": 110.0})],
        )
        self.assertAlmostEqual(higher.final_nav, 900.0)
        self.assertAlmostEqual(higher.final_positions[0].unrealized_pnl, -100.0)

    def test_close_on_end_covers_short_with_buy_and_adverse_slippage(self) -> None:
        result = run_portfolio(
            make_universe(allow_short=True, close_on_end=True, slippage_bps=100.0),
            strategy=SequenceStrategy({"A": -1.0}, None, None),
            slices=[day_slice(1, {"A": 100.0}), day_slice(2, {"A": 100.0}), day_slice(3, {"A": 90.0})],
        )
        self.assertEqual([fill.side for fill in result.fills], ["sell", "buy"])
        opening, cover = result.fills
        self.assertAlmostEqual(opening.quantity, 1_000.0 / 99.0)
        self.assertEqual(cover.reason, "close_on_end")
        self.assertGreater(cover.fill_price, cover.market_price)
        self.assertAlmostEqual(cover.market_price, 90.0)
        self.assertAlmostEqual(cover.fill_price, 90.9)
        expected_cash = 2_000.0 - opening.quantity * 90.9
        self.assertAlmostEqual(result.final_cash, expected_cash)
        self.assertAlmostEqual(result.final_nav, expected_cash)
        self.assertEqual(result.final_positions, ())
        self.assertEqual(result.exits_count, 1)

    def test_long_short_flips_are_split_and_only_closes_count_as_exits(self) -> None:
        result = run_portfolio(
            make_universe(allow_short=True),
            strategy=SequenceStrategy(
                {"A": 1.0},
                {"A": -1.0},
                {"A": 1.0},
                None,
            ),
            slices=[
                day_slice(1, {"A": 100.0}),
                day_slice(2, {"A": 100.0}),
                day_slice(3, {"A": 90.0}),
                day_slice(4, {"A": 80.0}),
            ],
        )
        self.assertEqual(
            [fill.side for fill in result.fills],
            ["buy", "sell", "sell", "buy", "buy"],
        )
        self.assertEqual([fill.timestamp.day for fill in result.fills], [2, 3, 3, 4, 4])
        self.assertAlmostEqual(result.fills[1].quantity, 10.0)
        self.assertAlmostEqual(result.fills[3].quantity, 10.0)
        self.assertEqual(result.exits_count, 2)
        self.assertAlmostEqual(
            result.final_nav - result.initial_cash,
            sum(asset.total_pnl - asset.borrow_fees for asset in result.assets)
            - result.total_margin_interest,
            delta=1e-6,
        )

    def test_fixed_weights_negative_are_executed_when_short_is_allowed(self) -> None:
        universe = make_universe(
            allow_short=True,
            strategy_params={"weights": {"A": -1.0}},
        )
        result = run_portfolio(
            universe,
            slices=[day_slice(1, {"A": 100.0}), day_slice(2, {"A": 100.0})],
        )
        self.assertEqual(result.fills[0].side, "sell")
        self.assertLess(result.final_positions[0].quantity, 0.0)


class FinancingTests(unittest.TestCase):
    def test_borrow_fee_uses_previous_mark_and_calendar_days(self) -> None:
        result = run_portfolio(
            make_universe(allow_short=True, borrow_rate_annual=0.365),
            strategy=SequenceStrategy({"A": -1.0}, None, None),
            slices=[day_slice(1, {"A": 100.0}), day_slice(2, {"A": 100.0}), day_slice(3, {"A": 90.0})],
        )
        self.assertAlmostEqual(result.total_borrow_fees, 1.0)
        self.assertAlmostEqual(result.assets[0].borrow_fees, 1.0)
        self.assertAlmostEqual(result.final_cash, 1_999.0)
        self.assertAlmostEqual(result.final_nav, 1_099.0)
        self.assertAlmostEqual(
            result.final_nav - result.initial_cash,
            sum(
                asset.realized_pnl + asset.unrealized_pnl - asset.borrow_fees
                for asset in result.assets
            )
            - result.total_margin_interest,
            delta=1e-6,
        )

    def test_negative_cash_accrues_margin_interest_and_preserves_identity(self) -> None:
        result = run_portfolio(
            make_universe(
                symbols=("A", "B"),
                allow_short=True,
                max_gross_exposure=2.0,
                margin_rate_annual=0.365,
            ),
            strategy=SequenceStrategy({"A": 1.0, "B": 1.0}, None, None),
            slices=[
                day_slice(1, {"A": 100.0, "B": 100.0}),
                day_slice(2, {"A": 100.0, "B": 100.0}),
                day_slice(3, {"A": 100.0, "B": 100.0}),
            ],
        )
        self.assertAlmostEqual(result.total_margin_interest, 1.0)
        self.assertAlmostEqual(result.final_cash, -1_001.0)
        self.assertAlmostEqual(result.final_nav, 999.0)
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


class ShortRiskTests(unittest.TestCase):
    def test_net_and_gross_constraints_are_applied_in_order(self) -> None:
        universe = make_universe(
            symbols=("A", "B", "C"),
            allow_short=True,
            max_net_exposure=0.5,
            max_gross_exposure=1.5,
        )
        weights = normalize_target_weights(
            {"A": 1.0, "B": 0.2, "C": -0.1},
            universe,
        )
        self.assertAlmostEqual(sum(weights.values()), 0.5)
        self.assertAlmostEqual(weights["A"], 0.5)
        self.assertAlmostEqual(weights["B"], 0.1)
        self.assertAlmostEqual(weights["C"], -0.1)
        negative_net = normalize_target_weights(
            {"A": -1.0, "B": -0.2, "C": 0.1},
            universe,
        )
        self.assertAlmostEqual(sum(negative_net.values()), -0.5)
        self.assertAlmostEqual(negative_net["A"], -0.5)
        self.assertAlmostEqual(negative_net["B"], -0.1)
        self.assertAlmostEqual(negative_net["C"], 0.1)

        gross_universe = make_universe(
            symbols=("A", "B", "C"),
            allow_short=True,
            cash_buffer=0.1,
            max_gross_exposure=1.5,
        )
        gross_weights = normalize_target_weights(
            {"A": 1.0, "B": -0.8, "C": 0.2},
            gross_universe,
        )
        self.assertAlmostEqual(
            sum(abs(weight) for weight in gross_weights.values()),
            1.35,
        )

    def test_long_only_uses_gross_cap_and_short_exit_bypass(self) -> None:
        universe = make_universe(cash_buffer=0.1, max_gross_exposure=0.8)
        weights = normalize_target_weights({"A": 1.0}, universe)
        self.assertAlmostEqual(weights["A"], 0.8)
        self.assertTrue(passes_rebalance_threshold("A", 0.0, -0.2, -2.0, 1.0))

    def test_risk_increasing_legs_are_scaled_proportionally(self) -> None:
        result = run_portfolio(
            make_universe(
                symbols=("A", "B"),
                allow_short=True,
                fee_bps=100.0,
            ),
            strategy=SequenceStrategy({"A": -1.0, "B": -1.0}, None),
            slices=[
                day_slice(1, {"A": 100.0, "B": 100.0}),
                day_slice(2, {"A": 100.0, "B": 100.0}),
            ],
        )
        self.assertEqual(len(result.fills), 2)
        quantities = [fill.quantity for fill in result.fills]
        self.assertAlmostEqual(quantities[0], quantities[1])
        self.assertAlmostEqual(sum(quantities), 10.0 / 1.01)
        self.assertAlmostEqual(
            sum(fill.notional for fill in result.fills),
            1_000.0 / 1.01,
        )


class MomentumShortTests(unittest.TestCase):
    def test_short_bottom_k_has_no_overlap_and_documented_equal_weights(self) -> None:
        strategy = CrossSectionalMomentumStrategy(
            ("A", "B", "C"),
            {
                "lookback": 1,
                "top_k": 1,
                "short_bottom_k": 1,
                "positive_only": False,
            },
            allow_short=True,
        )
        strategy.on_slice(day_slice(1, {"A": 100.0, "B": 100.0, "C": 100.0}), {})
        targets = strategy.on_slice(
            day_slice(2, {"A": 120.0, "B": 110.0, "C": 90.0}),
            {},
        )
        self.assertEqual(targets, {"A": 0.5, "B": 0.0, "C": -0.5})

    def test_short_bottom_k_is_reserved_when_top_k_is_unset(self) -> None:
        strategy = CrossSectionalMomentumStrategy(
            ("A", "B", "C"),
            {
                "lookback": 1,
                "short_bottom_k": 1,
                "positive_only": False,
            },
            allow_short=True,
        )
        strategy.on_slice(day_slice(1, {"A": 100.0, "B": 100.0, "C": 100.0}), {})
        targets = strategy.on_slice(
            day_slice(2, {"A": 120.0, "B": 110.0, "C": 90.0}),
            {},
        )
        self.assertAlmostEqual(targets["A"], 1.0 / 3.0)
        self.assertAlmostEqual(targets["B"], 1.0 / 3.0)
        self.assertAlmostEqual(targets["C"], -1.0 / 3.0)

    def test_proportional_short_uses_absolute_score(self) -> None:
        strategy = CrossSectionalMomentumStrategy(
            ("A", "B", "C"),
            {
                "lookback": 1,
                "top_k": 1,
                "short_bottom_k": 1,
                "positive_only": True,
                "weighting": "proportional",
            },
            allow_short=True,
        )
        strategy.on_slice(day_slice(1, {"A": 100.0, "B": 100.0, "C": 100.0}), {})
        targets = strategy.on_slice(
            day_slice(2, {"A": 120.0, "B": 110.0, "C": 90.0}),
            {},
        )
        self.assertAlmostEqual(targets["A"], 2.0 / 3.0)
        self.assertAlmostEqual(targets["C"], -1.0 / 3.0)
        self.assertEqual(targets["B"], 0.0)

    def test_short_bottom_k_rejects_long_only_and_invalid_values(self) -> None:
        with self.assertRaises(DataValidationError):
            CrossSectionalMomentumStrategy(
                ("A",),
                {"short_bottom_k": 1},
                allow_short=False,
            )
        for value in (0, True, 1.5):
            with self.subTest(value=value), self.assertRaises(DataValidationError):
                CrossSectionalMomentumStrategy(
                    ("A",),
                    {"short_bottom_k": value},
                    allow_short=True,
                )


if __name__ == "__main__":
    unittest.main()
