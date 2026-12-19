from __future__ import annotations

import csv
from collections.abc import Iterator, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import islice, product
from math import isfinite
from pathlib import Path
from typing import Any

from .data import DataValidationError, iter_asset_slices
from .metrics import ReturnMetricsAccumulator
from .models import (
    MarketSlice,
    PortfolioResult,
    WalkForwardFoldReport,
    WalkForwardResult,
)
from .portfolio import (
    _EQUITY_CSV_HEADER,
    _NavRecord,
    _execute_portfolio,
    _write_equity_row,
)
from .strategy import with_strategy_params
from .universe import UniverseSpec, WalkForwardSettings


@dataclass(frozen=True, slots=True)
class _Window:
    train_start: int
    train_end: int
    test_start: int
    test_end: int


def _windows(settings: WalkForwardSettings, total_bars: int) -> Iterator[_Window]:
    produced = False
    rolling_start = 0
    train_end = settings.train_bars
    while True:
        train_start = rolling_start if settings.mode == "rolling" else 0
        test_start = train_end + settings.embargo_bars
        test_end = test_start + settings.test_bars
        if test_end > total_bars:
            break
        produced = True
        yield _Window(train_start, train_end, test_start, test_end)
        if settings.mode == "rolling":
            rolling_start += settings.step_bars
            train_end = rolling_start + settings.train_bars
        else:
            train_end += settings.step_bars
    if not produced:
        raise DataValidationError(
            f"Historique trop court : T={total_bars}, train_bars={settings.train_bars}, "
            f"embargo_bars={settings.embargo_bars}, test_bars={settings.test_bars} ; "
            "aucune fenêtre complète."
        )


def _bounded_slices(
    universe: UniverseSpec,
    start: int,
    end: int,
) -> Iterator[MarketSlice]:
    stream = iter_asset_slices(universe.assets, universe.portfolio.calendar_mode)
    try:
        yield from islice(stream, start, end)
    finally:
        close = getattr(stream, "close", None)
        if close is not None:
            close()


def _param_combinations(
    grid: Mapping[str, list[Any]],
) -> Iterator[dict[str, Any]]:
    keys = sorted(grid)
    for values in product(*(grid[key] for key in keys)):
        yield dict(zip(keys, values))


def _tie_key(params: Mapping[str, Any]) -> tuple[tuple[str, str, str], ...]:
    return tuple(
        (key, type(params[key]).__name__, repr(params[key]))
        for key in sorted(params)
    )


def _objective(result: PortfolioResult, name: str) -> float | None:
    if name == "information_ratio":
        return result.benchmark.information_ratio if result.benchmark else None
    value = getattr(result, name)
    return value if isinstance(value, (int, float)) else None


def _fold_universe(
    universe: UniverseSpec,
    params: Mapping[str, Any],
) -> UniverseSpec:
    candidate = with_strategy_params(universe, params)
    return replace(
        candidate,
        portfolio=replace(candidate.portfolio, close_on_end=True),
    )


def _base_fold_report(
    fold_index: int,
    window: _Window,
    timestamps: list[datetime],
) -> WalkForwardFoldReport:
    return WalkForwardFoldReport(
        fold_index=fold_index,
        train_start=timestamps[window.train_start],
        train_end=timestamps[window.train_end - 1],
        test_start=timestamps[window.test_start],
        test_end=timestamps[window.test_end - 1],
    )


class _OosAggregator:
    def __init__(
        self,
        universe: UniverseSpec,
        writer: Any = None,
    ) -> None:
        self.metrics = ReturnMetricsAccumulator(
            universe.portfolio.initial_cash,
            universe.portfolio.periods_per_year,
            universe.portfolio.risk_free_rate,
        )
        self.writer = writer
        self.total_fees = 0.0
        self.total_borrow_fees = 0.0
        self.total_margin_interest = 0.0
        self.total_fx_fees = 0.0
        self._fold_start = (0.0, 0.0, 0.0, 0.0)

    def start_fold(self) -> None:
        self._fold_start = (
            self.total_fees,
            self.total_borrow_fees,
            self.total_margin_interest,
            self.total_fx_fees,
        )

    def observe(self, nav_record: _NavRecord, benchmark_record: Any) -> None:
        self.metrics.update(
            nav_record.timestamp,
            nav_record.nav,
            nav_record.gross_exposure,
            nav_record.cash_weight,
        )
        if self.writer is not None:
            adjusted = replace(
                nav_record,
                period_return=self.metrics.last_period_return,
                drawdown=self.metrics.current_drawdown,
                cumulative_fees=self._fold_start[0] + nav_record.cumulative_fees,
                cumulative_borrow_fees=(
                    self._fold_start[1] + nav_record.cumulative_borrow_fees
                ),
                cumulative_margin_interest=(
                    self._fold_start[2] + nav_record.cumulative_margin_interest
                ),
                cumulative_fx_fees=self._fold_start[3] + nav_record.cumulative_fx_fees,
            )
            _write_equity_row(self.writer, adjusted, benchmark_record)

    def observe_cash(self, timestamp: datetime, cash: float) -> None:
        cash_weight = cash / cash if cash > 0.0 else 0.0
        self.metrics.update(timestamp, cash, 0.0, cash_weight)
        if self.writer is not None:
            record = _NavRecord(
                timestamp=timestamp,
                nav=cash,
                cash=cash,
                invested_value=0.0,
                gross_exposure=0.0,
                net_exposure=0.0,
                cash_weight=cash_weight,
                period_return=self.metrics.last_period_return,
                drawdown=self.metrics.current_drawdown,
                cumulative_fees=self.total_fees,
                cumulative_borrow_fees=self.total_borrow_fees,
                cumulative_margin_interest=self.total_margin_interest,
                cumulative_fx_fees=self.total_fx_fees,
            )
            _write_equity_row(self.writer, record, None)

    def finish_fold(self, result: PortfolioResult) -> None:
        self.total_fees += result.total_fees
        self.total_borrow_fees += result.total_borrow_fees
        self.total_margin_interest += result.total_margin_interest
        self.total_fx_fees += result.total_fx_fees


def run_walk_forward(
    universe: UniverseSpec,
    *,
    output_oos_equity_csv: str | Path | None = None,
) -> WalkForwardResult:
    """Validation rolling/expanding sans historique de prix retenu en RAM.

    Seules les dates O(T) sont indexées. Chaque pli IS et OOS repart à plat et
    utilise close_on_end=True. Si step_bars < test_bars, les fenêtres OOS se
    chevauchent : aucune courbe ni métrique agrégée n'est artificiellement créée.
    Entre des plis disjoints non contigus, le capital reste en cash sans
    rendement et le CSV n'inclut aucune barre hors test. Le CAGR suit le
    calendrier, mais Sharpe et Sortino agrégés sont omis faute d'un
    échantillon de rendements périodiques continu.
    """
    settings = universe.walk_forward
    if settings is None:
        raise DataValidationError("[walk_forward] est requis pour run_walk_forward.")
    if not settings.param_grid or any(
        not values for values in settings.param_grid.values()
    ):
        raise DataValidationError("[walk_forward.param_grid] doit être non vide.")
    if settings.objective == "information_ratio" and universe.benchmark.mode == "none":
        raise DataValidationError(
            "information_ratio exige un benchmark différent de 'none'."
        )
    disjoint = settings.step_bars >= settings.test_bars
    if not disjoint and output_oos_equity_csv is not None:
        raise DataValidationError(
            "Export OOS concaténé indisponible lorsque step_bars < test_bars."
        )
    timestamps = [
        market_slice.timestamp
        for market_slice in iter_asset_slices(
            universe.assets,
            universe.portfolio.calendar_mode,
        )
    ]
    windows = list(_windows(settings, len(timestamps)))
    has_oos_gaps = any(
        current.test_start > previous.test_end
        for previous, current in zip(windows, windows[1:])
    )
    initial_cash = universe.portfolio.initial_cash
    current_cash = initial_cash
    folds: list[WalkForwardFoldReport] = []

    with ExitStack() as stack:
        writer = None
        if output_oos_equity_csv is not None:
            handle = stack.enter_context(
                Path(output_oos_equity_csv).open(
                    "w",
                    encoding="utf-8",
                    newline="",
                )
            )
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(_EQUITY_CSV_HEADER)
        aggregator = _OosAggregator(universe, writer) if disjoint else None

        for fold_index, window in enumerate(windows):
            best_params: dict[str, Any] | None = None
            best_score: float | None = None
            best_tie: tuple[tuple[str, str, str], ...] | None = None
            for params in _param_combinations(settings.param_grid):
                candidate_universe = _fold_universe(universe, params)
                result = _execute_portfolio(
                    candidate_universe,
                    slices=_bounded_slices(
                        candidate_universe,
                        window.train_start,
                        window.train_end,
                    ),
                    retain_fills=False,
                    initial_cash_override=initial_cash,
                )
                score = _objective(result, settings.objective)
                if result.fills_count < settings.min_fills:
                    continue
                if score is None or not isfinite(score):
                    continue
                tie = _tie_key(params)
                if (
                    best_score is None
                    or score > best_score
                    or (score == best_score and (best_tie is None or tie < best_tie))
                ):
                    best_params = params
                    best_score = score
                    best_tie = tie

            base_report = _base_fold_report(fold_index, window, timestamps)
            if best_params is None:
                if aggregator is not None:
                    aggregator.start_fold()
                    for index in range(window.test_start, window.test_end):
                        aggregator.observe_cash(timestamps[index], current_cash)
                folds.append(
                    replace(
                        base_report,
                        status="no_candidate",
                        oos_initial_cash=current_cash,
                        oos_final_nav=current_cash,
                        oos_total_return=0.0,
                        oos_max_drawdown=0.0,
                        oos_total_fees=0.0,
                        oos_bar_count=window.test_end - window.test_start,
                    )
                )
                continue

            candidate_universe = _fold_universe(universe, best_params)
            oos_cash = current_cash if disjoint else initial_cash
            if aggregator is not None:
                aggregator.start_fold()
            result = _execute_portfolio(
                candidate_universe,
                slices=_bounded_slices(
                    candidate_universe,
                    window.test_start,
                    window.test_end,
                ),
                retain_fills=False,
                initial_cash_override=oos_cash,
                nav_observer=aggregator.observe if aggregator is not None else None,
            )
            if aggregator is not None:
                aggregator.finish_fold(result)
                current_cash = result.final_nav
            folds.append(
                replace(
                    base_report,
                    selected_params=best_params,
                    is_score=best_score,
                    oos_initial_cash=result.initial_cash,
                    oos_final_nav=result.final_nav,
                    oos_total_return=result.total_return,
                    oos_cagr=result.cagr,
                    oos_sharpe=result.sharpe,
                    oos_sortino=result.sortino,
                    oos_max_drawdown=result.max_drawdown,
                    oos_calmar=result.calmar,
                    oos_total_fees=result.total_fees,
                    oos_fills_count=result.fills_count,
                    oos_bar_count=result.bar_count,
                )
            )

        if aggregator is None:
            return WalkForwardResult(
                mode=settings.mode,
                train_bars=settings.train_bars,
                test_bars=settings.test_bars,
                step_bars=settings.step_bars,
                embargo_bars=settings.embargo_bars,
                objective=settings.objective,
                min_fills=settings.min_fills,
                param_grid=settings.param_grid,
                folds=tuple(folds),
                oos_aggregated=False,
            )
        metrics = aggregator.metrics
        return WalkForwardResult(
            mode=settings.mode,
            train_bars=settings.train_bars,
            test_bars=settings.test_bars,
            step_bars=settings.step_bars,
            embargo_bars=settings.embargo_bars,
            objective=settings.objective,
            min_fills=settings.min_fills,
            param_grid=settings.param_grid,
            folds=tuple(folds),
            oos_aggregated=True,
            oos_initial_cash=initial_cash,
            oos_final_nav=metrics.final_nav,
            oos_total_return=metrics.total_return,
            oos_cagr=metrics.cagr,
            oos_sharpe=metrics.sharpe if not has_oos_gaps else None,
            oos_sortino=metrics.sortino if not has_oos_gaps else None,
            oos_max_drawdown=metrics.max_drawdown,
            oos_calmar=metrics.calmar,
            oos_total_fees=aggregator.total_fees,
            oos_bar_count=metrics.periods_observed,
        )
