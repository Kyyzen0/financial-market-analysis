from __future__ import annotations

import csv
from collections.abc import Iterable, Iterator, Mapping
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from math import floor, isfinite, sqrt
from pathlib import Path
from typing import Any

from .data import DataValidationError, _read_bars, iter_asset_slices
from .fx import FxConverter
from .indicators import IndicatorConfig, IndicatorSnapshot, IndicatorSuite
from .metrics import (
    BenchmarkComparisonAccumulator,
    ExitMetricsAccumulator,
    OnlineCorrelationMatrix,
    ReturnMetricsAccumulator,
)
from .models import (
    AssetReport,
    AssetSpec,
    BenchmarkReport,
    Fill,
    MarketSlice,
    PortfolioResult,
    PositionSnapshot,
    PriceBar,
)
from .risk import (
    normalize_target_weights,
    passes_rebalance_threshold,
    quantize_order_qty,
    should_rebalance,
)
from .strategy import (
    CrossSectionalMomentumStrategy,
    InverseVolatilityStrategy,
    PortfolioStrategy,
    TrendStrategy,
    _param_bool,
    _param_float,
    _param_int,
    _reject_unknown_params,
)
from .universe import UniverseSpec


class _EqualWeightStrategy:
    def __init__(self, universe: UniverseSpec) -> None:
        self.symbols = tuple(asset.symbol for asset in universe.assets)
        params = universe.strategy.params if universe.strategy else {}
        _reject_unknown_params(params, {"active_only"})
        self.active_only = _param_bool(params, "active_only", False)
        self.seen: set[str] = set()

    def on_slice(
        self,
        market_slice: MarketSlice,
        indicators: Mapping[str, IndicatorSnapshot],
    ) -> Mapping[str, float]:
        self.seen.update(market_slice.bars)
        symbols = self.seen if self.active_only else self.symbols
        if not symbols:
            return {}
        weight = 1.0 / len(symbols)
        return {symbol: weight for symbol in symbols}


class _FixedWeightsStrategy:
    def __init__(self, weights: Mapping[str, float]) -> None:
        self.weights = dict(weights)

    def on_slice(
        self,
        market_slice: MarketSlice,
        indicators: Mapping[str, IndicatorSnapshot],
    ) -> Mapping[str, float]:
        return dict(self.weights)


class _SmaRsiStrategy:
    def __init__(self, universe: UniverseSpec) -> None:
        params = universe.strategy.params if universe.strategy else {}
        _reject_unknown_params(
            params,
            {"fast", "slow", "rsi", "rsi_threshold", "use_rsi_filter"},
        )
        self.indicator_config = IndicatorConfig(
            fast_period=_param_int(params, "fast", 20),
            slow_period=_param_int(params, "slow", 50),
            rsi_period=_param_int(params, "rsi", 14),
        )
        threshold = _param_float(params, "rsi_threshold", 50.0)
        use_rsi_filter = _param_bool(params, "use_rsi_filter", True)
        self.trend_strategy = TrendStrategy(threshold if use_rsi_filter else None)
        self.symbols = tuple(asset.symbol for asset in universe.assets)

    def on_slice(
        self,
        market_slice: MarketSlice,
        indicators: Mapping[str, IndicatorSnapshot],
    ) -> Mapping[str, float]:
        targets: dict[str, float] = {}
        long_symbols: list[str] = []
        for symbol in self.symbols:
            snapshot = indicators.get(symbol)
            if snapshot is None:
                continue
            target = self.trend_strategy.target_position(snapshot)
            if target is None:
                continue
            targets[symbol] = float(target)
            if target == 1:
                long_symbols.append(symbol)
        if long_symbols:
            weight = 1.0 / len(long_symbols)
            for symbol in long_symbols:
                targets[symbol] = weight
        return targets


def build_portfolio_strategy(universe: UniverseSpec) -> PortfolioStrategy:
    if universe.strategy is None:
        return _EqualWeightStrategy(universe)

    name = universe.strategy.name.strip().lower()
    params = universe.strategy.params
    if name == "equal_weight":
        return _EqualWeightStrategy(universe)
    if name == "fixed_weights":
        _reject_unknown_params(params, {"weights"})
        raw_weights = params.get("weights")
        if not isinstance(raw_weights, Mapping):
            raise DataValidationError(
                "[strategy] clé 'weights' : un mapping est obligatoire pour fixed_weights."
            )
        normalized: dict[str, float] = {}
        for raw_symbol, weight in raw_weights.items():
            if not isinstance(raw_symbol, str) or not raw_symbol.strip():
                raise DataValidationError("[strategy] clé 'weights' : symbole invalide.")
            symbol = raw_symbol.strip().upper()
            if symbol in normalized:
                raise DataValidationError(
                    f"[strategy] clé 'weights' : symbole dupliqué '{symbol}'."
                )
            normalized[symbol] = weight
        normalize_target_weights(normalized, universe)
        return _FixedWeightsStrategy(normalized)
    if name == "sma_rsi":
        return _SmaRsiStrategy(universe)
    symbols = tuple(asset.symbol for asset in universe.assets)
    if name == "cross_sectional_momentum":
        return CrossSectionalMomentumStrategy(
            symbols,
            params,
            allow_short=universe.portfolio.allow_short,
        )
    if name == "inverse_volatility":
        return InverseVolatilityStrategy(symbols, params)
    raise DataValidationError(f"Stratégie '{name}' non supportée.")


@dataclass(slots=True)
class _AssetState:
    spec: AssetSpec
    last_close: float | None = None
    last_fx_rate: float | None = 1.0
    quantity: float = 0.0
    avg_entry_price: float = 0.0
    cost_basis: float = 0.0
    realized_pnl: float = 0.0
    total_fees: float = 0.0
    total_slippage_cost: float = 0.0
    traded_notional: float = 0.0
    fills_count: int = 0
    closed_positions_count: int = 0
    borrow_fees: float = 0.0
    indicators: IndicatorSuite | None = None


@dataclass(slots=True)
class _BuyOrder:
    symbol: str
    quantity: float
    market_price: float
    fill_price: float
    fee_rate: float

    def total_cost(self) -> float:
        return self.quantity * self.fill_price * (1.0 + self.fee_rate)


@dataclass(slots=True)
class _UniversalOrder:
    symbol: str
    side: str
    quantity: float
    market_price: float
    fill_price: float
    fee_rate: float
    fx_fee_rate: float
    reducing: bool

    def total_cost(self) -> float:
        return self.quantity * self.fill_price * (1.0 + self.fee_rate)


class _ReturnStats:
    __slots__ = ("count", "mean", "m2", "downside_squares")

    def __init__(self) -> None:
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.downside_squares = 0.0

    def update(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)
        downside = min(value, 0.0)
        self.downside_squares += downside * downside

    def sample_deviation(self) -> float | None:
        if self.count < 2:
            return None
        return sqrt(max(self.m2 / (self.count - 1), 0.0))

    def sharpe(self, periods_per_year: int) -> float | None:
        deviation = self.sample_deviation()
        if deviation is None or deviation == 0:
            return None
        return self.mean / deviation * sqrt(periods_per_year)

    def sortino(self, periods_per_year: int) -> float | None:
        if self.count == 0:
            return None
        downside_deviation = sqrt(self.downside_squares / self.count)
        if downside_deviation == 0:
            return None
        return self.mean / downside_deviation * sqrt(periods_per_year)

    def annualized_volatility(self, periods_per_year: int) -> float | None:
        deviation = self.sample_deviation()
        if deviation is None:
            return None
        return deviation * sqrt(periods_per_year)


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(child) for child in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _config_to_dict(universe: UniverseSpec) -> dict[str, Any]:
    strategy = None
    if universe.strategy is not None:
        strategy = {
            "name": universe.strategy.name,
            "params": _json_safe(universe.strategy.params),
        }
    return {
        "portfolio": asdict(universe.portfolio),
        "execution": asdict(universe.execution),
        "risk": asdict(universe.risk),
        "strategy": strategy,
        "assets": [
            {
                "symbol": asset.symbol,
                "path": str(asset.path),
                "currency": asset.currency,
                "fee_bps": asset.fee_bps,
                "slippage_bps": asset.slippage_bps,
            }
            for asset in universe.assets
        ],
        "benchmark": {
            "mode": universe.benchmark.mode,
            "symbol": universe.benchmark.symbol,
            "path": str(universe.benchmark.path) if universe.benchmark.path else None,
            "currency": universe.benchmark.currency,
        },
        "fx_rates": [
            {
                "base": pair.base,
                "quote": pair.quote,
                "path": str(pair.path),
            }
            for pair in universe.fx_rates
        ],
        "walk_forward": (
            asdict(universe.walk_forward)
            if universe.walk_forward is not None
            else None
        ),
    }


@dataclass(frozen=True, slots=True)
class _NavRecord:
    timestamp: datetime
    nav: float
    cash: float
    invested_value: float
    gross_exposure: float
    net_exposure: float
    cash_weight: float
    period_return: float | None
    drawdown: float
    cumulative_fees: float
    cumulative_borrow_fees: float
    cumulative_margin_interest: float
    cumulative_fx_fees: float


@dataclass(frozen=True, slots=True)
class _BenchmarkNavRecord:
    nav: float
    period_return: float | None
    drawdown: float


@dataclass(slots=True)
class _BenchmarkAssetState:
    spec: AssetSpec
    cash: float
    quantity: float = 0.0
    last_close: float | None = None
    last_fx_rate: float | None = 1.0
    invested: bool = False


class _BenchmarkEngine:
    def __init__(
        self,
        universe: UniverseSpec,
        stream: Iterator[PriceBar] | None,
        fx: FxConverter,
    ) -> None:
        self.universe = universe
        self.fx = fx
        self.mode = universe.benchmark.mode
        self.initial_cash = universe.portfolio.initial_cash
        self.states: dict[str, _BenchmarkAssetState] = {}
        self.stream = stream
        self.next_bar: PriceBar | None = None
        self.started = self.mode == "equal_weight"
        self.total_fees = 0.0
        self.total_slippage_cost = 0.0
        self.metrics = (
            ReturnMetricsAccumulator(
                self.initial_cash,
                universe.portfolio.periods_per_year,
                universe.portfolio.risk_free_rate,
            )
            if self.mode != "none"
            else None
        )
        if self.mode == "equal_weight":
            envelope = self.initial_cash / len(universe.assets)
            self.states = {
                asset.symbol: _BenchmarkAssetState(asset, envelope)
                for asset in universe.assets
            }
        elif self.mode == "asset":
            settings = universe.benchmark
            if not settings.symbol or not settings.path:
                raise DataValidationError("Benchmark asset : symbol et path sont obligatoires.")
            spec = AssetSpec(
                settings.symbol,
                settings.path,
                settings.currency or universe.portfolio.base_currency,
            )
            self.states[spec.symbol] = _BenchmarkAssetState(spec, self.initial_cash)
            if stream is None:
                raise DataValidationError("Benchmark asset : flux CSV manquant.")
            self.next_bar = next(stream, None)
        for state in self.states.values():
            fee_rate = universe.effective_fee_bps(state.spec) / 10_000.0
            if state.spec.currency != universe.portfolio.base_currency:
                fee_rate += universe.execution.fx_fee_bps / 10_000.0
            slippage_rate = universe.effective_slippage_bps(state.spec) / 10_000.0
            if not 0.0 <= fee_rate < 1.0 or not 0.0 <= slippage_rate < 1.0:
                raise DataValidationError(
                    f"Les frais et le slippage du benchmark {state.spec.symbol} doivent être < 10000 bps."
                )

        # Standalone benchmark bars can arrive between two portfolio slices. Use a
        # separate cursor so those bars cannot see quotes from the later slice.
        self._owns_fx = (
            self.mode == "asset"
            and next(iter(self.states.values())).spec.currency != universe.portfolio.base_currency
        )
        if self._owns_fx:
            self.fx = FxConverter(
                universe.portfolio.base_currency,
                universe.fx_rates,
                max_age_days=universe.execution.fx_max_age_days,
            )

    def close(self) -> None:
        if self._owns_fx:
            self.fx.close()

    def _fee_rates(self, state: _BenchmarkAssetState) -> tuple[float, float, float]:
        fee_rate = self.universe.effective_fee_bps(state.spec) / 10_000.0
        slippage_rate = self.universe.effective_slippage_bps(state.spec) / 10_000.0
        fx_fee_rate = (
            self.universe.execution.fx_fee_bps / 10_000.0
            if state.spec.currency != self.universe.portfolio.base_currency
            else 0.0
        )
        total_fee_rate = fee_rate + fx_fee_rate
        if not 0.0 <= total_fee_rate < 1.0 or not 0.0 <= slippage_rate < 1.0:
            raise DataValidationError(
                f"Les frais et le slippage du benchmark {state.spec.symbol} doivent être < 10000 bps."
            )
        return total_fee_rate, fx_fee_rate, slippage_rate

    def _invest(self, state: _BenchmarkAssetState, bar: PriceBar) -> bool:
        execution_rate = self.fx.execution_rate(state.spec.currency, bar.timestamp)
        if execution_rate is None:
            return False
        fee_rate, _, slippage_rate = self._fee_rates(state)
        open_base = bar.open * execution_rate
        fill_price = open_base * (1.0 + slippage_rate)
        quantity = state.cash / (fill_price * (1.0 + fee_rate))
        gross = quantity * fill_price
        fee = gross * fee_rate
        state.cash -= gross + fee
        if -1e-9 <= state.cash < 0.0:
            state.cash = 0.0
        if state.cash < 0.0:
            raise AssertionError("Enveloppe de benchmark négative.")
        state.quantity = quantity
        state.last_close = bar.close
        state.last_fx_rate = self.fx.mark_rate(state.spec.currency)
        state.invested = True
        self.total_fees += fee
        self.total_slippage_cost += abs(fill_price - open_base) * quantity
        return True

    def _close_all(self) -> None:
        for state in self.states.values():
            if state.quantity <= 0.0:
                continue
            if self.fx.mark_is_stale(state.spec.currency):
                raise DataValidationError(
                    f"Clôture du benchmark {state.spec.symbol} impossible : taux FX périmé."
                )
            if state.last_close is None or state.last_fx_rate is None:
                raise AssertionError("Clôture du benchmark sans prix.")
            fee_rate, _, slippage_rate = self._fee_rates(state)
            mark_base = state.last_close * state.last_fx_rate
            fill_price = mark_base * (1.0 - slippage_rate)
            quantity = state.quantity
            gross = quantity * fill_price
            fee = gross * fee_rate
            state.cash += gross - fee
            state.quantity = 0.0
            self.total_fees += fee
            self.total_slippage_cost += abs(fill_price - mark_base) * quantity

    def update(self, market_slice: MarketSlice, is_last: bool) -> None:
        if self.mode == "none":
            return
        if self.mode == "asset":
            state = next(iter(self.states.values()))
            while self.next_bar is not None and self.next_bar.timestamp <= market_slice.timestamp:
                bar = self.next_bar
                if self._owns_fx:
                    self.fx.advance_to(bar.timestamp)
                if not state.invested:
                    if self._invest(state, bar):
                        self.started = True
                else:
                    state.last_close = bar.close
                assert self.stream is not None
                self.next_bar = next(self.stream, None)
        else:
            for symbol, bar in market_slice.bars.items():
                state = self.states[symbol]
                if not state.invested:
                    self._invest(state, bar)
                else:
                    state.last_close = bar.close
        if self._owns_fx:
            self.fx.advance_to(market_slice.timestamp)
        for state in self.states.values():
            if state.invested:
                self.fx.warn_stale_mark(state.spec.currency)
                mark_rate = self.fx.mark_rate(state.spec.currency)
                if mark_rate is not None:
                    state.last_fx_rate = mark_rate
        if is_last and self.universe.portfolio.close_on_end:
            self._close_all()

    def record(self, timestamp: datetime) -> _BenchmarkNavRecord | None:
        if self.metrics is None or not self.started:
            return None
        nav = 0.0
        for state in self.states.values():
            nav += state.cash
            if state.quantity > 0.0:
                if state.last_close is None or state.last_fx_rate is None:
                    raise AssertionError("Valorisation du benchmark sans prix.")
                nav += state.quantity * state.last_close * state.last_fx_rate
        self.metrics.update(timestamp, nav)
        return _BenchmarkNavRecord(
            nav=nav,
            period_return=self.metrics.last_period_return,
            drawdown=self.metrics.current_drawdown,
        )

    def report(
        self,
        comparison: BenchmarkComparisonAccumulator,
        portfolio_total_return: float,
        portfolio_cagr: float | None,
    ) -> BenchmarkReport | None:
        if self.metrics is None:
            return None
        benchmark_cagr = self.metrics.cagr
        symbol = next(iter(self.states)) if self.mode == "asset" else None
        return BenchmarkReport(
            mode=self.mode,
            symbol=symbol,
            initial_cash=self.initial_cash,
            final_nav=self.metrics.final_nav,
            total_return=self.metrics.total_return,
            cagr=benchmark_cagr,
            volatility=self.metrics.volatility,
            sharpe=self.metrics.sharpe,
            sortino=self.metrics.sortino,
            max_drawdown=self.metrics.max_drawdown,
            calmar=self.metrics.calmar,
            total_fees=self.total_fees,
            total_slippage_cost=self.total_slippage_cost,
            excess_total_return=portfolio_total_return - self.metrics.total_return,
            excess_cagr=(
                portfolio_cagr - benchmark_cagr
                if portfolio_cagr is not None and benchmark_cagr is not None
                else None
            ),
            tracking_error=comparison.tracking_error,
            information_ratio=comparison.information_ratio,
            beta=comparison.beta,
        )


class PortfolioEngine:
    def __init__(
        self,
        universe: UniverseSpec,
        strategy: PortfolioStrategy,
        *,
        benchmark_stream: Iterator[PriceBar] | None = None,
        retain_fills: bool = True,
        equity_writer: Any = None,
        trades_writer: Any = None,
        fx_converter: FxConverter | None = None,
        nav_observer: Any = None,
    ) -> None:
        self.universe = universe
        self.strategy = strategy
        self.retain_fills = retain_fills
        self.equity_writer = equity_writer
        self.trades_writer = trades_writer
        self.nav_observer = nav_observer
        self._owns_fx = fx_converter is None
        self.fx = (
            fx_converter
            if fx_converter is not None
            else FxConverter(
                universe.portfolio.base_currency,
                universe.fx_rates,
                max_age_days=universe.execution.fx_max_age_days,
            )
        )
        self.legacy_execution = (
            not universe.portfolio.allow_short
            and all(
                asset.currency == universe.portfolio.base_currency
                for asset in universe.assets
            )
        )
        indicator_config = getattr(strategy, "indicator_config", None)
        self.states = {
            asset.symbol: _AssetState(
                spec=asset,
                last_fx_rate=(
                    1.0
                    if asset.currency == universe.portfolio.base_currency
                    else None
                ),
                indicators=IndicatorSuite(indicator_config) if indicator_config else None,
            )
            for asset in universe.assets
        }
        for state in self.states.values():
            fee_rate = self._fee_rate(state)
            slippage_rate = self._slippage_rate(state)
            if not 0.0 <= fee_rate < 1.0 or not 0.0 <= slippage_rate < 1.0:
                raise DataValidationError(
                    f"Les frais et le slippage de {state.spec.symbol} doivent être < 10000 bps."
                )

        self.cash = universe.portfolio.initial_cash
        self.pending_targets: dict[str, float] = {}
        self.last_rebalance_ts: datetime | None = None
        self.indicator_snapshots: dict[str, IndicatorSnapshot] = {}
        self.fills: list[Fill] = []
        self.fills_count = 0
        self.total_fees = 0.0
        self.total_slippage_cost = 0.0
        self.traded_notional = 0.0
        self.total_borrow_fees = 0.0
        self.total_margin_interest = 0.0
        self.total_fx_fees = 0.0
        self.stats = _ReturnStats()
        self.exit_metrics = ExitMetricsAccumulator()
        self.return_metrics = ReturnMetricsAccumulator(
            universe.portfolio.initial_cash,
            universe.portfolio.periods_per_year,
            universe.portfolio.risk_free_rate,
        )
        self.correlations = OnlineCorrelationMatrix(self.states)
        self.comparison = BenchmarkComparisonAccumulator(
            universe.portfolio.periods_per_year
        )
        self.benchmark = _BenchmarkEngine(universe, benchmark_stream, self.fx)
        self.rf_per_period = (
            universe.portfolio.risk_free_rate / universe.portfolio.periods_per_year
        )
        self.previous_nav: float | None = None
        self.last_nav = self.cash
        self.peak_nav = self.cash
        self.max_drawdown = 0.0
        self.nav_sum = 0.0
        self.gross_exposure_sum = 0.0
        self.net_exposure_sum = 0.0
        self.cash_weight_sum = 0.0
        self.bar_count = 0
        self.start: datetime | None = None
        self.end: datetime | None = None
        self.previous_slice_ts: datetime | None = None
        strategy_name = universe.strategy.name.lower() if universe.strategy else ""
        self.reason = "signal" if strategy_name == "sma_rsi" else "rebalance"

    def _fee_rate(self, state: _AssetState) -> float:
        return self.universe.effective_fee_bps(state.spec) / 10_000.0

    def _slippage_rate(self, state: _AssetState) -> float:
        return self.universe.effective_slippage_bps(state.spec) / 10_000.0

    def _normalize_cash(self) -> None:
        if not isfinite(self.cash):
            raise AssertionError(f"Invariant cash violé : {self.cash}.")
        if self.universe.portfolio.allow_short:
            return
        if -1e-9 <= self.cash < 0.0:
            self.cash = 0.0
        if self.cash < -1e-9:
            raise AssertionError(f"Invariant cash violé : {self.cash}.")

    def _record_fill(
        self,
        state: _AssetState,
        timestamp: datetime,
        side: str,
        quantity: float,
        market_price: float,
        fill_price: float,
        notional: float,
        fee: float,
        reason: str,
        realized_pnl: float | None = None,
        fx_fee: float = 0.0,
    ) -> None:
        slippage_cost = abs(fill_price - market_price) * quantity
        fill = Fill(
            timestamp=timestamp,
            symbol=state.spec.symbol,
            side=side,
            quantity=quantity,
            market_price=market_price,
            fill_price=fill_price,
            notional=notional,
            fee=fee,
            slippage_cost=slippage_cost,
            reason=reason,
        )
        if self.retain_fills:
            self.fills.append(fill)
        self.fills_count += 1
        state.fills_count += 1
        state.total_fees += fee
        state.total_slippage_cost += slippage_cost
        state.traded_notional += notional
        self.total_fees += fee
        self.total_slippage_cost += slippage_cost
        self.traded_notional += notional
        self.total_fx_fees += fx_fee
        if self.trades_writer is not None:
            self.trades_writer.writerow(
                (
                    fill.timestamp.isoformat(),
                    fill.symbol,
                    fill.side,
                    fill.quantity,
                    fill.market_price,
                    fill.fill_price,
                    fill.notional,
                    fill.fee,
                    fill.slippage_cost,
                    "" if realized_pnl is None else realized_pnl,
                    fill.reason,
                )
            )

    def _buy(
        self,
        state: _AssetState,
        quantity: float,
        market_price: float,
        timestamp: datetime,
        reason: str,
    ) -> None:
        """Prix moyen hors frais ; la base de coût inclut gross + fee comme backtest.py."""
        fee_rate = self._fee_rate(state)
        slippage_rate = self._slippage_rate(state)
        fill_price = market_price * (1.0 + slippage_rate)
        unit_cost = fill_price * (1.0 + fee_rate)
        affordable = max(0.0, self.cash) / unit_cost
        if self.universe.portfolio.allow_fractional:
            quantity = min(quantity, affordable)
        else:
            quantity = min(quantity, float(floor(affordable + 1e-12)))
        if quantity <= 0.0:
            return

        gross = quantity * fill_price
        fee = gross * fee_rate
        total_cost = gross + fee
        if self.universe.portfolio.allow_fractional and total_cost > self.cash:
            quantity = max(0.0, self.cash) / unit_cost
            gross = quantity * fill_price
            fee = gross * fee_rate
            total_cost = gross + fee
        while not self.universe.portfolio.allow_fractional and total_cost - self.cash > 1e-9:
            quantity -= 1.0
            if quantity <= 0.0:
                return
            gross = quantity * fill_price
            fee = gross * fee_rate
            total_cost = gross + fee
        if quantity <= 0.0:
            return

        previous_quantity = state.quantity
        new_quantity = previous_quantity + quantity
        state.avg_entry_price = (
            state.avg_entry_price * previous_quantity + fill_price * quantity
        ) / new_quantity
        state.cost_basis += total_cost
        state.quantity = new_quantity
        self.cash -= total_cost
        self._normalize_cash()
        self._record_fill(
            state,
            timestamp,
            "buy",
            quantity,
            market_price,
            fill_price,
            gross,
            fee,
            reason,
        )

    def _sell(
        self,
        state: _AssetState,
        quantity: float,
        market_price: float,
        timestamp: datetime,
        reason: str,
    ) -> None:
        quantity = min(quantity, state.quantity)
        if quantity <= 0.0:
            return
        fee_rate = self._fee_rate(state)
        slippage_rate = self._slippage_rate(state)
        fill_price = market_price * (1.0 - slippage_rate)
        gross = quantity * fill_price
        fee = gross * fee_rate
        net_proceeds = gross - fee
        previous_quantity = state.quantity
        removed_cost = state.cost_basis * quantity / previous_quantity
        fill_realized_pnl = net_proceeds - removed_cost
        state.realized_pnl += fill_realized_pnl
        self.exit_metrics.update(fill_realized_pnl)
        remaining = previous_quantity - quantity
        if remaining <= 1e-12:
            state.quantity = 0.0
            state.avg_entry_price = 0.0
            state.cost_basis = 0.0
            state.closed_positions_count += 1
        else:
            state.quantity = remaining
            state.cost_basis -= removed_cost
        self.cash += net_proceeds
        self._normalize_cash()
        self._record_fill(
            state,
            timestamp,
            "sell",
            quantity,
            market_price,
            fill_price,
            gross,
            fee,
            reason,
            fill_realized_pnl,
        )

    def _scale_buy_orders(self, orders: list[_BuyOrder]) -> None:
        total_cost = sum(order.total_cost() for order in orders)
        if total_cost <= self.cash or not orders:
            return
        scale = 0.0 if self.cash <= 0.0 else self.cash / total_cost
        fractional = self.universe.portfolio.allow_fractional
        for order in orders:
            if fractional:
                order.quantity *= scale
            else:
                order.quantity = float(floor(order.quantity * scale))

        total_cost = sum(order.total_cost() for order in orders)
        if fractional:
            for order in reversed(orders):
                excess = total_cost - self.cash
                if excess <= 0.0:
                    break
                unit_cost = order.fill_price * (1.0 + order.fee_rate)
                order.quantity = max(0.0, order.quantity - excess / unit_cost)
                total_cost = sum(candidate.total_cost() for candidate in orders)
        else:
            while total_cost - self.cash > 1e-9:
                candidates = [order for order in orders if order.quantity > 0.0]
                if not candidates:
                    break
                candidates[-1].quantity -= 1.0
                total_cost = sum(order.total_cost() for order in orders)

    def _execute_pending(self, market_slice: MarketSlice) -> None:
        if not self.pending_targets:
            return
        bars = market_slice.bars
        if self.universe.portfolio.missing_order_policy == "drop":
            for symbol in list(self.pending_targets):
                if symbol not in bars:
                    self.pending_targets.pop(symbol, None)

        executable = sorted(symbol for symbol in self.pending_targets if symbol in bars)
        if not executable:
            return

        exec_nav = self.cash
        for symbol, state in self.states.items():
            if state.quantity == 0.0:
                continue
            bar = bars.get(symbol)
            price = bar.open if bar is not None else state.last_close
            if price is not None:
                exec_nav += state.quantity * price

        sells: list[tuple[str, float]] = []
        buys: list[_BuyOrder] = []
        for symbol in executable:
            state = self.states[symbol]
            target_weight = self.pending_targets[symbol]
            open_price = bars[symbol].open
            current_value = state.quantity * open_price
            current_weight = current_value / exec_nav if exec_nav > 0.0 else 0.0
            if passes_rebalance_threshold(
                symbol,
                target_weight,
                current_weight,
                state.quantity,
                self.universe.risk.rebalance_threshold,
            ):
                target_value = exec_nav * target_weight
                delta = target_value - current_value
                fee_rate = self._fee_rate(state)
                slippage_rate = self._slippage_rate(state)
                if delta < 0.0 and state.quantity > 0.0:
                    fill_price = open_price * (1.0 - slippage_rate)
                    if target_weight == 0.0:
                        raw_quantity = state.quantity
                    else:
                        raw_quantity = (current_value - target_value) / fill_price
                    quantity = quantize_order_qty(
                        raw_quantity,
                        self.universe.portfolio.allow_fractional,
                    )
                    quantity = min(state.quantity, max(0.0, quantity))
                    if quantity > 0.0:
                        sells.append((symbol, quantity))
                elif delta > 0.0:
                    fill_price = open_price * (1.0 + slippage_rate)
                    raw_quantity = delta / (fill_price * (1.0 + fee_rate))
                    quantity = quantize_order_qty(
                        raw_quantity,
                        self.universe.portfolio.allow_fractional,
                    )
                    if quantity > 0.0:
                        buys.append(
                            _BuyOrder(
                                symbol=symbol,
                                quantity=quantity,
                                market_price=open_price,
                                fill_price=fill_price,
                                fee_rate=fee_rate,
                            )
                        )
            self.pending_targets.pop(symbol, None)

        for symbol, quantity in sells:
            self._sell(
                self.states[symbol],
                quantity,
                bars[symbol].open,
                market_slice.timestamp,
                self.reason,
            )

        self._scale_buy_orders(buys)
        for order in buys:
            self._buy(
                self.states[order.symbol],
                order.quantity,
                order.market_price,
                market_slice.timestamp,
                self.reason,
            )

    def _mark_base(self, state: _AssetState) -> float | None:
        if state.last_close is None or state.last_fx_rate is None:
            return None
        return state.last_close * state.last_fx_rate

    def _accrue_financing(self, current_ts: datetime, previous_ts: datetime) -> None:
        if not self.universe.portfolio.allow_short:
            return
        dt_years = (current_ts - previous_ts).total_seconds() / (365.0 * 86400.0)
        if dt_years <= 0.0:
            return
        borrow_rate = self.universe.portfolio.borrow_rate_annual
        for state in self.states.values():
            if state.quantity >= 0.0 or borrow_rate == 0.0:
                continue
            mark_base = self._mark_base(state)
            if mark_base is None:
                continue
            fee = (
                abs(state.quantity * mark_base)
                * borrow_rate
                * dt_years
            )
            self.cash -= fee
            state.borrow_fees += fee
            self.total_borrow_fees += fee
        margin_rate = self.universe.portfolio.margin_rate_annual
        if self.cash < 0.0 and margin_rate > 0.0:
            interest = abs(self.cash) * margin_rate * dt_years
            self.cash -= interest
            self.total_margin_interest += interest
        self._normalize_cash()

    def _universal_fee_rates(
        self,
        state: _AssetState,
    ) -> tuple[float, float, float]:
        fx_fee_rate = (
            self.universe.execution.fx_fee_bps / 10_000.0
            if state.spec.currency != self.universe.portfolio.base_currency
            else 0.0
        )
        fee_rate = self._fee_rate(state) + fx_fee_rate
        slippage_rate = self._slippage_rate(state)
        if not 0.0 <= fee_rate < 1.0 or not 0.0 <= slippage_rate < 1.0:
            raise DataValidationError(
                f"Les frais et le slippage de {state.spec.symbol} doivent être < 10000 bps."
            )
        return fee_rate, fx_fee_rate, slippage_rate

    def _execute_universal_leg(
        self,
        state: _AssetState,
        order: _UniversalOrder,
        timestamp: datetime,
        reason: str,
    ) -> None:
        quantity = order.quantity
        if quantity <= 0.0:
            return
        previous_quantity = state.quantity
        gross = quantity * order.fill_price
        fee = gross * order.fee_rate
        fx_fee = gross * order.fx_fee_rate
        cash_flow = -(gross + fee) if order.side == "buy" else gross - fee
        reducing = (
            previous_quantity > 0.0 and order.side == "sell"
        ) or (
            previous_quantity < 0.0 and order.side == "buy"
        )
        realized_for_csv: float | None = None
        if reducing:
            if quantity > abs(previous_quantity) + 1e-12:
                raise AssertionError("Une jambe réductrice dépasse la position.")
            removed_cost = state.cost_basis * quantity / abs(previous_quantity)
            realized = cash_flow - removed_cost
            state.realized_pnl += realized
            state.cost_basis -= removed_cost
            self.exit_metrics.update(realized)
            realized_for_csv = realized
            remaining = (
                previous_quantity + quantity
                if order.side == "buy"
                else previous_quantity - quantity
            )
            if abs(remaining) <= 1e-12:
                state.quantity = 0.0
                state.avg_entry_price = 0.0
                state.cost_basis = 0.0
                state.closed_positions_count += 1
            else:
                state.quantity = remaining
        else:
            state.cost_basis -= cash_flow
            new_absolute_quantity = abs(previous_quantity) + quantity
            state.avg_entry_price = (
                state.avg_entry_price * abs(previous_quantity)
                + order.fill_price * quantity
            ) / new_absolute_quantity
            state.quantity = (
                previous_quantity + quantity
                if order.side == "buy"
                else previous_quantity - quantity
            )
        self.cash += cash_flow
        self._normalize_cash()
        self._record_fill(
            state,
            timestamp,
            order.side,
            quantity,
            order.market_price,
            order.fill_price,
            gross,
            fee,
            reason,
            realized_for_csv,
            fx_fee,
        )

    def _execution_prices(self, market_slice: MarketSlice) -> dict[str, float]:
        prices: dict[str, float] = {}
        for symbol, bar in market_slice.bars.items():
            if symbol not in self.states:
                raise DataValidationError(f"Symbole absent de l’univers : {symbol}.")
            state = self.states[symbol]
            rate = self.fx.execution_rate(state.spec.currency, market_slice.timestamp)
            if rate is not None:
                prices[symbol] = bar.open * rate
        return prices

    def _execute_pending_universal(self, market_slice: MarketSlice) -> None:
        if not self.pending_targets:
            return
        prices = self._execution_prices(market_slice)
        if self.universe.portfolio.missing_order_policy == "drop":
            for symbol in list(self.pending_targets):
                if symbol not in market_slice.bars or symbol not in prices:
                    self.pending_targets.pop(symbol, None)
        executable = sorted(
            symbol
            for symbol in self.pending_targets
            if symbol in market_slice.bars and symbol in prices
        )
        if not executable:
            return

        exec_nav = self.cash
        for symbol, state in self.states.items():
            if state.quantity == 0.0:
                continue
            price = prices.get(symbol)
            if price is None:
                price = self._mark_base(state)
            if price is not None:
                exec_nav += state.quantity * price

        reducing: list[_UniversalOrder] = []
        increasing: list[_UniversalOrder] = []
        for symbol in executable:
            state = self.states[symbol]
            target_weight = self.pending_targets[symbol]
            open_base = prices[symbol]
            current_value = state.quantity * open_base
            current_weight = current_value / exec_nav if exec_nav > 0.0 else 0.0
            if passes_rebalance_threshold(
                symbol,
                target_weight,
                current_weight,
                state.quantity,
                self.universe.risk.rebalance_threshold,
            ):
                fee_rate, fx_fee_rate, slippage_rate = self._universal_fee_rates(state)
                target_value = exec_nav * target_weight
                previous_quantity = state.quantity

                def append_order(side: str, quantity: float, is_reducing: bool) -> None:
                    if quantity <= 0.0:
                        return
                    fill_price = open_base * (
                        1.0 + slippage_rate
                        if side == "buy"
                        else 1.0 - slippage_rate
                    )
                    order = _UniversalOrder(
                        symbol=symbol,
                        side=side,
                        quantity=quantity,
                        market_price=open_base,
                        fill_price=fill_price,
                        fee_rate=fee_rate,
                        fx_fee_rate=fx_fee_rate,
                        reducing=is_reducing,
                    )
                    (reducing if is_reducing else increasing).append(order)

                if target_weight == 0.0 and previous_quantity != 0.0:
                    append_order(
                        "sell" if previous_quantity > 0.0 else "buy",
                        abs(previous_quantity),
                        True,
                    )
                elif previous_quantity * target_weight < 0.0:
                    append_order(
                        "sell" if previous_quantity > 0.0 else "buy",
                        abs(previous_quantity),
                        True,
                    )
                    side = "buy" if target_weight > 0.0 else "sell"
                    fill_price = open_base * (
                        1.0 + slippage_rate
                        if side == "buy"
                        else 1.0 - slippage_rate
                    )
                    raw_quantity = abs(target_value) / (
                        fill_price * (1.0 + fee_rate)
                        if side == "buy"
                        else fill_price
                    )
                    quantity = abs(
                        quantize_order_qty(
                            raw_quantity,
                            self.universe.portfolio.allow_fractional,
                        )
                    )
                    append_order(side, quantity, False)
                else:
                    delta = target_value - current_value
                    side = "buy" if delta > 0.0 else "sell"
                    if delta != 0.0:
                        fill_price = open_base * (
                            1.0 + slippage_rate
                            if side == "buy"
                            else 1.0 - slippage_rate
                        )
                        raw_quantity = abs(delta) / (
                            fill_price * (1.0 + fee_rate)
                            if side == "buy"
                            else fill_price
                        )
                        quantity = abs(
                            quantize_order_qty(
                                raw_quantity,
                                self.universe.portfolio.allow_fractional,
                            )
                        )
                        is_reducing = (
                            previous_quantity > 0.0 and side == "sell"
                        ) or (
                            previous_quantity < 0.0 and side == "buy"
                        )
                        if is_reducing:
                            quantity = min(quantity, abs(previous_quantity))
                        append_order(side, quantity, is_reducing)
            self.pending_targets.pop(symbol, None)

        for order in sorted(reducing, key=lambda candidate: candidate.symbol):
            self._execute_universal_leg(
                self.states[order.symbol],
                order,
                market_slice.timestamp,
                self.reason,
            )
        if self.universe.portfolio.allow_short:
            self._scale_universal_risk(increasing, market_slice)
        else:
            self._scale_buy_orders(increasing)
        for order in sorted(increasing, key=lambda candidate: candidate.symbol):
            self._execute_universal_leg(
                self.states[order.symbol],
                order,
                market_slice.timestamp,
                self.reason,
            )

    def _scale_universal_risk(
        self,
        orders: list[_UniversalOrder],
        market_slice: MarketSlice,
    ) -> None:
        if not orders:
            return
        prices = self._execution_prices(market_slice)
        nav = self.cash
        current_gross = 0.0
        for symbol, state in self.states.items():
            if state.quantity == 0.0:
                continue
            price = prices.get(symbol)
            if price is None:
                price = self._mark_base(state)
            if price is None:
                raise AssertionError(f"Prix de marking manquant pour {symbol}.")
            value = state.quantity * price
            nav += value
            current_gross += abs(value)
        if nav <= 0.0:
            for order in orders:
                order.quantity = 0.0
            return
        budget = nav * self.universe.risk.max_gross_exposure * (
            1.0 - self.universe.execution.cash_buffer
        )
        added_gross = sum(order.total_cost() for order in orders)
        if current_gross + added_gross <= budget:
            return
        available = max(0.0, budget - current_gross)
        scale = available / added_gross if added_gross > 0.0 else 0.0
        fractional = self.universe.portfolio.allow_fractional
        for order in orders:
            if fractional:
                order.quantity *= scale
            else:
                order.quantity = float(floor(order.quantity * scale + 1e-12))
        while sum(order.total_cost() for order in orders) > available + 1e-9:
            candidates = [order for order in orders if order.quantity > 0.0]
            if not candidates:
                break
            order = candidates[-1]
            if fractional:
                excess = sum(candidate.total_cost() for candidate in orders) - available
                unit_cost = order.fill_price * (1.0 + order.fee_rate)
                order.quantity = max(0.0, order.quantity - excess / unit_cost)
            else:
                order.quantity -= 1.0

    def _close_positions_universal(self, market_slice: MarketSlice) -> None:
        for symbol in sorted(self.states):
            state = self.states[symbol]
            if state.quantity == 0.0:
                continue
            if self.fx.mark_is_stale(state.spec.currency):
                raise DataValidationError(
                    f"Clôture de {symbol} impossible : taux FX périmé."
                )
            mark_base = self._mark_base(state)
            if mark_base is None:
                raise AssertionError(f"Clôture impossible sans prix pour {symbol}.")
            fee_rate, fx_fee_rate, slippage_rate = self._universal_fee_rates(state)
            side = "sell" if state.quantity > 0.0 else "buy"
            order = _UniversalOrder(
                symbol=symbol,
                side=side,
                quantity=abs(state.quantity),
                market_price=mark_base,
                fill_price=mark_base * (
                    1.0 + slippage_rate
                    if side == "buy"
                    else 1.0 - slippage_rate
                ),
                fee_rate=fee_rate,
                fx_fee_rate=fx_fee_rate,
                reducing=True,
            )
            self._execute_universal_leg(
                state,
                order,
                market_slice.timestamp,
                "close_on_end",
            )
        self._normalize_cash()

    def _update_indicators(
        self,
        market_slice: MarketSlice,
    ) -> Mapping[str, IndicatorSnapshot]:
        for symbol, bar in market_slice.bars.items():
            if symbol not in self.states:
                raise DataValidationError(f"Symbole absent de l’univers : {symbol}.")
            state = self.states[symbol]
            state.last_close = bar.close
            if state.indicators is not None:
                self.indicator_snapshots[symbol] = state.indicators.update(bar)
        for state in self.states.values():
            if state.quantity != 0.0:
                self.fx.warn_stale_mark(state.spec.currency)
            mark_rate = self.fx.mark_rate(state.spec.currency)
            if mark_rate is not None:
                state.last_fx_rate = mark_rate
        return dict(self.indicator_snapshots)

    def _record_nav(self, timestamp: datetime) -> _NavRecord:
        self._normalize_cash()
        invested_value = 0.0
        gross_value = 0.0
        for state in self.states.values():
            if state.quantity == 0.0:
                continue
            mark_base = self._mark_base(state)
            if mark_base is None:
                raise AssertionError(f"Prix de marking manquant pour {state.spec.symbol}.")
            value = state.quantity * mark_base
            invested_value += value
            gross_value += abs(value)
        nav = self.cash + invested_value
        if not isfinite(nav):
            raise AssertionError(f"NAV non finie : {nav}.")
        if abs(nav - (self.cash + invested_value)) > 1e-6 * max(1.0, abs(nav)):
            raise AssertionError("Invariant NAV / cash / positions violé.")

        if self.previous_nav is not None and self.previous_nav > 0.0:
            periodic_return = nav / self.previous_nav - 1.0
            self.stats.update(periodic_return - self.rf_per_period)
        self.peak_nav = max(self.peak_nav, nav)
        if self.peak_nav > 0.0:
            drawdown = (self.peak_nav - nav) / self.peak_nav
            self.max_drawdown = max(self.max_drawdown, drawdown)

        gross_exposure = gross_value / nav if nav > 0.0 else 0.0
        net_exposure = invested_value / nav if nav > 0.0 else 0.0
        cash_weight = self.cash / nav if nav > 0.0 else 0.0
        self.gross_exposure_sum += gross_exposure
        self.net_exposure_sum += net_exposure
        self.cash_weight_sum += cash_weight
        self.nav_sum += nav
        self.bar_count += 1
        self.return_metrics.update(timestamp, nav, gross_exposure, cash_weight)
        self.previous_nav = nav
        self.last_nav = nav
        return _NavRecord(
            timestamp=timestamp,
            nav=nav,
            cash=self.cash,
            invested_value=invested_value,
            gross_exposure=gross_exposure,
            net_exposure=net_exposure,
            cash_weight=cash_weight,
            period_return=self.return_metrics.last_period_return,
            drawdown=self.return_metrics.current_drawdown,
            cumulative_fees=self.total_fees,
            cumulative_borrow_fees=self.total_borrow_fees,
            cumulative_margin_interest=self.total_margin_interest,
            cumulative_fx_fees=self.total_fx_fees,
        )

    def _close_positions(self, market_slice: MarketSlice) -> None:
        for symbol in sorted(self.states):
            state = self.states[symbol]
            if state.quantity <= 0.0:
                continue
            if state.last_close is None:
                raise AssertionError(f"Clôture impossible sans prix pour {symbol}.")
            self._sell(
                state,
                state.quantity,
                state.last_close,
                market_slice.timestamp,
                "close_on_end",
            )
        self._normalize_cash()

    def _run(self, slices: Iterable[MarketSlice]) -> PortfolioResult:
        iterator = iter(slices)
        current = next(iterator, None)
        while current is not None:
            following = next(iterator, None)
            is_last = following is None
            if self.end is not None and current.timestamp <= self.end:
                raise DataValidationError(
                    "Les tranches doivent avoir des horodatages strictement croissants."
                )
            if self.start is None:
                self.start = current.timestamp
            self.end = current.timestamp

            if self.previous_slice_ts is not None:
                self._accrue_financing(current.timestamp, self.previous_slice_ts)
            self.fx.advance_to(current.timestamp)
            if self.legacy_execution:
                self._execute_pending(current)
            else:
                self._execute_pending_universal(current)
            indicators = self._update_indicators(current)
            self.correlations.update(self.bar_count, current.bars)
            self.benchmark.update(current, is_last)
            if is_last and self.universe.portfolio.close_on_end:
                if self.legacy_execution:
                    self._close_positions(current)
                else:
                    self._close_positions_universal(current)
            nav_record = self._record_nav(current.timestamp)
            benchmark_record = self.benchmark.record(current.timestamp)
            self.comparison.start(current.timestamp)
            if (
                nav_record.period_return is not None
                and benchmark_record is not None
                and benchmark_record.period_return is not None
            ):
                self.comparison.update(
                    nav_record.period_return,
                    benchmark_record.period_return,
                    current.timestamp,
                )
            if self.nav_observer is not None:
                self.nav_observer(nav_record, benchmark_record)

            raw_targets = self.strategy.on_slice(current, indicators)
            if not (is_last and self.universe.portfolio.close_on_end):
                if raw_targets is not None and should_rebalance(
                    current.timestamp,
                    self.last_rebalance_ts,
                    self.universe.risk.rebalance_schedule,
                ):
                    normalized = normalize_target_weights(raw_targets, self.universe)
                    self.pending_targets.update(normalized)
                    self.last_rebalance_ts = current.timestamp
            if self.equity_writer is not None:
                _write_equity_row(
                    self.equity_writer,
                    nav_record,
                    benchmark_record,
                )
            self.previous_slice_ts = current.timestamp
            current = following
        return self._build_result()

    def run(self, slices: Iterable[MarketSlice]) -> PortfolioResult:
        try:
            return self._run(slices)
        finally:
            self.benchmark.close()
            if self._owns_fx:
                self.fx.close()

    def _build_result(self) -> PortfolioResult:
        final_nav = self.last_nav if self.bar_count else self.universe.portfolio.initial_cash
        initial_cash = self.universe.portfolio.initial_cash
        total_return = final_nav / initial_cash - 1.0 if initial_cash > 0.0 else 0.0
        cagr: float | None = None
        if (
            self.start is not None
            and self.end is not None
            and self.end > self.start
            and final_nav > 0.0
        ):
            elapsed_years = (self.end - self.start).total_seconds() / 31_557_600.0
            cagr = (final_nav / initial_cash) ** (1.0 / elapsed_years) - 1.0

        final_positions: list[PositionSnapshot] = []
        assets: list[AssetReport] = []
        for symbol, state in self.states.items():
            mark_base = self._mark_base(state)
            mark_price = mark_base if mark_base is not None else 0.0
            market_value = state.quantity * mark_price
            unrealized_pnl = (
                market_value - state.cost_basis
                if state.quantity != 0.0
                else 0.0
            )
            total_pnl = state.realized_pnl + unrealized_pnl
            assets.append(
                AssetReport(
                    symbol=symbol,
                    final_quantity=state.quantity,
                    avg_entry_price=state.avg_entry_price,
                    last_close=mark_price,
                    market_value=market_value,
                    realized_pnl=state.realized_pnl,
                    unrealized_pnl=unrealized_pnl,
                    total_fees=state.total_fees,
                    total_slippage_cost=state.total_slippage_cost,
                    fills_count=state.fills_count,
                    traded_notional=state.traded_notional,
                    pnl_contribution_pct=(
                        total_pnl / initial_cash if initial_cash > 0.0 else 0.0
                    ),
                    currency=state.spec.currency,
                    last_fx_rate=state.last_fx_rate,
                    last_close_local=state.last_close,
                    borrow_fees=state.borrow_fees,
                )
            )
            if state.quantity != 0.0:
                final_positions.append(
                    PositionSnapshot(
                        symbol=symbol,
                        quantity=state.quantity,
                        avg_entry_price=state.avg_entry_price,
                        mark_price=mark_price,
                        market_value=market_value,
                        weight=market_value / final_nav if final_nav != 0.0 else 0.0,
                        unrealized_pnl=unrealized_pnl,
                        realized_pnl=state.realized_pnl,
                        currency=state.spec.currency,
                        last_fx_rate=state.last_fx_rate,
                        last_close_local=state.last_close,
                        borrow_fees=state.borrow_fees,
                    )
                )

        periods_per_year = self.universe.portfolio.periods_per_year
        average_nav = self.nav_sum / self.bar_count if self.bar_count else 0.0
        turnover = self.traded_notional / average_nav if average_nav > 0.0 else 0.0
        return PortfolioResult(
            config=_config_to_dict(self.universe),
            initial_cash=initial_cash,
            final_cash=self.cash,
            final_nav=final_nav,
            total_return=total_return,
            cagr=cagr,
            volatility=self.stats.annualized_volatility(periods_per_year),
            sharpe=self.stats.sharpe(periods_per_year),
            sortino=self.stats.sortino(periods_per_year),
            max_drawdown=self.max_drawdown,
            avg_gross_exposure=(
                self.gross_exposure_sum / self.bar_count if self.bar_count else 0.0
            ),
            avg_net_exposure=(
                self.net_exposure_sum / self.bar_count if self.bar_count else 0.0
            ),
            avg_cash_weight=self.cash_weight_sum / self.bar_count if self.bar_count else 0.0,
            turnover=turnover,
            total_fees=self.total_fees,
            total_slippage_cost=self.total_slippage_cost,
            total_borrow_fees=self.total_borrow_fees,
            total_margin_interest=self.total_margin_interest,
            total_fx_fees=self.total_fx_fees,
            fills_count=self.fills_count,
            closed_positions_count=sum(
                state.closed_positions_count for state in self.states.values()
            ),
            final_positions=tuple(final_positions),
            assets=tuple(assets),
            fills=tuple(self.fills),
            start=self.start,
            end=self.end,
            bar_count=self.bar_count,
            calmar=self.return_metrics.calmar,
            max_drawdown_duration_bars=(
                self.return_metrics.max_drawdown_duration_bars
            ),
            annualized_turnover=self.return_metrics.annualized_turnover(
                self.traded_notional
            ),
            exits_count=self.exit_metrics.exits_count,
            win_rate=self.exit_metrics.win_rate,
            profit_factor=self.exit_metrics.profit_factor,
            avg_win=self.exit_metrics.avg_win,
            avg_loss=self.exit_metrics.avg_loss,
            expectancy_per_exit=self.exit_metrics.expectancy_per_exit,
            max_consecutive_losses=self.exit_metrics.max_consecutive_losses,
            correlation_matrix=self.correlations.correlation_matrix(),
            benchmark=self.benchmark.report(
                self.comparison,
                total_return,
                cagr,
            ),
        )


def _write_equity_row(
    writer: Any,
    nav_record: _NavRecord,
    benchmark_record: _BenchmarkNavRecord | None,
) -> None:
    writer.writerow(
        (
            nav_record.timestamp.isoformat(),
            nav_record.nav,
            nav_record.cash,
            nav_record.invested_value,
            nav_record.gross_exposure,
            nav_record.cash_weight,
            "" if nav_record.period_return is None else nav_record.period_return,
            nav_record.drawdown,
            nav_record.cumulative_fees,
            "" if benchmark_record is None else benchmark_record.nav,
            (
                ""
                if benchmark_record is None or benchmark_record.period_return is None
                else benchmark_record.period_return
            ),
            "" if benchmark_record is None else benchmark_record.drawdown,
            nav_record.net_exposure,
            nav_record.cumulative_borrow_fees,
            nav_record.cumulative_margin_interest,
            nav_record.cumulative_fx_fees,
        )
    )


_EQUITY_CSV_HEADER = (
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
)
_TRADES_CSV_HEADER = (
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
)


def _execute_portfolio(
    universe: UniverseSpec,
    strategy: PortfolioStrategy | None = None,
    slices: Iterable[MarketSlice] | None = None,
    *,
    equity_csv_path: str | Path | None = None,
    trades_csv_path: str | Path | None = None,
    retain_fills: bool = True,
    initial_cash_override: float | None = None,
    nav_observer: Any = None,
) -> PortfolioResult:
    if initial_cash_override is not None:
        if (
            isinstance(initial_cash_override, bool)
            or not isinstance(initial_cash_override, (int, float))
            or not isfinite(initial_cash_override)
            or initial_cash_override <= 0.0
        ):
            raise DataValidationError("initial_cash_override doit être fini et > 0.")
        universe = replace(
            universe,
            portfolio=replace(
                universe.portfolio,
                initial_cash=float(initial_cash_override),
            ),
        )
    selected_strategy = strategy or build_portfolio_strategy(universe)
    with ExitStack() as stack:
        equity_writer = None
        trades_writer = None
        if equity_csv_path is not None:
            handle = stack.enter_context(
                Path(equity_csv_path).open("w", encoding="utf-8", newline="")
            )
            equity_writer = csv.writer(handle, lineterminator="\n")
            equity_writer.writerow(_EQUITY_CSV_HEADER)
        if trades_csv_path is not None:
            handle = stack.enter_context(
                Path(trades_csv_path).open("w", encoding="utf-8", newline="")
            )
            trades_writer = csv.writer(handle, lineterminator="\n")
            trades_writer.writerow(_TRADES_CSV_HEADER)

        benchmark_stream: Iterator[PriceBar] | None = None
        if universe.benchmark.mode == "asset":
            benchmark_path = universe.benchmark.path
            if benchmark_path is None:
                raise DataValidationError("Benchmark asset : path est obligatoire.")
            handle = stack.enter_context(
                benchmark_path.open("r", encoding="utf-8-sig", newline="")
            )
            benchmark_stream = _read_bars(handle, allow_empty=True)
        selected_slices = (
            iter_asset_slices(universe.assets, universe.portfolio.calendar_mode)
            if slices is None
            else slices
        )
        close_slices = getattr(selected_slices, "close", None)
        if close_slices is not None:
            stack.callback(close_slices)
        fx_converter = FxConverter(
            universe.portfolio.base_currency,
            universe.fx_rates,
            stack,
            max_age_days=universe.execution.fx_max_age_days,
        )
        engine = PortfolioEngine(
            universe,
            selected_strategy,
            benchmark_stream=benchmark_stream,
            retain_fills=retain_fills,
            equity_writer=equity_writer,
            trades_writer=trades_writer,
            fx_converter=fx_converter,
            nav_observer=nav_observer,
        )
        return engine.run(selected_slices)


def run_portfolio(
    universe: UniverseSpec,
    strategy: PortfolioStrategy | None = None,
    slices: Iterable[MarketSlice] | None = None,
    *,
    equity_csv_path: str | Path | None = None,
    trades_csv_path: str | Path | None = None,
    retain_fills: bool = True,
    initial_cash_override: float | None = None,
) -> PortfolioResult:
    """Turnover two-way ; les jambes sans PnL réalisé ont une cellule CSV vide."""
    return _execute_portfolio(
        universe,
        strategy,
        slices,
        equity_csv_path=equity_csv_path,
        trades_csv_path=trades_csv_path,
        retain_fills=retain_fills,
        initial_cash_override=initial_cash_override,
    )
