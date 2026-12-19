from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime
from math import floor, isfinite, sqrt
from pathlib import Path
from typing import Any, Protocol

from .data import DataValidationError, iter_asset_slices
from .indicators import IndicatorConfig, IndicatorSnapshot, IndicatorSuite
from .models import (
    AssetReport,
    AssetSpec,
    Fill,
    MarketSlice,
    PortfolioResult,
    PositionSnapshot,
)
from .risk import (
    normalize_target_weights,
    passes_rebalance_threshold,
    quantize_order_qty,
    should_rebalance,
)
from .strategy import TrendStrategy
from .universe import UniverseSpec


class PortfolioStrategy(Protocol):
    def on_slice(
        self,
        market_slice: MarketSlice,
        indicators: Mapping[str, IndicatorSnapshot],
    ) -> Mapping[str, float] | None:
        ...


def _param_int(params: Mapping[str, Any], name: str, default: int) -> int:
    value = params.get(name, default)
    if type(value) is not int:
        raise DataValidationError(f"[strategy] clé '{name}' : doit être un entier.")
    return value


def _param_float(params: Mapping[str, Any], name: str, default: float) -> float:
    value = params.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DataValidationError(f"[strategy] clé '{name}' : doit être un nombre.")
    try:
        normalized = float(value)
    except OverflowError as exc:
        raise DataValidationError(f"[strategy] clé '{name}' : doit être fini.") from exc
    if not isfinite(normalized):
        raise DataValidationError(f"[strategy] clé '{name}' : doit être fini.")
    return normalized


def _param_bool(params: Mapping[str, Any], name: str, default: bool) -> bool:
    value = params.get(name, default)
    if type(value) is not bool:
        raise DataValidationError(f"[strategy] clé '{name}' : doit être un booléen.")
    return value


class _EqualWeightStrategy:
    def __init__(self, universe: UniverseSpec) -> None:
        self.symbols = tuple(asset.symbol for asset in universe.assets)
        params = universe.strategy.params if universe.strategy else {}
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
    if universe.portfolio.allow_short:
        raise DataValidationError("allow_short=true n’est pas encore supporté dans le Lot 2.")
    if universe.strategy is None:
        return _EqualWeightStrategy(universe)

    name = universe.strategy.name.strip().lower()
    params = universe.strategy.params
    if name == "equal_weight":
        return _EqualWeightStrategy(universe)
    if name == "fixed_weights":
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
    raise DataValidationError(f"Stratégie '{name}' non supportée dans le Lot 2.")


@dataclass(slots=True)
class _AssetState:
    spec: AssetSpec
    last_close: float | None = None
    quantity: float = 0.0
    avg_entry_price: float = 0.0
    cost_basis: float = 0.0
    realized_pnl: float = 0.0
    total_fees: float = 0.0
    total_slippage_cost: float = 0.0
    traded_notional: float = 0.0
    fills_count: int = 0
    closed_positions_count: int = 0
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
    }


class PortfolioEngine:
    def __init__(self, universe: UniverseSpec, strategy: PortfolioStrategy) -> None:
        if universe.portfolio.allow_short:
            raise DataValidationError("allow_short=true n’est pas encore supporté dans le Lot 2.")
        self.universe = universe
        self.strategy = strategy
        indicator_config = getattr(strategy, "indicator_config", None)
        self.states = {
            asset.symbol: _AssetState(
                spec=asset,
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
        self.total_fees = 0.0
        self.total_slippage_cost = 0.0
        self.traded_notional = 0.0
        self.stats = _ReturnStats()
        self.rf_per_period = (
            universe.portfolio.risk_free_rate / universe.portfolio.periods_per_year
        )
        self.previous_nav: float | None = None
        self.last_nav = self.cash
        self.peak_nav = self.cash
        self.max_drawdown = 0.0
        self.nav_sum = 0.0
        self.gross_exposure_sum = 0.0
        self.cash_weight_sum = 0.0
        self.bar_count = 0
        self.start: datetime | None = None
        self.end: datetime | None = None
        strategy_name = universe.strategy.name.lower() if universe.strategy else ""
        self.reason = "signal" if strategy_name == "sma_rsi" else "rebalance"

    def _fee_rate(self, state: _AssetState) -> float:
        return self.universe.effective_fee_bps(state.spec) / 10_000.0

    def _slippage_rate(self, state: _AssetState) -> float:
        return self.universe.effective_slippage_bps(state.spec) / 10_000.0

    def _normalize_cash(self) -> None:
        if -1e-9 <= self.cash < 0.0:
            self.cash = 0.0
        if self.cash < -1e-9 or not isfinite(self.cash):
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
        self.fills.append(fill)
        state.fills_count += 1
        state.total_fees += fee
        state.total_slippage_cost += slippage_cost
        state.traded_notional += notional
        self.total_fees += fee
        self.total_slippage_cost += slippage_cost
        self.traded_notional += notional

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
        state.realized_pnl += net_proceeds - removed_cost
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
        return dict(self.indicator_snapshots)

    def _record_nav(self) -> None:
        self._normalize_cash()
        invested_value = 0.0
        gross_value = 0.0
        for state in self.states.values():
            if state.quantity == 0.0:
                continue
            if state.last_close is None:
                raise AssertionError(f"Prix de marking manquant pour {state.spec.symbol}.")
            value = state.quantity * state.last_close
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

        self.gross_exposure_sum += gross_value / abs(nav) if nav != 0.0 else 0.0
        self.cash_weight_sum += self.cash / nav if nav > 0.0 else 0.0
        self.nav_sum += nav
        self.bar_count += 1
        self.previous_nav = nav
        self.last_nav = nav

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

    def run(self, slices: Iterable[MarketSlice]) -> PortfolioResult:
        iterator = iter(slices)
        current = next(iterator, None)
        while current is not None:
            following = next(iterator, None)
            is_last = following is None
            if self.start is None:
                self.start = current.timestamp
            self.end = current.timestamp

            self._execute_pending(current)
            indicators = self._update_indicators(current)
            if is_last and self.universe.portfolio.close_on_end:
                self._close_positions(current)
                self._record_nav()
            else:
                self._record_nav()
                raw_targets = self.strategy.on_slice(current, indicators)
                if raw_targets is not None and should_rebalance(
                    current.timestamp,
                    self.last_rebalance_ts,
                    self.universe.risk.rebalance_schedule,
                ):
                    normalized = normalize_target_weights(raw_targets, self.universe)
                    self.pending_targets.update(normalized)
                    self.last_rebalance_ts = current.timestamp
            current = following
        return self._build_result()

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
            mark_price = state.last_close if state.last_close is not None else 0.0
            market_value = state.quantity * mark_price
            unrealized_pnl = market_value - state.cost_basis if state.quantity > 0.0 else 0.0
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
                )
            )
            if state.quantity > 0.0:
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
            avg_cash_weight=self.cash_weight_sum / self.bar_count if self.bar_count else 0.0,
            turnover=turnover,
            total_fees=self.total_fees,
            total_slippage_cost=self.total_slippage_cost,
            fills_count=len(self.fills),
            closed_positions_count=sum(
                state.closed_positions_count for state in self.states.values()
            ),
            final_positions=tuple(final_positions),
            assets=tuple(assets),
            fills=tuple(self.fills),
            start=self.start,
            end=self.end,
            bar_count=self.bar_count,
        )


def run_portfolio(
    universe: UniverseSpec,
    strategy: PortfolioStrategy | None = None,
    slices: Iterable[MarketSlice] | None = None,
) -> PortfolioResult:
    """Turnover two-way : somme des notionnels achetés et vendus / NAV close moyenne."""
    if universe.portfolio.allow_short:
        raise DataValidationError("allow_short=true n’est pas encore supporté dans le Lot 2.")
    selected_strategy = strategy or build_portfolio_strategy(universe)
    selected_slices = (
        iter_asset_slices(universe.assets, universe.portfolio.calendar_mode)
        if slices is None
        else slices
    )
    return PortfolioEngine(universe, selected_strategy).run(selected_slices)
