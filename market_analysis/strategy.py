from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from math import isfinite, sqrt
from typing import TYPE_CHECKING, Any, Protocol

from .data import DataValidationError
from .indicators import ATR, IndicatorSnapshot
from .models import MarketSlice

if TYPE_CHECKING:
    from .universe import UniverseSpec


@dataclass(frozen=True, slots=True)
class SignalEvent:
    timestamp: datetime
    target_position: int
    close: float
    fast_sma: float
    slow_sma: float
    rsi: float | None

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["timestamp"] = self.timestamp.isoformat()
        return payload


class TrendStrategy:
    __slots__ = ("rsi_threshold",)

    def __init__(self, rsi_threshold: float | None = 50.0) -> None:
        if rsi_threshold is not None and (
            not isfinite(rsi_threshold) or not 0 <= rsi_threshold <= 100
        ):
            raise ValueError("rsi_threshold doit être compris entre 0 et 100.")
        self.rsi_threshold = rsi_threshold

    def target_position(self, snapshot: IndicatorSnapshot) -> int | None:
        if snapshot.sma_fast is None or snapshot.sma_slow is None:
            return None
        if self.rsi_threshold is not None:
            if snapshot.rsi is None:
                return None
            if snapshot.rsi < self.rsi_threshold:
                return 0
        return 1 if snapshot.sma_fast > snapshot.sma_slow else 0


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


def _reject_unknown_params(params: Mapping[str, Any], allowed: set[str]) -> None:
    for key in params:
        if key not in allowed:
            raise DataValidationError(f"[strategy] clé '{key}' inconnue.")


class CrossSectionalMomentumStrategy:
    """Momentum transverse borné, calculé uniquement sur les barres observées."""

    def __init__(
        self,
        symbols: Sequence[str],
        params: Mapping[str, Any] | None = None,
        *,
        allow_short: bool = False,
    ) -> None:
        params = params or {}
        _reject_unknown_params(
            params,
            {
                "lookback",
                "skip_recent",
                "top_k",
                "positive_only",
                "weighting",
                "short_bottom_k",
            },
        )
        self.lookback = _param_int(params, "lookback", 20)
        self.skip_recent = _param_int(params, "skip_recent", 0)
        if self.lookback < 1:
            raise DataValidationError("[strategy] clé 'lookback' : doit être >= 1.")
        if self.skip_recent < 0:
            raise DataValidationError("[strategy] clé 'skip_recent' : doit être >= 0.")
        raw_top_k = params.get("top_k")
        if raw_top_k is not None and (type(raw_top_k) is not int or raw_top_k < 1):
            raise DataValidationError(
                "[strategy] clé 'top_k' : doit être un entier >= 1 ou null."
            )
        self.top_k = raw_top_k
        raw_short_bottom_k = params.get("short_bottom_k")
        if raw_short_bottom_k is not None:
            if not allow_short:
                raise DataValidationError(
                    "[strategy] short_bottom_k exige allow_short=true."
                )
            if type(raw_short_bottom_k) is not int or raw_short_bottom_k < 1:
                raise DataValidationError(
                    "[strategy] clé 'short_bottom_k' : doit être un entier >= 1."
                )
        self.short_bottom_k = raw_short_bottom_k
        self.positive_only = _param_bool(params, "positive_only", True)
        weighting = params.get("weighting", "equal")
        if not isinstance(weighting, str) or weighting not in {"equal", "proportional"}:
            raise DataValidationError(
                "[strategy] clé 'weighting' : valeurs attendues : equal, proportional."
            )
        if weighting == "proportional" and not self.positive_only:
            raise DataValidationError(
                "[strategy] weighting='proportional' exige positive_only=true."
            )
        self.weighting = weighting
        self.symbols = tuple(symbols)
        width = self.lookback + self.skip_recent + 1
        self.prices = {symbol: deque(maxlen=width) for symbol in self.symbols}

    def on_slice(
        self,
        market_slice: MarketSlice,
        indicators: Mapping[str, IndicatorSnapshot],
    ) -> Mapping[str, float] | None:
        for symbol, bar in market_slice.bars.items():
            if symbol in self.prices:
                self.prices[symbol].append(bar.close)

        scores: dict[str, float] = {}
        for symbol in self.symbols:
            if symbol not in market_slice.bars:
                continue
            closes = self.prices[symbol]
            if len(closes) < closes.maxlen or closes[0] <= 0.0:
                continue
            scores[symbol] = closes[-(1 + self.skip_recent)] / closes[0] - 1.0
        if not scores:
            return None

        ranked = sorted(scores, key=lambda symbol: (-scores[symbol], symbol))
        if self.positive_only:
            ranked = [symbol for symbol in ranked if scores[symbol] > 0.0]
        if self.top_k is not None:
            ranked = ranked[: self.top_k]
        long_symbols = list(ranked)

        short_symbols: list[str] = []
        if self.short_bottom_k is not None and self.top_k is None:
            short_symbols = sorted(
                scores,
                key=lambda symbol: (scores[symbol], symbol),
            )[: self.short_bottom_k]
            short_set = set(short_symbols)
            long_symbols = [
                symbol for symbol in long_symbols if symbol not in short_set
            ]
        elif self.short_bottom_k is not None:
            long_set = set(long_symbols)
            short_ranked = sorted(
                (symbol for symbol in scores if symbol not in long_set),
                key=lambda symbol: (scores[symbol], symbol),
            )
            short_symbols = short_ranked[: self.short_bottom_k]

        targets = {symbol: 0.0 for symbol in self.symbols}
        selected_count = len(long_symbols) + len(short_symbols)
        if selected_count == 0:
            return targets
        if self.weighting == "proportional":
            total_score = sum(scores[symbol] for symbol in long_symbols)
            total_score += sum(abs(scores[symbol]) for symbol in short_symbols)
            if total_score <= 0.0:
                return targets
            for symbol in long_symbols:
                targets[symbol] = scores[symbol] / total_score
            for symbol in short_symbols:
                targets[symbol] = -abs(scores[symbol]) / total_score
        else:
            weight = 1.0 / selected_count
            for symbol in long_symbols:
                targets[symbol] = weight
            for symbol in short_symbols:
                targets[symbol] = -weight
        return targets


class InverseVolatilityStrategy:
    """Pondération inverse à la volatilité, avec fenêtre de rendements ou ATR."""

    def __init__(
        self,
        symbols: Sequence[str],
        params: Mapping[str, Any] | None = None,
    ) -> None:
        params = params or {}
        _reject_unknown_params(params, {"lookback", "min_volatility", "use_atr"})
        self.lookback = _param_int(params, "lookback", 20)
        if self.lookback < 2:
            raise DataValidationError("[strategy] clé 'lookback' : doit être >= 2.")
        self.min_volatility = _param_float(params, "min_volatility", 1e-8)
        if self.min_volatility <= 0.0:
            raise DataValidationError(
                "[strategy] clé 'min_volatility' : doit être strictement positive."
            )
        self.use_atr = _param_bool(params, "use_atr", False)
        self.symbols = tuple(symbols)
        self.returns = {
            symbol: deque(maxlen=self.lookback) for symbol in self.symbols
        }
        self.previous_closes: dict[str, float] = {}
        self.atrs = {
            symbol: ATR(self.lookback) if self.use_atr else None
            for symbol in self.symbols
        }

    def on_slice(
        self,
        market_slice: MarketSlice,
        indicators: Mapping[str, IndicatorSnapshot],
    ) -> Mapping[str, float] | None:
        volatilities: dict[str, float] = {}
        for symbol in self.symbols:
            bar = market_slice.bars.get(symbol)
            if bar is None:
                continue
            volatility: float | None = None
            if self.use_atr:
                atr = self.atrs[symbol]
                assert atr is not None
                average_range = atr.update(bar.high, bar.low, bar.close)
                if average_range is not None and bar.close > 0.0:
                    volatility = average_range / bar.close
            else:
                previous_close = self.previous_closes.get(symbol)
                if previous_close is not None and previous_close > 0.0:
                    self.returns[symbol].append(bar.close / previous_close - 1.0)
                self.previous_closes[symbol] = bar.close
                returns = self.returns[symbol]
                if len(returns) == self.lookback:
                    mean = sum(returns) / self.lookback
                    m2 = sum((value - mean) ** 2 for value in returns)
                    volatility = sqrt(max(0.0, m2 / (self.lookback - 1)))
            if volatility is not None and volatility > self.min_volatility:
                volatilities[symbol] = volatility

        if not volatilities:
            return None
        inverse_sum = sum(1.0 / value for value in volatilities.values())
        targets = {symbol: 0.0 for symbol in self.symbols}
        for symbol, volatility in volatilities.items():
            targets[symbol] = (1.0 / volatility) / inverse_sum
        return targets


def with_strategy_params(
    universe: UniverseSpec,
    overrides: Mapping[str, Any],
) -> UniverseSpec:
    """Remplace les paramètres de stratégie et les valide via le registre."""
    from .portfolio import build_portfolio_strategy
    from .universe import StrategySettings

    if universe.strategy is None:
        name = "equal_weight"
        current: Mapping[str, Any] = {}
    else:
        name = universe.strategy.name
        current = universe.strategy.params
    params = dict(current)
    params.update(overrides)
    candidate = replace(
        universe,
        strategy=StrategySettings(name=name, params=params),
    )
    build_portfolio_strategy(candidate)
    return candidate
