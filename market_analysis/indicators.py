from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
from math import isfinite, sqrt

from .models import PriceBar


def _validate_period(period: int) -> None:
    if period < 1:
        raise ValueError("Les périodes doivent être supérieures ou égales à 1.")


@dataclass(frozen=True, slots=True)
class BollingerValue:
    middle: float
    upper: float
    lower: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class MACDValue:
    line: float
    signal: float | None
    histogram: float | None

    def to_dict(self) -> dict[str, float | None]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class IndicatorSnapshot:
    timestamp: datetime
    close: float
    sma_fast: float | None
    sma_slow: float | None
    rsi: float | None
    atr: float | None
    macd: MACDValue | None
    bollinger: BollingerValue | None

    def to_dict(self) -> dict[str, object]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "close": self.close,
            "sma_fast": self.sma_fast,
            "sma_slow": self.sma_slow,
            "rsi": self.rsi,
            "atr": self.atr,
            "macd": self.macd.to_dict() if self.macd else None,
            "bollinger": self.bollinger.to_dict() if self.bollinger else None,
        }


@dataclass(frozen=True, slots=True)
class IndicatorConfig:
    fast_period: int = 20
    slow_period: int = 50
    rsi_period: int = 14
    atr_period: int = 14
    bollinger_period: int = 20
    bollinger_std: float = 2.0
    macd_fast_period: int = 12
    macd_slow_period: int = 26
    macd_signal_period: int = 9

    def __post_init__(self) -> None:
        periods = (
            self.fast_period,
            self.slow_period,
            self.rsi_period,
            self.atr_period,
            self.bollinger_period,
            self.macd_fast_period,
            self.macd_slow_period,
            self.macd_signal_period,
        )
        for period in periods:
            _validate_period(period)
        if self.fast_period >= self.slow_period:
            raise ValueError("fast_period doit être inférieur à slow_period.")
        if self.macd_fast_period >= self.macd_slow_period:
            raise ValueError("macd_fast_period doit être inférieur à macd_slow_period.")
        if not isfinite(self.bollinger_std) or self.bollinger_std <= 0:
            raise ValueError("bollinger_std doit être un nombre strictement positif.")

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


class SMA:
    __slots__ = ("period", "_values", "_sum")

    def __init__(self, period: int) -> None:
        _validate_period(period)
        self.period = period
        self._values: deque[float] = deque(maxlen=period)
        self._sum = 0.0

    def update(self, value: float) -> float | None:
        if len(self._values) == self.period:
            self._sum -= self._values[0]
        self._values.append(value)
        self._sum += value
        if len(self._values) < self.period:
            return None
        return self._sum / self.period


class EMA:
    __slots__ = ("period", "_alpha", "_sma", "_value")

    def __init__(self, period: int) -> None:
        _validate_period(period)
        self.period = period
        self._alpha = 2.0 / (period + 1.0)
        self._sma = SMA(period)
        self._value: float | None = None

    def update(self, value: float) -> float | None:
        sma_value = self._sma.update(value)
        if sma_value is None:
            return None
        if self._value is None:
            self._value = sma_value
        else:
            self._value += self._alpha * (value - self._value)
        return self._value


class RSI:
    __slots__ = (
        "period",
        "_previous",
        "_gains",
        "_losses",
        "_average_gain",
        "_average_loss",
    )

    def __init__(self, period: int = 14) -> None:
        _validate_period(period)
        self.period = period
        self._previous: float | None = None
        self._gains: deque[float] = deque(maxlen=period)
        self._losses: deque[float] = deque(maxlen=period)
        self._average_gain: float | None = None
        self._average_loss: float | None = None

    def update(self, value: float) -> float | None:
        if self._previous is None:
            self._previous = value
            return None

        change = value - self._previous
        self._previous = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        if self._average_gain is None or self._average_loss is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) < self.period:
                return None
            self._average_gain = sum(self._gains) / self.period
            self._average_loss = sum(self._losses) / self.period
        else:
            self._average_gain = (
                self._average_gain * (self.period - 1) + gain
            ) / self.period
            self._average_loss = (
                self._average_loss * (self.period - 1) + loss
            ) / self.period

        if self._average_loss == 0:
            return 50.0 if self._average_gain == 0 else 100.0
        relative_strength = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)


class ATR:
    __slots__ = ("period", "_previous_close", "_ranges", "_average")

    def __init__(self, period: int = 14) -> None:
        _validate_period(period)
        self.period = period
        self._previous_close: float | None = None
        self._ranges: deque[float] = deque(maxlen=period)
        self._average: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        if self._previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close

        if self._average is None:
            self._ranges.append(true_range)
            if len(self._ranges) < self.period:
                return None
            self._average = sum(self._ranges) / self.period
        else:
            self._average = (
                self._average * (self.period - 1) + true_range
            ) / self.period
        return self._average


class BollingerBands:
    __slots__ = ("period", "std_multiplier", "_values", "_sum", "_sum_squares")

    def __init__(self, period: int = 20, std_multiplier: float = 2.0) -> None:
        _validate_period(period)
        if not isfinite(std_multiplier) or std_multiplier <= 0:
            raise ValueError("std_multiplier doit être strictement positif.")
        self.period = period
        self.std_multiplier = std_multiplier
        self._values: deque[float] = deque(maxlen=period)
        self._sum = 0.0
        self._sum_squares = 0.0

    def update(self, value: float) -> BollingerValue | None:
        if len(self._values) == self.period:
            oldest = self._values[0]
            self._sum -= oldest
            self._sum_squares -= oldest * oldest
        self._values.append(value)
        self._sum += value
        self._sum_squares += value * value

        if len(self._values) < self.period:
            return None

        middle = self._sum / self.period
        variance = max(self._sum_squares / self.period - middle * middle, 0.0)
        deviation = sqrt(variance)
        offset = self.std_multiplier * deviation
        return BollingerValue(
            middle=middle,
            upper=middle + offset,
            lower=middle - offset,
        )


class MACD:
    __slots__ = ("fast", "slow", "signal")

    def __init__(
        self,
        fast_period: int = 12,
        slow_period: int = 26,
        signal_period: int = 9,
    ) -> None:
        if fast_period >= slow_period:
            raise ValueError("fast_period doit être inférieur à slow_period.")
        self.fast = EMA(fast_period)
        self.slow = EMA(slow_period)
        self.signal = EMA(signal_period)

    def update(self, value: float) -> MACDValue | None:
        fast_value = self.fast.update(value)
        slow_value = self.slow.update(value)
        if fast_value is None or slow_value is None:
            return None

        line = fast_value - slow_value
        signal_value = self.signal.update(line)
        histogram = line - signal_value if signal_value is not None else None
        return MACDValue(line=line, signal=signal_value, histogram=histogram)


class IndicatorSuite:
    __slots__ = (
        "config",
        "sma_fast",
        "sma_slow",
        "rsi",
        "atr",
        "bollinger",
        "macd",
    )

    def __init__(self, config: IndicatorConfig | None = None) -> None:
        self.config = config or IndicatorConfig()
        self.sma_fast = SMA(self.config.fast_period)
        self.sma_slow = SMA(self.config.slow_period)
        self.rsi = RSI(self.config.rsi_period)
        self.atr = ATR(self.config.atr_period)
        self.bollinger = BollingerBands(
            self.config.bollinger_period,
            self.config.bollinger_std,
        )
        self.macd = MACD(
            self.config.macd_fast_period,
            self.config.macd_slow_period,
            self.config.macd_signal_period,
        )

    def update(self, bar: PriceBar) -> IndicatorSnapshot:
        return IndicatorSnapshot(
            timestamp=bar.timestamp,
            close=bar.close,
            sma_fast=self.sma_fast.update(bar.close),
            sma_slow=self.sma_slow.update(bar.close),
            rsi=self.rsi.update(bar.close),
            atr=self.atr.update(bar.high, bar.low, bar.close),
            macd=self.macd.update(bar.close),
            bollinger=self.bollinger.update(bar.close),
        )
