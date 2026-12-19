from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path


@dataclass(frozen=True, slots=True)
class PriceBar:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0

    def __post_init__(self) -> None:
        timestamp = self.timestamp
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        else:
            timestamp = timestamp.astimezone(timezone.utc)
        object.__setattr__(self, "timestamp", timestamp)

        values = {
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
        }
        for name, value in values.items():
            if not isfinite(value):
                raise ValueError(f"{name} doit être un nombre fini.")

        if min(self.open, self.high, self.low, self.close) <= 0:
            raise ValueError("Les prix OHLC doivent être strictement positifs.")
        if self.high < max(self.open, self.close, self.low):
            raise ValueError("high doit être supérieur ou égal à open, close et low.")
        if self.low > min(self.open, self.close, self.high):
            raise ValueError("low doit être inférieur ou égal à open, close et high.")
        if self.volume < 0:
            raise ValueError("volume doit être positif ou nul.")


def _normalize_code(value: str, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} doit être une chaîne non vide.")
    normalized = value.strip().upper()
    if not normalized:
        raise ValueError(f"{field_name} doit être une chaîne non vide.")
    return normalized


def _normalize_optional_nonnegative(
    value: float | None,
    field_name: str,
) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} doit être un nombre fini positif ou nul.")
    try:
        normalized = float(value)
    except OverflowError as exc:
        raise ValueError(f"{field_name} doit être un nombre fini positif ou nul.") from exc
    if not isfinite(normalized) or normalized < 0:
        raise ValueError(f"{field_name} doit être un nombre fini positif ou nul.")
    return normalized


@dataclass(frozen=True, slots=True)
class AssetSpec:
    symbol: str
    path: Path
    currency: str
    fee_bps: float | None = None
    slippage_bps: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "symbol", _normalize_code(self.symbol, "symbol"))
        object.__setattr__(self, "currency", _normalize_code(self.currency, "currency"))
        try:
            path = Path(self.path)
        except TypeError as exc:
            raise ValueError("path doit être un chemin valide.") from exc
        object.__setattr__(self, "path", path)
        object.__setattr__(
            self,
            "fee_bps",
            _normalize_optional_nonnegative(self.fee_bps, "fee_bps"),
        )
        object.__setattr__(
            self,
            "slippage_bps",
            _normalize_optional_nonnegative(self.slippage_bps, "slippage_bps"),
        )


@dataclass(frozen=True, slots=True)
class MarketSlice:
    timestamp: datetime
    bars: dict[str, PriceBar]

    def __post_init__(self) -> None:
        timestamp = self.timestamp
        if not isinstance(timestamp, datetime):
            raise ValueError("timestamp doit être un datetime timezone-aware en UTC.")
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("timestamp doit être timezone-aware en UTC.")
        timestamp = timestamp.astimezone(timezone.utc)
        object.__setattr__(self, "timestamp", timestamp)

        if not isinstance(self.bars, dict):
            raise ValueError("bars doit être un dict de PriceBar indexé par symbole.")
        normalized_bars: dict[str, PriceBar] = {}
        for raw_symbol, bar in self.bars.items():
            symbol = _normalize_code(raw_symbol, "Clé de bars")
            if symbol in normalized_bars:
                raise ValueError(f"Symbole dupliqué dans bars : {symbol}.")
            if not isinstance(bar, PriceBar):
                raise ValueError(f"La barre {symbol} doit être une PriceBar.")
            if bar.timestamp != timestamp:
                raise ValueError(
                    f"La barre {symbol} doit avoir le même horodatage que MarketSlice."
                )
            normalized_bars[symbol] = bar
        object.__setattr__(self, "bars", normalized_bars)
