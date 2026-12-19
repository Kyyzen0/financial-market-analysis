from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite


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
