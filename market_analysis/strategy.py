from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from math import isfinite

from .indicators import IndicatorSnapshot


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
