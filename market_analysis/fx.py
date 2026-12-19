from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal
from warnings import warn

from .data import DataValidationError, _read_bars
from .models import FxPairSpec, PriceBar

DEFAULT_FX_MAX_AGE_DAYS = 4


@dataclass(frozen=True, slots=True)
class _FxResolution:
    pair: FxPairSpec
    operation: Literal["multiply", "invert"]


@dataclass(slots=True)
class _FxState:
    resolution: _FxResolution
    stream: Iterator[PriceBar]
    next_bar: PriceBar | None
    last_close_rate: float | None = None
    last_close_ts: datetime | None = None
    current_bar: PriceBar | None = None


def _normalized_currency(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DataValidationError("Les devises FX doivent être des chaînes non vides.")
    return value.strip().upper()


def _utc(timestamp: datetime) -> datetime:
    if timestamp.tzinfo is None:
        return timestamp.replace(tzinfo=timezone.utc)
    return timestamp.astimezone(timezone.utc)


def fx_resolution(
    base_currency: str,
    pairs: Sequence[FxPairSpec],
) -> dict[str, _FxResolution]:
    """Résout uniquement les conversions directes/inverses vers la devise de base."""
    base_currency = _normalized_currency(base_currency)
    resolutions: dict[str, _FxResolution] = {}
    seen_pairs: set[frozenset[str]] = set()
    for pair in pairs:
        if not isinstance(pair, FxPairSpec):
            raise DataValidationError("fx_rates doit contenir uniquement des FxPairSpec.")
        key = frozenset((pair.base, pair.quote))
        if key in seen_pairs:
            raise DataValidationError(
                f"Paire FX dupliquée ou inverse redondante : {pair.base}/{pair.quote}."
            )
        seen_pairs.add(key)
        if pair.base == base_currency:
            currency = pair.quote
            operation: Literal["multiply", "invert"] = "invert"
        elif pair.quote == base_currency:
            currency = pair.base
            operation = "multiply"
        else:
            raise DataValidationError(
                f"Paire {pair.base}/{pair.quote} sans lien avec {base_currency} : "
                "la v1 accepte uniquement les conversions directes/inverses vers "
                "base_currency, sans triangulation multi-sauts."
            )
        if currency in resolutions:
            raise DataValidationError(f"Conversion FX dupliquée pour {currency}.")
        resolutions[currency] = _FxResolution(pair, operation)
    return resolutions


class FxConverter:
    """Conversion immédiate en devise de base, avec au plus une barre FX par paire."""

    def __init__(
        self,
        base_currency: str,
        pairs: Sequence[FxPairSpec],
        stack: ExitStack | None = None,
        *,
        max_age_days: int = DEFAULT_FX_MAX_AGE_DAYS,
    ) -> None:
        if isinstance(max_age_days, bool) or not isinstance(max_age_days, int) or max_age_days < 0:
            raise DataValidationError("fx_max_age_days doit être un entier positif ou nul.")
        self.max_age_days = max_age_days
        self._warned_stale: set[str] = set()
        self.base_currency = _normalized_currency(base_currency)
        self._resolutions = fx_resolution(self.base_currency, pairs)
        self._stack = stack if stack is not None else ExitStack()
        self._owns_stack = stack is None
        self._states: dict[str, _FxState] = {}
        self._handles: list[Any] = []
        self._last_ts: datetime | None = None
        self._closed = False
        try:
            for currency, resolution in self._resolutions.items():
                handle = self._stack.enter_context(
                    resolution.pair.path.open("r", encoding="utf-8-sig", newline="")
                )
                self._handles.append(handle)
                stream = _read_bars(handle, allow_empty=True)
                self._states[currency] = _FxState(
                    resolution=resolution,
                    stream=stream,
                    next_bar=next(stream, None),
                )
        except Exception:
            self.close()
            raise

    def __enter__(self) -> FxConverter:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for state in self._states.values():
            close_stream = getattr(state.stream, "close", None)
            if close_stream is not None:
                close_stream()
        for handle in self._handles:
            handle.close()
        if self._owns_stack:
            self._stack.close()

    def advance_to(self, ts: datetime) -> None:
        timestamp = _utc(ts)
        if self._last_ts is not None:
            if timestamp < self._last_ts:
                raise DataValidationError("Les horodatages FX doivent être croissants.")
            if timestamp == self._last_ts:
                return
        for state in self._states.values():
            state.current_bar = None
            while state.next_bar is not None and state.next_bar.timestamp <= timestamp:
                bar = state.next_bar
                state.last_close_rate = bar.close
                state.last_close_ts = bar.timestamp
                if bar.timestamp == timestamp:
                    state.current_bar = bar
                state.next_bar = next(state.stream, None)
        self._last_ts = timestamp

    def _rate(self, rate: float | None, operation: str) -> float | None:
        if rate is None:
            return None
        return 1.0 / rate if operation == "invert" else rate

    def execution_rate(self, currency: str, ts: datetime) -> float | None:
        normalized = _normalized_currency(currency)
        if normalized == self.base_currency:
            return 1.0
        state = self._states.get(normalized)
        if state is None:
            return None
        timestamp = _utc(ts)
        if state.current_bar is not None and state.current_bar.timestamp == timestamp:
            rate = state.current_bar.open
        elif state.last_close_ts is not None and self._fresh(state.last_close_ts, timestamp):
            rate = state.last_close_rate
        else:
            return None
        return self._rate(rate, state.resolution.operation)

    def _fresh(self, quote_ts: datetime, timestamp: datetime) -> bool:
        return 0 <= (timestamp - quote_ts).total_seconds() <= self.max_age_days * 86400

    def mark_is_stale(self, currency: str) -> bool:
        state = self._states.get(_normalized_currency(currency))
        return (
            state is not None
            and state.last_close_ts is not None
            and self._last_ts is not None
            and not self._fresh(state.last_close_ts, self._last_ts)
        )

    def warn_stale_mark(self, currency: str) -> None:
        normalized = _normalized_currency(currency)
        if self.mark_is_stale(normalized) and normalized not in self._warned_stale:
            self._warned_stale.add(normalized)
            warn(
                f"Taux FX périmé pour {normalized} : valorisation indicative "
                f"au dernier taux connu (limite d’exécution : {self.max_age_days} jours).",
                RuntimeWarning,
                stacklevel=2,
            )

    def mark_rate(self, currency: str) -> float | None:
        normalized = _normalized_currency(currency)
        if normalized == self.base_currency:
            return 1.0
        state = self._states.get(normalized)
        if state is None:
            return None
        return self._rate(
            state.last_close_rate,
            state.resolution.operation,
        )
