from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from math import floor, isfinite

from .universe import UniverseSpec


def _utc(timestamp: datetime) -> datetime:
    if timestamp.tzinfo is None:
        return timestamp.replace(tzinfo=timezone.utc)
    return timestamp.astimezone(timezone.utc)


def should_rebalance(
    current_ts: datetime,
    previous_ts: datetime | None,
    schedule: str,
) -> bool:
    if schedule not in {"every_bar", "weekly", "monthly"}:
        raise ValueError("schedule doit valoir 'every_bar', 'weekly' ou 'monthly'.")
    if schedule == "every_bar" or previous_ts is None:
        return True

    current = _utc(current_ts)
    previous = _utc(previous_ts)
    if schedule == "weekly":
        current_key = current.isocalendar()[:2]
        previous_key = previous.isocalendar()[:2]
    else:
        current_key = (current.year, current.month)
        previous_key = (previous.year, previous.month)
    return current_key != previous_key


def _normalized_symbol(symbol: str) -> str:
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("Les symboles de poids doivent être des chaînes non vides.")
    return symbol.strip().upper()


def normalize_target_weights(
    raw_weights: Mapping[str, float],
    universe: UniverseSpec,
) -> dict[str, float]:
    symbols = [asset.symbol for asset in universe.assets]
    known = set(symbols)
    normalized: dict[str, float] = {}
    allow_short = universe.portfolio.allow_short
    for raw_symbol, raw_weight in raw_weights.items():
        symbol = _normalized_symbol(raw_symbol)
        if symbol not in known:
            raise ValueError(f"Symbole inconnu dans les poids cibles : {symbol}.")
        if symbol in normalized:
            raise ValueError(f"Symbole dupliqué dans les poids cibles : {symbol}.")
        if isinstance(raw_weight, bool) or not isinstance(raw_weight, (int, float)):
            raise ValueError(f"Le poids de {symbol} doit être un nombre.")
        try:
            weight = float(raw_weight)
        except OverflowError as exc:
            raise ValueError(f"Le poids de {symbol} doit être fini.") from exc
        if not isfinite(weight):
            raise ValueError(f"Le poids de {symbol} doit être fini.")
        if allow_short:
            normalized[symbol] = max(
                -universe.risk.max_weight,
                min(weight, universe.risk.max_weight),
            )
        else:
            if weight < 0:
                raise ValueError(
                    f"Le poids de {symbol} est négatif ; le short n’est pas supporté."
                )
            normalized[symbol] = min(weight, universe.risk.max_weight)

    if allow_short:
        net = sum(normalized.values())
        max_net = universe.risk.max_net_exposure
        if max_net is not None and abs(net) > max_net:
            if net > 0.0:
                dominant_total = sum(
                    weight for weight in normalized.values() if weight > 0.0
                )
                other_total = sum(
                    weight for weight in normalized.values() if weight < 0.0
                )
                scale = (max_net - other_total) / dominant_total
                normalized = {
                    symbol: weight * scale if weight > 0.0 else weight
                    for symbol, weight in normalized.items()
                }
            elif net < 0.0:
                dominant_total = sum(
                    -weight for weight in normalized.values() if weight < 0.0
                )
                other_total = sum(
                    weight for weight in normalized.values() if weight > 0.0
                )
                scale = (other_total + max_net) / dominant_total
                normalized = {
                    symbol: weight * scale if weight < 0.0 else weight
                    for symbol, weight in normalized.items()
                }
        gross = sum(abs(weight) for weight in normalized.values())
        gross_budget = universe.risk.max_gross_exposure * (
            1.0 - universe.execution.cash_buffer
        )
        if gross > gross_budget and gross > 0.0:
            scale = gross_budget / gross
            normalized = {
                symbol: weight * scale for symbol, weight in normalized.items()
            }
    else:
        max_invested = min(
            universe.risk.max_gross_exposure,
            1.0 - universe.execution.cash_buffer,
        )
        total = sum(normalized.values())
        if not isfinite(total):
            raise ValueError("La somme des poids cibles doit être finie.")
        if total > max_invested and total > 0:
            scale = max_invested / total
            normalized = {
                symbol: weight * scale for symbol, weight in normalized.items()
            }

    return {symbol: normalized.get(symbol, 0.0) for symbol in symbols}


def passes_rebalance_threshold(
    symbol: str,
    target_weight: float,
    current_weight: float,
    current_qty: float,
    threshold: float,
) -> bool:
    if target_weight == 0.0 and current_qty != 0.0:
        return True
    return abs(target_weight - current_weight) >= threshold


def quantize_order_qty(raw_qty: float, allow_fractional: bool) -> float:
    if allow_fractional:
        return raw_qty
    quantized = float(floor(abs(raw_qty) + 1e-12))
    return quantized if raw_qty >= 0 else -quantized
