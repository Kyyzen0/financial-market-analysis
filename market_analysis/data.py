from __future__ import annotations

import csv
import heapq
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from typing import Literal, TextIO

from .models import AssetSpec, MarketSlice, PriceBar


class DataValidationError(ValueError):
    pass


def _required(row: dict[str, str | None], column: str) -> str:
    value = row.get(column)
    if value is None or not value.strip():
        raise ValueError(f"La colonne {column} est vide.")
    return value.strip()


def _parse_timestamp(value: str) -> datetime:
    normalized = value[:-1] + "+00:00" if value.endswith(("Z", "z")) else value
    return datetime.fromisoformat(normalized)


def _parse_bar(row: dict[str, str | None]) -> PriceBar:
    volume = row.get("volume")
    return PriceBar(
        timestamp=_parse_timestamp(_required(row, "timestamp")),
        open=float(_required(row, "open")),
        high=float(_required(row, "high")),
        low=float(_required(row, "low")),
        close=float(_required(row, "close")),
        volume=float(volume) if volume and volume.strip() else 0.0,
    )


def _read_bars(handle: TextIO, allow_empty: bool) -> Iterator[PriceBar]:
    try:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            if allow_empty:
                return
            raise DataValidationError("L’en-tête CSV est manquant.")

        fields = [(name or "").strip().lower() for name in reader.fieldnames]
        if "timestamp" not in fields and "date" in fields:
            fields[fields.index("date")] = "timestamp"
        reader.fieldnames = fields

        required = {"timestamp", "open", "high", "low", "close"}
        missing = sorted(required.difference(fields))
        if missing:
            raise DataValidationError(
                "Colonnes obligatoires manquantes : " + ", ".join(missing) + "."
            )

        previous_timestamp: datetime | None = None
        count = 0
        for line_number, row in enumerate(reader, start=2):
            try:
                bar = _parse_bar(row)
            except (TypeError, ValueError) as exc:
                raise DataValidationError(f"Ligne {line_number} : {exc}") from exc

            if previous_timestamp is not None and bar.timestamp <= previous_timestamp:
                raise DataValidationError(
                    f"Ligne {line_number} : les horodatages doivent être strictement croissants."
                )

            previous_timestamp = bar.timestamp
            count += 1
            yield bar

        if count == 0 and not allow_empty:
            raise DataValidationError("Le fichier ne contient aucune barre de prix.")
    except csv.Error as exc:
        raise DataValidationError(f"CSV invalide : {exc}") from exc


def read_bars(path: str | Path) -> Iterator[PriceBar]:
    source = Path(path)
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        yield from _read_bars(handle, allow_empty=False)


def load_bars(path: str | Path) -> tuple[PriceBar, ...]:
    return tuple(read_bars(path))


def _validate_calendar_mode(calendar_mode: str) -> None:
    if calendar_mode not in {"union", "intersection"}:
        raise ValueError("calendar_mode doit valoir 'union' ou 'intersection'.")


def _normalize_symbol(symbol: str) -> str:
    if not isinstance(symbol, str):
        raise ValueError("Les symboles doivent être des chaînes non vides.")
    normalized = symbol.strip().upper()
    if not normalized:
        raise ValueError("Les symboles doivent être des chaînes non vides.")
    return normalized


def iter_market_slices(
    streams: Mapping[str, Iterator[PriceBar]],
    calendar_mode: Literal["union", "intersection"] = "union",
) -> Iterator[MarketSlice]:
    _validate_calendar_mode(calendar_mode)
    iterators: dict[str, Iterator[PriceBar]] = {}
    for raw_symbol, stream in streams.items():
        symbol = _normalize_symbol(raw_symbol)
        if symbol in iterators:
            raise ValueError(f"Symbole dupliqué dans streams : {symbol}.")
        iterators[symbol] = iter(stream)

    if not iterators:
        return

    heap: list[tuple[datetime, str, PriceBar]] = []
    for symbol, iterator in iterators.items():
        try:
            bar = next(iterator)
        except StopIteration:
            if calendar_mode == "intersection":
                return
            continue
        heapq.heappush(heap, (bar.timestamp, symbol, bar))

    while heap:
        timestamp = heap[0][0]
        bars: dict[str, PriceBar] = {}
        exhausted = False

        while heap and heap[0][0] == timestamp:
            _, symbol, bar = heapq.heappop(heap)
            bars[symbol] = bar
            try:
                next_bar = next(iterators[symbol])
            except StopIteration:
                exhausted = True
                continue
            if next_bar.timestamp <= bar.timestamp:
                raise ValueError(
                    f"Le flux {symbol} doit avoir des horodatages strictement croissants."
                )
            heapq.heappush(heap, (next_bar.timestamp, symbol, next_bar))

        if calendar_mode == "union" or len(bars) == len(iterators):
            yield MarketSlice(timestamp=timestamp, bars=bars)

        if exhausted and calendar_mode == "intersection":
            return


def iter_asset_slices(
    assets: Sequence[AssetSpec],
    calendar_mode: Literal["union", "intersection"] = "union",
) -> Iterator[MarketSlice]:
    _validate_calendar_mode(calendar_mode)
    normalized_assets: list[tuple[str, AssetSpec]] = []
    seen: set[str] = set()
    for asset in assets:
        if not isinstance(asset, AssetSpec):
            raise ValueError("assets doit contenir uniquement des AssetSpec.")
        symbol = _normalize_symbol(asset.symbol)
        if symbol in seen:
            raise DataValidationError(f"Symbole dupliqué dans assets : {symbol}.")
        seen.add(symbol)
        normalized_assets.append((symbol, asset))

    with ExitStack() as stack:
        streams: dict[str, Iterator[PriceBar]] = {}
        for symbol, asset in normalized_assets:
            handle = stack.enter_context(
                asset.path.open("r", encoding="utf-8-sig", newline="")
            )
            streams[symbol] = _read_bars(handle, allow_empty=True)
        yield from iter_market_slices(streams, calendar_mode)
