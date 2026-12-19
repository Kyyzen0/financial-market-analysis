from __future__ import annotations

import csv
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

from .models import PriceBar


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


def read_bars(path: str | Path) -> Iterator[PriceBar]:
    source = Path(path)
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        try:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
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

            if count == 0:
                raise DataValidationError("Le fichier ne contient aucune barre de prix.")
        except csv.Error as exc:
            raise DataValidationError(f"CSV invalide : {exc}") from exc


def load_bars(path: str | Path) -> tuple[PriceBar, ...]:
    return tuple(read_bars(path))
