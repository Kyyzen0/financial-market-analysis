from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from typing import Any, Literal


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


@dataclass(frozen=True, slots=True)
class Fill:
    timestamp: datetime
    symbol: str
    side: Literal["buy", "sell"]
    quantity: float
    market_price: float
    fill_price: float
    notional: float
    fee: float
    slippage_cost: float
    reason: str

    def __post_init__(self) -> None:
        timestamp = self.timestamp
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        else:
            timestamp = timestamp.astimezone(timezone.utc)
        object.__setattr__(self, "timestamp", timestamp)
        object.__setattr__(self, "symbol", _normalize_code(self.symbol, "symbol"))
        if self.side not in {"buy", "sell"}:
            raise ValueError("side doit valoir 'buy' ou 'sell'.")

        values = {
            "quantity": self.quantity,
            "market_price": self.market_price,
            "fill_price": self.fill_price,
            "notional": self.notional,
            "fee": self.fee,
            "slippage_cost": self.slippage_cost,
        }
        for name, value in values.items():
            if not isfinite(value):
                raise ValueError(f"{name} doit être un nombre fini.")
        if self.quantity <= 0:
            raise ValueError("quantity doit être strictement positif.")
        if self.market_price <= 0 or self.fill_price <= 0:
            raise ValueError("market_price et fill_price doivent être strictement positifs.")
        if min(self.notional, self.fee, self.slippage_cost) < 0:
            raise ValueError("notional, fee et slippage_cost doivent être positifs ou nuls.")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("reason doit être une chaîne non vide.")
        object.__setattr__(self, "reason", self.reason.strip())

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["timestamp"] = self.timestamp.isoformat()
        return payload


@dataclass(frozen=True, slots=True)
class PositionSnapshot:
    symbol: str
    quantity: float
    avg_entry_price: float
    mark_price: float
    market_value: float
    weight: float
    unrealized_pnl: float
    realized_pnl: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AssetReport:
    symbol: str
    final_quantity: float
    avg_entry_price: float
    last_close: float
    market_value: float
    realized_pnl: float
    unrealized_pnl: float
    total_fees: float
    total_slippage_cost: float
    fills_count: int
    traded_notional: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PortfolioResult:
    config: dict[str, Any]
    initial_cash: float
    final_cash: float
    final_nav: float
    total_return: float
    cagr: float | None
    volatility: float | None
    sharpe: float | None
    sortino: float | None
    max_drawdown: float
    avg_gross_exposure: float
    avg_cash_weight: float
    turnover: float
    total_fees: float
    total_slippage_cost: float
    fills_count: int
    closed_positions_count: int
    final_positions: tuple[PositionSnapshot, ...]
    assets: tuple[AssetReport, ...]
    fills: tuple[Fill, ...]
    start: datetime | None = None
    end: datetime | None = None
    bar_count: int = 0

    @property
    def final_value(self) -> float:
        return self.final_nav

    @property
    def total_return_pct(self) -> float:
        return self.total_return * 100.0

    @property
    def cagr_pct(self) -> float | None:
        return self.cagr * 100.0 if self.cagr is not None else None

    @property
    def annualized_volatility_pct(self) -> float | None:
        return self.volatility * 100.0 if self.volatility is not None else None

    @property
    def max_drawdown_pct(self) -> float:
        return self.max_drawdown * 100.0

    @property
    def exposure_pct(self) -> float:
        return self.avg_gross_exposure * 100.0

    @property
    def sharpe_ratio(self) -> float | None:
        return self.sharpe

    @property
    def sortino_ratio(self) -> float | None:
        return self.sortino

    def to_dict(self) -> dict[str, object]:
        return {
            "config": self.config,
            "period": {
                "start": self.start.isoformat() if self.start else None,
                "end": self.end.isoformat() if self.end else None,
                "bars": self.bar_count,
            },
            "performance": {
                "initial_cash": self.initial_cash,
                "final_cash": self.final_cash,
                "final_nav": self.final_nav,
                "final_value": self.final_nav,
                "total_return": self.total_return,
                "total_return_pct": self.total_return_pct,
                "cagr": self.cagr,
                "cagr_pct": self.cagr_pct,
                "volatility": self.volatility,
                "annualized_volatility_pct": self.annualized_volatility_pct,
                "sharpe": self.sharpe,
                "sharpe_ratio": self.sharpe_ratio,
                "sortino": self.sortino,
                "sortino_ratio": self.sortino_ratio,
                "max_drawdown": self.max_drawdown,
                "max_drawdown_pct": self.max_drawdown_pct,
                "avg_gross_exposure": self.avg_gross_exposure,
                "exposure_pct": self.exposure_pct,
                "avg_cash_weight": self.avg_cash_weight,
                "turnover": self.turnover,
                "turnover_convention": "two_way_traded_notional_over_avg_nav",
                "total_fees": self.total_fees,
                "total_slippage_cost": self.total_slippage_cost,
                "fills_count": self.fills_count,
                "closed_positions_count": self.closed_positions_count,
            },
            "final_positions": [position.to_dict() for position in self.final_positions],
            "assets": [asset.to_dict() for asset in self.assets],
            "fills": [fill.to_dict() for fill in self.fills],
        }
