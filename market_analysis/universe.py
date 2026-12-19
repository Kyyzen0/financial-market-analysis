from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Any, Literal, NoReturn

from .data import DataValidationError
from .models import AssetSpec


@dataclass(frozen=True, slots=True)
class PortfolioSettings:
    base_currency: str = "USD"
    initial_cash: float = 100_000.0
    periods_per_year: int = 252
    risk_free_rate: float = 0.0
    calendar_mode: Literal["union", "intersection"] = "union"
    allow_short: bool = False
    allow_fractional: bool = True
    missing_order_policy: Literal["drop", "carry"] = "carry"
    close_on_end: bool = False


@dataclass(frozen=True, slots=True)
class ExecutionSettings:
    default_fee_bps: float = 5.0
    default_slippage_bps: float = 1.0
    cash_buffer: float = 0.01


@dataclass(frozen=True, slots=True)
class RiskSettings:
    max_weight: float = 0.40
    rebalance_schedule: Literal["every_bar", "weekly", "monthly"] = "monthly"
    rebalance_threshold: float = 0.02


@dataclass(frozen=True, slots=True)
class StrategySettings:
    name: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BenchmarkSettings:
    mode: Literal["none", "equal_weight", "asset"] = "none"
    symbol: str | None = None
    path: Path | None = None
    currency: str | None = None


@dataclass(frozen=True, slots=True)
class UniverseSpec:
    portfolio: PortfolioSettings
    execution: ExecutionSettings
    risk: RiskSettings
    strategy: StrategySettings | None
    assets: tuple[AssetSpec, ...]
    benchmark: BenchmarkSettings

    def effective_fee_bps(self, asset: AssetSpec) -> float:
        if asset.fee_bps is not None:
            return asset.fee_bps
        return self.execution.default_fee_bps

    def effective_slippage_bps(self, asset: AssetSpec) -> float:
        if asset.slippage_bps is not None:
            return asset.slippage_bps
        return self.execution.default_slippage_bps


_MISSING = object()


def _location(section: str, key: str, symbol: str | None) -> str:
    if section == "racine":
        label = "Section racine"
    elif section == "assets":
        label = "[[assets]]"
    else:
        label = f"[{section}]"
    if symbol is not None:
        label += f" symbole '{symbol}'"
    if key:
        label += f" clé '{key}'"
    return label


def _error(
    section: str,
    key: str,
    message: str,
    symbol: str | None = None,
) -> NoReturn:
    raise DataValidationError(f"{_location(section, key, symbol)} : {message}")


def _section(root: dict[str, Any], name: str) -> dict[str, Any]:
    value = root.get(name, {})
    if not isinstance(value, dict):
        _error(name, "", "doit être une table TOML.")
    return value


def _reject_unknown(
    section: str,
    values: dict[str, Any],
    allowed: set[str],
    symbol: str | None = None,
) -> None:
    for key in values:
        if key not in allowed:
            _error(section, key, "clé inconnue.", symbol)


def _value(
    section: str,
    values: dict[str, Any],
    key: str,
    default: Any = _MISSING,
    symbol: str | None = None,
) -> Any:
    if key in values:
        return values[key]
    if default is _MISSING:
        _error(section, key, "clé obligatoire manquante.", symbol)
    return default


def _string(
    section: str,
    key: str,
    value: Any,
    symbol: str | None = None,
    uppercase: bool = False,
) -> str:
    if not isinstance(value, str) or not value.strip():
        _error(section, key, "doit être une chaîne non vide.", symbol)
    normalized = value.strip()
    return normalized.upper() if uppercase else normalized


def _enum(
    section: str,
    key: str,
    value: Any,
    allowed: set[str],
    symbol: str | None = None,
) -> str:
    normalized = _string(section, key, value, symbol)
    if normalized not in allowed:
        expected = ", ".join(sorted(allowed))
        _error(section, key, f"valeur invalide ; valeurs attendues : {expected}.", symbol)
    return normalized


def _number(
    section: str,
    key: str,
    value: Any,
    symbol: str | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _error(section, key, "doit être un nombre, pas un booléen.", symbol)
    try:
        normalized = float(value)
    except OverflowError:
        _error(section, key, "doit être un nombre fini.", symbol)
    if not isfinite(normalized):
        _error(section, key, "doit être fini ; NaN et Inf sont interdits.", symbol)
    return normalized


def _integer(
    section: str,
    key: str,
    value: Any,
    symbol: str | None = None,
) -> int:
    if type(value) is not int:
        _error(section, key, "doit être un entier, pas un booléen.", symbol)
    return value


def _boolean(
    section: str,
    key: str,
    value: Any,
    symbol: str | None = None,
) -> bool:
    if type(value) is not bool:
        _error(section, key, "doit être un booléen.", symbol)
    return value


def _resolve_file(
    section: str,
    key: str,
    value: Any,
    base_directory: Path,
    symbol: str | None = None,
) -> Path:
    raw_path = _string(section, key, value, symbol)
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = base_directory / candidate
    try:
        resolved = candidate.resolve()
        is_file = resolved.is_file()
    except (OSError, RuntimeError) as exc:
        _error(section, key, f"chemin invalide : {exc}", symbol)
    if not is_file:
        _error(
            section,
            key,
            f"chemin '{resolved}' inexistant ou ne désignant pas un fichier régulier.",
            symbol,
        )
    return resolved


def _parse_portfolio(root: dict[str, Any]) -> PortfolioSettings:
    section = _section(root, "portfolio")
    _reject_unknown(
        "portfolio",
        section,
        {
            "base_currency",
            "initial_cash",
            "periods_per_year",
            "risk_free_rate",
            "calendar_mode",
            "allow_short",
            "allow_fractional",
            "missing_order_policy",
            "close_on_end",
        },
    )

    initial_cash = _number(
        "portfolio",
        "initial_cash",
        _value("portfolio", section, "initial_cash", 100_000.0),
    )
    if initial_cash <= 0:
        _error("portfolio", "initial_cash", "doit être strictement supérieur à 0.")
    periods_per_year = _integer(
        "portfolio",
        "periods_per_year",
        _value("portfolio", section, "periods_per_year", 252),
    )
    if periods_per_year <= 0:
        _error("portfolio", "periods_per_year", "doit être strictement supérieur à 0.")

    return PortfolioSettings(
        base_currency=_string(
            "portfolio",
            "base_currency",
            _value("portfolio", section, "base_currency", "USD"),
            uppercase=True,
        ),
        initial_cash=initial_cash,
        periods_per_year=periods_per_year,
        risk_free_rate=_number(
            "portfolio",
            "risk_free_rate",
            _value("portfolio", section, "risk_free_rate", 0.0),
        ),
        calendar_mode=_enum(
            "portfolio",
            "calendar_mode",
            _value("portfolio", section, "calendar_mode", "union"),
            {"union", "intersection"},
        ),
        allow_short=_boolean(
            "portfolio",
            "allow_short",
            _value("portfolio", section, "allow_short", False),
        ),
        allow_fractional=_boolean(
            "portfolio",
            "allow_fractional",
            _value("portfolio", section, "allow_fractional", True),
        ),
        missing_order_policy=_enum(
            "portfolio",
            "missing_order_policy",
            _value("portfolio", section, "missing_order_policy", "carry"),
            {"drop", "carry"},
        ),
        close_on_end=_boolean(
            "portfolio",
            "close_on_end",
            _value("portfolio", section, "close_on_end", False),
        ),
    )


def _parse_execution(root: dict[str, Any]) -> ExecutionSettings:
    section = _section(root, "execution")
    _reject_unknown(
        "execution",
        section,
        {"default_fee_bps", "default_slippage_bps", "cash_buffer"},
    )
    default_fee_bps = _number(
        "execution",
        "default_fee_bps",
        _value("execution", section, "default_fee_bps", 5.0),
    )
    if default_fee_bps < 0:
        _error("execution", "default_fee_bps", "doit être positif ou nul.")
    default_slippage_bps = _number(
        "execution",
        "default_slippage_bps",
        _value("execution", section, "default_slippage_bps", 1.0),
    )
    if default_slippage_bps < 0:
        _error("execution", "default_slippage_bps", "doit être positif ou nul.")
    cash_buffer = _number(
        "execution",
        "cash_buffer",
        _value("execution", section, "cash_buffer", 0.01),
    )
    if not 0.0 <= cash_buffer < 1.0:
        _error("execution", "cash_buffer", "doit être dans [0, 1).")
    return ExecutionSettings(default_fee_bps, default_slippage_bps, cash_buffer)


def _parse_risk(root: dict[str, Any]) -> RiskSettings:
    section = _section(root, "risk")
    _reject_unknown(
        "risk",
        section,
        {"max_weight", "rebalance_schedule", "rebalance_threshold"},
    )
    max_weight = _number(
        "risk",
        "max_weight",
        _value("risk", section, "max_weight", 0.40),
    )
    if not 0.0 < max_weight <= 1.0:
        _error("risk", "max_weight", "doit être dans (0, 1].")
    rebalance_threshold = _number(
        "risk",
        "rebalance_threshold",
        _value("risk", section, "rebalance_threshold", 0.02),
    )
    if not 0.0 <= rebalance_threshold < 1.0:
        _error("risk", "rebalance_threshold", "doit être dans [0, 1).")
    return RiskSettings(
        max_weight=max_weight,
        rebalance_schedule=_enum(
            "risk",
            "rebalance_schedule",
            _value("risk", section, "rebalance_schedule", "monthly"),
            {"every_bar", "weekly", "monthly"},
        ),
        rebalance_threshold=rebalance_threshold,
    )


def _validate_strategy_value(key: str, value: Any) -> None:
    if isinstance(value, float) and not isfinite(value):
        _error("strategy", key, "NaN et Inf sont interdits dans les paramètres.")
    if isinstance(value, dict):
        for child_key, child_value in value.items():
            _validate_strategy_value(f"{key}.{child_key}", child_value)
    elif isinstance(value, list):
        for index, child_value in enumerate(value):
            _validate_strategy_value(f"{key}[{index}]", child_value)


def _parse_strategy(root: dict[str, Any]) -> StrategySettings | None:
    if "strategy" not in root:
        return None
    section = _section(root, "strategy")
    name = _string(
        "strategy",
        "name",
        _value("strategy", section, "name"),
    )
    params: dict[str, Any] = {}
    for key, value in section.items():
        if key == "name":
            continue
        _validate_strategy_value(key, value)
        params[key] = value
    return StrategySettings(name=name, params=params)


def _parse_asset(
    value: Any,
    index: int,
    base_currency: str,
    base_directory: Path,
) -> AssetSpec:
    if not isinstance(value, dict):
        _error("assets", str(index), "doit être une table TOML.")
    symbol = _string(
        "assets",
        "symbol",
        _value("assets", value, "symbol", symbol=None),
        uppercase=True,
    )
    _reject_unknown(
        "assets",
        value,
        {"symbol", "path", "currency", "fee_bps", "slippage_bps"},
        symbol,
    )
    path = _resolve_file(
        "assets",
        "path",
        _value("assets", value, "path", symbol=symbol),
        base_directory,
        symbol,
    )
    currency = _string(
        "assets",
        "currency",
        _value("assets", value, "currency", base_currency, symbol),
        symbol,
        uppercase=True,
    )
    if currency != base_currency:
        _error(
            "assets",
            "currency",
            f"la v1 impose une devise unique ; base_currency='{base_currency}'.",
            symbol,
        )

    fee_bps: float | None = None
    if "fee_bps" in value:
        fee_bps = _number("assets", "fee_bps", value["fee_bps"], symbol)
        if fee_bps < 0:
            _error("assets", "fee_bps", "doit être positif ou nul.", symbol)
    slippage_bps: float | None = None
    if "slippage_bps" in value:
        slippage_bps = _number(
            "assets",
            "slippage_bps",
            value["slippage_bps"],
            symbol,
        )
        if slippage_bps < 0:
            _error("assets", "slippage_bps", "doit être positif ou nul.", symbol)
    return AssetSpec(symbol, path, currency, fee_bps, slippage_bps)


def _parse_assets(
    root: dict[str, Any],
    base_currency: str,
    base_directory: Path,
) -> tuple[AssetSpec, ...]:
    if "assets" not in root:
        _error("assets", "", "une liste non vide est obligatoire.")
    values = root["assets"]
    if not isinstance(values, list) or not values:
        _error("assets", "", "doit être une liste non vide.")

    assets: list[AssetSpec] = []
    seen: set[str] = set()
    for index, value in enumerate(values):
        asset = _parse_asset(value, index, base_currency, base_directory)
        if asset.symbol in seen:
            _error("assets", "symbol", "symbole dupliqué.", asset.symbol)
        seen.add(asset.symbol)
        assets.append(asset)
    return tuple(assets)


def _parse_benchmark(
    root: dict[str, Any],
    base_currency: str,
    base_directory: Path,
) -> BenchmarkSettings:
    if "benchmark" not in root:
        return BenchmarkSettings()
    section = _section(root, "benchmark")
    _reject_unknown("benchmark", section, {"mode", "symbol", "path", "currency"})
    mode = _enum(
        "benchmark",
        "mode",
        _value("benchmark", section, "mode", "none"),
        {"none", "equal_weight", "asset"},
    )
    if mode != "asset":
        for key in ("symbol", "path", "currency"):
            if key in section:
                _error("benchmark", key, f"est interdit lorsque mode='{mode}'.")
        return BenchmarkSettings(mode=mode)

    symbol = _string(
        "benchmark",
        "symbol",
        _value("benchmark", section, "symbol"),
        uppercase=True,
    )
    path = _resolve_file(
        "benchmark",
        "path",
        _value("benchmark", section, "path", symbol=symbol),
        base_directory,
        symbol,
    )
    currency = _string(
        "benchmark",
        "currency",
        _value("benchmark", section, "currency", base_currency, symbol),
        symbol,
        uppercase=True,
    )
    if currency != base_currency:
        _error(
            "benchmark",
            "currency",
            f"la v1 impose une devise unique ; base_currency='{base_currency}'.",
            symbol,
        )
    return BenchmarkSettings(mode=mode, symbol=symbol, path=path, currency=currency)


def load_universe(manifest_path: str | Path) -> UniverseSpec:
    path = Path(manifest_path)
    try:
        resolved_manifest = path.resolve()
        with resolved_manifest.open("rb") as handle:
            root = tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise DataValidationError(f"Manifeste '{path}' : TOML malformé : {exc}") from exc
    except UnicodeDecodeError as exc:
        raise DataValidationError(
            f"Manifeste '{path}' : décodage UTF-8 invalide : {exc}"
        ) from exc
    except OSError as exc:
        raise DataValidationError(f"Manifeste '{path}' : lecture impossible : {exc}") from exc

    _reject_unknown(
        "racine",
        root,
        {"portfolio", "execution", "risk", "strategy", "assets", "benchmark"},
    )
    portfolio = _parse_portfolio(root)
    execution = _parse_execution(root)
    risk = _parse_risk(root)
    strategy = _parse_strategy(root)
    assets = _parse_assets(root, portfolio.base_currency, resolved_manifest.parent)
    benchmark = _parse_benchmark(root, portfolio.base_currency, resolved_manifest.parent)
    return UniverseSpec(
        portfolio=portfolio,
        execution=execution,
        risk=risk,
        strategy=strategy,
        assets=assets,
        benchmark=benchmark,
    )
