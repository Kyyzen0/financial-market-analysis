from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path

from market_analysis.models import AssetSpec, MarketSlice, PriceBar
from market_analysis.universe import (
    BenchmarkSettings,
    ExecutionSettings,
    PortfolioSettings,
    RiskSettings,
    StrategySettings,
    UniverseSpec,
    WalkForwardSettings,
)


def make_universe(
    symbols: tuple[str, ...] = ("A",),
    currencies: dict[str, str] | None = None,
    initial_cash: float = 1_000.0,
    allow_short: bool = False,
    close_on_end: bool = False,
    missing_policy: str = "carry",
    fee_bps: float = 0.0,
    slippage_bps: float = 0.0,
    fx_fee_bps: float = 0.0,
    borrow_rate_annual: float = 0.0,
    margin_rate_annual: float = 0.0,
    cash_buffer: float = 0.0,
    max_weight: float = 1.0,
    max_gross_exposure: float = 1.0,
    max_net_exposure: float | None = None,
    strategy_name: str = "fixed_weights",
    strategy_params: dict[str, object] | None = None,
    fx_rates: tuple[object, ...] = (),
    benchmark: BenchmarkSettings | None = None,
    walk_forward: WalkForwardSettings | None = None,
) -> UniverseSpec:
    currencies = currencies or {}
    return UniverseSpec(
        portfolio=PortfolioSettings(
            initial_cash=initial_cash,
            allow_short=allow_short,
            close_on_end=close_on_end,
            missing_order_policy=missing_policy,
            borrow_rate_annual=borrow_rate_annual,
            margin_rate_annual=margin_rate_annual,
        ),
        execution=ExecutionSettings(
            default_fee_bps=fee_bps,
            default_slippage_bps=slippage_bps,
            cash_buffer=cash_buffer,
            fx_fee_bps=fx_fee_bps,
        ),
        risk=RiskSettings(
            max_weight=max_weight,
            rebalance_schedule="every_bar",
            rebalance_threshold=0.0,
            max_gross_exposure=max_gross_exposure,
            max_net_exposure=max_net_exposure,
        ),
        strategy=StrategySettings(strategy_name, strategy_params or {}),
        assets=tuple(
            AssetSpec(
                symbol,
                Path(f"{symbol.lower()}.csv"),
                currencies.get(symbol, "USD"),
            )
            for symbol in symbols
        ),
        benchmark=benchmark or BenchmarkSettings(),
        fx_rates=fx_rates,
        walk_forward=walk_forward,
    )


def day_slice(
    day: int,
    prices: dict[str, float | tuple[float, float]],
) -> MarketSlice:
    timestamp = datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(days=day - 1)
    bars = {}
    for symbol, values in prices.items():
        open_price, close = values if isinstance(values, tuple) else (values, values)
        bars[symbol] = PriceBar(
            timestamp,
            open_price,
            max(open_price, close) + 1.0,
            min(open_price, close) - 1.0,
            close,
            1_000.0,
        )
    return MarketSlice(timestamp, bars)


class SequenceStrategy:
    def __init__(self, *targets: dict[str, float] | None) -> None:
        self.targets = iter(targets)

    def on_slice(self, market_slice, indicators):
        return next(self.targets, None)


class NoTradesStrategy:
    def on_slice(self, market_slice, indicators):
        return None


def write_price_csv(
    path: Path,
    rows: list[tuple[int, float, float]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("timestamp", "open", "high", "low", "close", "volume"))
        for day, open_price, close in rows:
            timestamp = datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(
                days=day - 1
            )
            writer.writerow(
                (
                    timestamp.isoformat(),
                    open_price,
                    max(open_price, close) + 1.0,
                    max(1e-8, min(open_price, close) - 1.0),
                    close,
                    1_000.0,
                )
            )
