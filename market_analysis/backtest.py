from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime
from math import isfinite, sqrt
from typing import cast

from .indicators import IndicatorConfig, IndicatorSnapshot, IndicatorSuite
from .models import PriceBar
from .strategy import SignalEvent, TrendStrategy


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    initial_cash: float = 100_000.0
    fee_bps: float = 5.0
    slippage_bps: float = 1.0
    periods_per_year: int = 252
    rsi_threshold: float | None = 50.0

    def __post_init__(self) -> None:
        values = (self.initial_cash, self.fee_bps, self.slippage_bps)
        if not all(isfinite(value) for value in values):
            raise ValueError("Les paramètres financiers doivent être des nombres finis.")
        if self.initial_cash <= 0:
            raise ValueError("initial_cash doit être strictement positif.")
        if not 0 <= self.fee_bps < 10_000:
            raise ValueError("fee_bps doit être compris entre 0 et 10 000 exclus.")
        if not 0 <= self.slippage_bps < 10_000:
            raise ValueError("slippage_bps doit être compris entre 0 et 10 000 exclus.")
        if self.periods_per_year < 1:
            raise ValueError("periods_per_year doit être supérieur ou égal à 1.")
        if self.rsi_threshold is not None and (
            not isfinite(self.rsi_threshold) or not 0 <= self.rsi_threshold <= 100
        ):
            raise ValueError("rsi_threshold doit être compris entre 0 et 100.")

    def to_dict(self) -> dict[str, float | int | None]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class Trade:
    entry_timestamp: datetime
    exit_timestamp: datetime
    entry_price: float
    exit_price: float
    quantity: float
    net_pnl: float
    return_pct: float

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["entry_timestamp"] = self.entry_timestamp.isoformat()
        payload["exit_timestamp"] = self.exit_timestamp.isoformat()
        return payload


@dataclass(frozen=True, slots=True)
class BacktestResult:
    config: BacktestConfig
    indicator_config: IndicatorConfig
    start: datetime
    end: datetime
    bar_count: int
    latest_indicators: IndicatorSnapshot
    final_value: float
    total_return_pct: float
    cagr_pct: float | None
    sharpe_ratio: float | None
    sortino_ratio: float | None
    annualized_volatility_pct: float | None
    max_drawdown_pct: float
    exposure_pct: float
    win_rate_pct: float | None
    open_position: bool
    trades: tuple[Trade, ...]
    signals: tuple[SignalEvent, ...]

    def to_dict(self) -> dict[str, object]:
        volatility = self.annualized_volatility_pct
        return {
            "config": {
                "backtest": self.config.to_dict(),
                "indicators": self.indicator_config.to_dict(),
            },
            "period": {
                "start": self.start.isoformat(),
                "end": self.end.isoformat(),
                "bars": self.bar_count,
            },
            "latest_indicators": self.latest_indicators.to_dict(),
            "performance": {
                "initial_cash": self.config.initial_cash,
                "final_value": self.final_value,
                "total_return_pct": self.total_return_pct,
                "cagr_pct": self.cagr_pct,
                "sharpe_ratio": self.sharpe_ratio,
                "sortino_ratio": self.sortino_ratio,
                "annualized_volatility_pct": volatility,
                "max_drawdown_pct": self.max_drawdown_pct,
                "exposure_pct": self.exposure_pct,
                "trade_count": len(self.trades),
                "win_rate_pct": self.win_rate_pct,
                "open_position": self.open_position,
            },
            "trades": [trade.to_dict() for trade in self.trades],
            "signals": [signal.to_dict() for signal in self.signals],
        }


@dataclass(frozen=True, slots=True)
class _Entry:
    timestamp: datetime
    price: float
    quantity: float
    total_cost: float


class _ReturnStats:
    __slots__ = ("count", "mean", "m2", "downside_squares")

    def __init__(self) -> None:
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.downside_squares = 0.0

    def update(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)
        downside = min(value, 0.0)
        self.downside_squares += downside * downside

    def sample_deviation(self) -> float | None:
        if self.count < 2:
            return None
        return sqrt(max(self.m2 / (self.count - 1), 0.0))

    def sharpe(self, periods_per_year: int) -> float | None:
        deviation = self.sample_deviation()
        if deviation is None or deviation == 0:
            return None
        return self.mean / deviation * sqrt(periods_per_year)

    def sortino(self, periods_per_year: int) -> float | None:
        if self.count == 0:
            return None
        downside_deviation = sqrt(self.downside_squares / self.count)
        if downside_deviation == 0:
            return None
        return self.mean / downside_deviation * sqrt(periods_per_year)

    def annualized_volatility(self, periods_per_year: int) -> float | None:
        deviation = self.sample_deviation()
        if deviation is None:
            return None
        return deviation * sqrt(periods_per_year)


class BacktestEngine:
    __slots__ = ("config", "indicator_config", "strategy")

    def __init__(
        self,
        config: BacktestConfig | None = None,
        indicator_config: IndicatorConfig | None = None,
    ) -> None:
        self.config = config or BacktestConfig()
        self.indicator_config = indicator_config or IndicatorConfig()
        self.strategy = TrendStrategy(self.config.rsi_threshold)

    def run(self, bars: Iterable[PriceBar]) -> BacktestResult:
        suite = IndicatorSuite(self.indicator_config)
        fee_rate = self.config.fee_bps / 10_000.0
        slippage_rate = self.config.slippage_bps / 10_000.0

        cash = self.config.initial_cash
        quantity = 0.0
        entry: _Entry | None = None
        executed_target = 0
        pending_target: int | None = None
        previous_signal_target: int | None = None

        start: datetime | None = None
        end: datetime | None = None
        latest: IndicatorSnapshot | None = None
        previous_value: float | None = None
        peak_value = self.config.initial_cash
        max_drawdown = 0.0
        bar_count = 0
        exposure_bars = 0
        stats = _ReturnStats()
        trades: list[Trade] = []
        signals: list[SignalEvent] = []

        for bar in bars:
            if start is None:
                start = bar.timestamp
            end = bar.timestamp

            if pending_target is not None and pending_target != executed_target:
                if pending_target == 1:
                    execution_price = bar.open * (1.0 + slippage_rate)
                    budget = cash
                    quantity = budget / (execution_price * (1.0 + fee_rate))
                    entry = _Entry(
                        timestamp=bar.timestamp,
                        price=execution_price,
                        quantity=quantity,
                        total_cost=budget,
                    )
                    cash = 0.0
                else:
                    if entry is None:
                        raise RuntimeError("Une position vendeuse nécessite une entrée.")
                    execution_price = bar.open * (1.0 - slippage_rate)
                    notional = quantity * execution_price
                    net_proceeds = notional * (1.0 - fee_rate)
                    cash += net_proceeds
                    net_pnl = net_proceeds - entry.total_cost
                    trades.append(
                        Trade(
                            entry_timestamp=entry.timestamp,
                            exit_timestamp=bar.timestamp,
                            entry_price=entry.price,
                            exit_price=execution_price,
                            quantity=quantity,
                            net_pnl=net_pnl,
                            return_pct=net_pnl / entry.total_cost * 100.0,
                        )
                    )
                    quantity = 0.0
                    entry = None
                executed_target = pending_target

            pending_target = None
            snapshot = suite.update(bar)
            latest = snapshot
            new_target = self.strategy.target_position(snapshot)
            if new_target is not None:
                if new_target != previous_signal_target:
                    signals.append(
                        SignalEvent(
                            timestamp=bar.timestamp,
                            target_position=new_target,
                            close=bar.close,
                            fast_sma=cast(float, snapshot.sma_fast),
                            slow_sma=cast(float, snapshot.sma_slow),
                            rsi=snapshot.rsi,
                        )
                    )
                previous_signal_target = new_target
                pending_target = new_target

            portfolio_value = cash + quantity * bar.close
            if previous_value is not None and previous_value > 0:
                stats.update(portfolio_value / previous_value - 1.0)
            previous_value = portfolio_value
            bar_count += 1

            if quantity > 0:
                exposure_bars += 1
            peak_value = max(peak_value, portfolio_value)
            if peak_value > 0:
                drawdown = (peak_value - portfolio_value) / peak_value
                max_drawdown = max(max_drawdown, drawdown)

        if start is None or end is None or latest is None:
            raise ValueError("Le backtest nécessite au moins une barre de prix.")

        final_value = cash + quantity * latest.close
        total_return = final_value / self.config.initial_cash - 1.0
        elapsed_years = (end - start).total_seconds() / 31_557_600.0
        cagr: float | None = None
        if elapsed_years > 0 and final_value > 0:
            cagr = ((final_value / self.config.initial_cash) ** (1.0 / elapsed_years) - 1.0) * 100.0

        volatility = stats.annualized_volatility(self.config.periods_per_year)
        win_rate: float | None = None
        if trades:
            win_rate = sum(trade.net_pnl > 0 for trade in trades) / len(trades) * 100.0

        return BacktestResult(
            config=self.config,
            indicator_config=self.indicator_config,
            start=start,
            end=end,
            bar_count=bar_count,
            latest_indicators=latest,
            final_value=final_value,
            total_return_pct=total_return * 100.0,
            cagr_pct=cagr,
            sharpe_ratio=stats.sharpe(self.config.periods_per_year),
            sortino_ratio=stats.sortino(self.config.periods_per_year),
            annualized_volatility_pct=volatility * 100.0 if volatility is not None else None,
            max_drawdown_pct=max_drawdown * 100.0,
            exposure_pct=exposure_bars / bar_count * 100.0,
            win_rate_pct=win_rate,
            open_position=quantity > 0,
            trades=tuple(trades),
            signals=tuple(signals),
        )


def run_backtest(
    bars: Iterable[PriceBar],
    config: BacktestConfig | None = None,
    indicator_config: IndicatorConfig | None = None,
) -> BacktestResult:
    return BacktestEngine(config, indicator_config).run(bars)
