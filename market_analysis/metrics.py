from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from math import isfinite, sqrt

from .models import PriceBar


def _finite(value: float, name: str) -> float:
    normalized = float(value)
    if not isfinite(normalized):
        raise ValueError(f"{name} doit être un nombre fini.")
    return normalized


@dataclass(slots=True)
class WelfordAccumulator:
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, value: float) -> None:
        value = _finite(value, "value")
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)

    def variance(self, ddof: int = 1) -> float | None:
        if self.count <= ddof:
            return None
        return max(0.0, self.m2) / (self.count - ddof)

    def std(self, ddof: int = 1) -> float | None:
        variance = self.variance(ddof)
        return sqrt(variance) if variance is not None else None


@dataclass(slots=True)
class BivariateAccumulator:
    n: int = 0
    mean_x: float = 0.0
    mean_y: float = 0.0
    m2_x: float = 0.0
    m2_y: float = 0.0
    co_moment: float = 0.0

    def update(self, x: float, y: float) -> None:
        x = _finite(x, "x")
        y = _finite(y, "y")
        self.n += 1
        dx = x - self.mean_x
        self.mean_x += dx / self.n
        dy = y - self.mean_y
        self.mean_y += dy / self.n
        dx2 = x - self.mean_x
        dy2 = y - self.mean_y
        self.m2_x += dx * dx2
        self.m2_y += dy * dy2
        self.co_moment += dx * dy2

    def variance_x(self, ddof: int = 1) -> float | None:
        if self.n <= ddof:
            return None
        return max(0.0, self.m2_x) / (self.n - ddof)

    def variance_y(self, ddof: int = 1) -> float | None:
        if self.n <= ddof:
            return None
        return max(0.0, self.m2_y) / (self.n - ddof)

    def covariance(self, ddof: int = 1) -> float | None:
        if self.n <= ddof:
            return None
        return self.co_moment / (self.n - ddof)

    def correlation(self) -> float | None:
        if self.n < 2 or self.m2_x <= 0.0 or self.m2_y <= 0.0:
            return None
        value = self.co_moment / sqrt(self.m2_x * self.m2_y)
        return max(-1.0, min(1.0, value))


@dataclass(slots=True)
class _CorrelationAssetState:
    last_close: float | None = None
    last_seen_slice_idx: int | None = None
    returns: WelfordAccumulator | None = None

    def __post_init__(self) -> None:
        if self.returns is None:
            self.returns = WelfordAccumulator()


class OnlineCorrelationMatrix:
    def __init__(self, symbols: Iterable[str] = ()) -> None:
        self._symbols = {symbol.strip().upper() for symbol in symbols}
        self._states = {symbol: _CorrelationAssetState() for symbol in self._symbols}
        self._pairs: dict[tuple[str, str], BivariateAccumulator] = {}
        self._last_slice_idx: int | None = None

    def _state(self, symbol: str) -> _CorrelationAssetState:
        if symbol not in self._states:
            self._symbols.add(symbol)
            self._states[symbol] = _CorrelationAssetState()
        return self._states[symbol]

    def update(self, slice_idx: int, bars: Mapping[str, PriceBar]) -> None:
        if self._last_slice_idx is not None and slice_idx <= self._last_slice_idx:
            raise ValueError("slice_idx doit être strictement croissant.")
        periodic_returns: dict[str, float | None] = {}
        closes: dict[str, float] = {}
        for raw_symbol, bar in bars.items():
            symbol = raw_symbol.strip().upper()
            closes[symbol] = bar.close
            state = self._state(symbol)
            periodic_return: float | None = None
            if (
                state.last_close is not None
                and state.last_seen_slice_idx == slice_idx - 1
            ):
                periodic_return = bar.close / state.last_close - 1.0
            periodic_returns[symbol] = periodic_return

        present = sorted(periodic_returns)
        for index, left in enumerate(present):
            left_return = periodic_returns[left]
            if left_return is None:
                continue
            for right in present[index + 1 :]:
                right_return = periodic_returns[right]
                if right_return is None:
                    continue
                pair = (left, right)
                accumulator = self._pairs.get(pair)
                if accumulator is None:
                    accumulator = BivariateAccumulator()
                    self._pairs[pair] = accumulator
                accumulator.update(left_return, right_return)

        for symbol, periodic_return in periodic_returns.items():
            state = self._states[symbol]
            if periodic_return is not None:
                assert state.returns is not None
                state.returns.update(periodic_return)
            state.last_close = closes[symbol]
            state.last_seen_slice_idx = slice_idx
        self._last_slice_idx = slice_idx

    def correlation_matrix(self) -> dict[str, dict[str, float | None]]:
        symbols = sorted(self._symbols)
        matrix: dict[str, dict[str, float | None]] = {}
        for left in symbols:
            row: dict[str, float | None] = {}
            for right in symbols:
                if left == right:
                    state = self._states[left]
                    assert state.returns is not None
                    row[right] = (
                        1.0
                        if state.returns.count >= 2 and state.returns.m2 > 0.0
                        else None
                    )
                    continue
                pair = (left, right) if left < right else (right, left)
                accumulator = self._pairs.get(pair)
                row[right] = accumulator.correlation() if accumulator else None
            matrix[left] = row
        return matrix

    def sample_counts(self) -> dict[str, dict[str, int]]:
        symbols = sorted(self._symbols)
        counts: dict[str, dict[str, int]] = {}
        for left in symbols:
            row: dict[str, int] = {}
            for right in symbols:
                if left == right:
                    state = self._states[left]
                    assert state.returns is not None
                    row[right] = state.returns.count
                    continue
                pair = (left, right) if left < right else (right, left)
                accumulator = self._pairs.get(pair)
                row[right] = accumulator.n if accumulator else 0
            counts[left] = row
        return counts


class ReturnMetricsAccumulator:
    def __init__(
        self,
        initial_nav: float,
        periods_per_year: int = 252,
        risk_free_rate: float = 0.0,
    ) -> None:
        self.initial_nav = _finite(initial_nav, "initial_nav")
        self.periods_per_year = periods_per_year
        self.rf_per_period = risk_free_rate / periods_per_year
        self.first_ts: datetime | None = None
        self.last_ts: datetime | None = None
        self.prev_nav: float | None = None
        self.nav_sum = 0.0
        self.periods_observed = 0
        self.returns = WelfordAccumulator()
        self.downside_squares = 0.0
        self.peak_nav = self.initial_nav
        self.max_drawdown = 0.0
        self.current_dd_duration_bars = 0
        self.max_drawdown_duration_bars = 0
        self.gross_exposure_sum = 0.0
        self.cash_weight_sum = 0.0
        self.last_period_return: float | None = None

    @property
    def final_nav(self) -> float:
        return self.prev_nav if self.prev_nav is not None else self.initial_nav

    @property
    def avg_nav(self) -> float:
        return self.nav_sum / self.periods_observed if self.periods_observed else self.initial_nav

    @property
    def current_drawdown(self) -> float:
        if self.peak_nav <= 0.0 or self.prev_nav is None:
            return 0.0
        return max(0.0, (self.peak_nav - self.prev_nav) / self.peak_nav)

    def update(
        self,
        timestamp: datetime,
        nav: float,
        gross_exposure: float = 0.0,
        cash_weight: float = 0.0,
    ) -> None:
        nav = _finite(nav, "nav")
        if self.first_ts is None:
            self.first_ts = timestamp
        self.last_ts = timestamp
        self.last_period_return = None
        if self.prev_nav is not None and self.prev_nav > 0.0:
            periodic_return = nav / self.prev_nav - 1.0
            self.last_period_return = periodic_return
            excess_return = periodic_return - self.rf_per_period
            self.returns.update(excess_return)
            downside = min(excess_return, 0.0)
            self.downside_squares += downside * downside

        self.peak_nav = max(self.peak_nav, nav)
        if self.peak_nav > 0.0:
            drawdown = (self.peak_nav - nav) / self.peak_nav
            self.max_drawdown = max(self.max_drawdown, drawdown)
        if nav < self.peak_nav:
            self.current_dd_duration_bars += 1
            self.max_drawdown_duration_bars = max(
                self.max_drawdown_duration_bars,
                self.current_dd_duration_bars,
            )
        else:
            self.current_dd_duration_bars = 0

        self.gross_exposure_sum += gross_exposure
        self.cash_weight_sum += cash_weight
        self.nav_sum += nav
        self.periods_observed += 1
        self.prev_nav = nav

    @property
    def total_return(self) -> float:
        if self.initial_nav <= 0.0:
            return 0.0
        return self.final_nav / self.initial_nav - 1.0

    @property
    def cagr(self) -> float | None:
        if (
            self.first_ts is None
            or self.last_ts is None
            or self.last_ts <= self.first_ts
            or self.final_nav <= 0.0
            or self.initial_nav <= 0.0
        ):
            return None
        elapsed_years = (self.last_ts - self.first_ts).total_seconds() / 31_557_600.0
        return (self.final_nav / self.initial_nav) ** (1.0 / elapsed_years) - 1.0

    @property
    def volatility(self) -> float | None:
        deviation = self.returns.std(ddof=1)
        return deviation * sqrt(self.periods_per_year) if deviation is not None else None

    @property
    def sharpe(self) -> float | None:
        deviation = self.returns.std(ddof=1)
        if deviation is None or deviation == 0.0:
            return None
        return self.returns.mean / deviation * sqrt(self.periods_per_year)

    @property
    def sortino(self) -> float | None:
        if self.returns.count == 0:
            return None
        downside_deviation = sqrt(self.downside_squares / self.returns.count)
        if downside_deviation == 0.0:
            return None
        return self.returns.mean / downside_deviation * sqrt(self.periods_per_year)

    @property
    def calmar(self) -> float | None:
        if self.cagr is None or self.max_drawdown == 0.0:
            return None
        return self.cagr / abs(self.max_drawdown)

    @property
    def avg_gross_exposure(self) -> float:
        return self.gross_exposure_sum / self.periods_observed if self.periods_observed else 0.0

    @property
    def avg_cash_weight(self) -> float:
        return self.cash_weight_sum / self.periods_observed if self.periods_observed else 0.0

    def turnover(self, traded_notional: float) -> float:
        return traded_notional / self.avg_nav if self.avg_nav > 0.0 else 0.0

    def annualized_turnover(self, traded_notional: float) -> float:
        """Turnover two-way annualisé par periods_per_year / périodes observées."""
        if self.periods_observed == 0:
            return 0.0
        return self.turnover(traded_notional) * self.periods_per_year / self.periods_observed


class ExitMetricsAccumulator:
    def __init__(self) -> None:
        self.exits_count = 0
        self.winning_exits = 0
        self.losing_exits = 0
        self.breakeven_exits = 0
        self.gross_profit = 0.0
        self.gross_loss = 0.0
        self.total_realized_pnl = 0.0
        self.current_loss_streak = 0
        self.max_consecutive_losses = 0

    def update(self, realized_pnl: float) -> None:
        realized_pnl = _finite(realized_pnl, "realized_pnl")
        self.exits_count += 1
        self.total_realized_pnl += realized_pnl
        if realized_pnl > 0.0:
            self.winning_exits += 1
            self.gross_profit += realized_pnl
            self.current_loss_streak = 0
        elif realized_pnl < 0.0:
            self.losing_exits += 1
            self.gross_loss += realized_pnl
            self.current_loss_streak += 1
            self.max_consecutive_losses = max(
                self.max_consecutive_losses,
                self.current_loss_streak,
            )
        else:
            self.breakeven_exits += 1
            self.current_loss_streak = 0

    @property
    def win_rate(self) -> float | None:
        return self.winning_exits / self.exits_count if self.exits_count else None

    @property
    def profit_factor(self) -> float | None:
        if self.gross_loss >= 0.0:
            return None
        return self.gross_profit / abs(self.gross_loss)

    @property
    def avg_win(self) -> float | None:
        return self.gross_profit / self.winning_exits if self.winning_exits else None

    @property
    def avg_loss(self) -> float | None:
        return self.gross_loss / self.losing_exits if self.losing_exits else None

    @property
    def expectancy_per_exit(self) -> float | None:
        return self.total_realized_pnl / self.exits_count if self.exits_count else None


class BenchmarkComparisonAccumulator:
    def __init__(self, periods_per_year: int = 252) -> None:
        self.periods_per_year = periods_per_year
        self.pair = BivariateAccumulator()
        self.active = WelfordAccumulator()
        self.portfolio_growth = 1.0
        self.benchmark_growth = 1.0
        self.first_ts: datetime | None = None
        self.last_ts: datetime | None = None

    def start(self, timestamp: datetime) -> None:
        if self.first_ts is None:
            self.first_ts = timestamp
        self.last_ts = timestamp

    def update(
        self,
        r_p: float,
        r_b: float,
        timestamp: datetime | None = None,
    ) -> None:
        r_p = _finite(r_p, "r_p")
        r_b = _finite(r_b, "r_b")
        self.pair.update(r_p, r_b)
        self.active.update(r_p - r_b)
        self.portfolio_growth *= 1.0 + r_p
        self.benchmark_growth *= 1.0 + r_b
        if timestamp is not None:
            self.start(timestamp)

    @property
    def excess_total_return(self) -> float | None:
        if self.pair.n == 0:
            return None
        return self.portfolio_growth - self.benchmark_growth

    @property
    def excess_cagr(self) -> float | None:
        if self.pair.n == 0 or self.portfolio_growth <= 0.0 or self.benchmark_growth <= 0.0:
            return None
        if self.first_ts is not None and self.last_ts is not None and self.last_ts > self.first_ts:
            years = (self.last_ts - self.first_ts).total_seconds() / 31_557_600.0
        else:
            years = self.pair.n / self.periods_per_year
        if years <= 0.0:
            return None
        portfolio_cagr = self.portfolio_growth ** (1.0 / years) - 1.0
        benchmark_cagr = self.benchmark_growth ** (1.0 / years) - 1.0
        return portfolio_cagr - benchmark_cagr

    @property
    def tracking_error(self) -> float | None:
        deviation = self.active.std(ddof=1)
        return deviation * sqrt(self.periods_per_year) if deviation is not None else None

    @property
    def information_ratio(self) -> float | None:
        tracking_error = self.tracking_error
        if tracking_error is None or tracking_error == 0.0:
            return None
        return self.active.mean * self.periods_per_year / tracking_error

    @property
    def beta(self) -> float | None:
        variance = self.pair.variance_y(ddof=1)
        covariance = self.pair.covariance(ddof=1)
        if variance is None or variance <= 0.0 or covariance is None:
            return None
        return covariance / variance
