from .backtest import BacktestConfig, BacktestEngine, BacktestResult, Trade, run_backtest
from .data import DataValidationError, load_bars, read_bars
from .indicators import IndicatorConfig, IndicatorSnapshot, IndicatorSuite
from .models import PriceBar
from .strategy import SignalEvent, TrendStrategy

__version__ = "0.1.0"

__all__ = [
    "BacktestConfig",
    "BacktestEngine",
    "BacktestResult",
    "DataValidationError",
    "IndicatorConfig",
    "IndicatorSnapshot",
    "IndicatorSuite",
    "PriceBar",
    "SignalEvent",
    "Trade",
    "TrendStrategy",
    "load_bars",
    "read_bars",
    "run_backtest",
]
