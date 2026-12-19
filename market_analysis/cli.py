from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from .backtest import BacktestConfig, BacktestEngine, BacktestResult
from .data import read_bars
from .indicators import IndicatorConfig
from .models import PortfolioResult
from .portfolio import run_portfolio
from .universe import load_universe


def _indicator_config(args: argparse.Namespace) -> IndicatorConfig:
    return IndicatorConfig(
        fast_period=args.fast,
        slow_period=args.slow,
        rsi_period=args.rsi,
        atr_period=args.atr,
        bollinger_period=args.bollinger,
        bollinger_std=args.bollinger_std,
        macd_fast_period=args.macd_fast,
        macd_slow_period=args.macd_slow,
        macd_signal_period=args.macd_signal,
    )


def _backtest_config(args: argparse.Namespace) -> BacktestConfig:
    return BacktestConfig(
        initial_cash=args.initial_cash,
        fee_bps=args.fee_bps,
        slippage_bps=args.slippage_bps,
        periods_per_year=args.periods_per_year,
        rsi_threshold=None if args.no_rsi_filter else args.rsi_threshold,
    )


def _format(value: float | None, suffix: str = "") -> str:
    return "N/A" if value is None else f"{value:.2f}{suffix}"


def _print_summary(result: BacktestResult) -> None:
    latest = result.latest_indicators
    print("Analyse de marché")
    print(f"Période : {result.start.isoformat()} → {result.end.isoformat()}")
    print(f"Barres analysées : {result.bar_count}")
    print(f"Dernier cours : {latest.close:.2f}")
    print(
        "SMA rapide / lente : "
        f"{_format(latest.sma_fast)} / {_format(latest.sma_slow)}"
    )
    print(f"RSI : {_format(latest.rsi)}")
    print(f"ATR : {_format(latest.atr)}")
    if latest.macd:
        print(
            "MACD ligne / signal : "
            f"{_format(latest.macd.line)} / {_format(latest.macd.signal)}"
        )
    if latest.bollinger:
        print(
            "Bandes de Bollinger haute / basse : "
            f"{latest.bollinger.upper:.2f} / {latest.bollinger.lower:.2f}"
        )
    print("Performance")
    print(f"Valeur finale : {result.final_value:.2f}")
    print(f"Rendement total : {_format(result.total_return_pct, ' %')}")
    print(f"Rendement annualisé : {_format(result.cagr_pct, ' %')}")
    print(f"Ratio de Sharpe : {_format(result.sharpe_ratio)}")
    print(f"Ratio de Sortino : {_format(result.sortino_ratio)}")
    print(f"Volatilité annualisée : {_format(result.annualized_volatility_pct, ' %')}")
    print(f"Drawdown maximal : {_format(result.max_drawdown_pct, ' %')}")
    print(f"Exposition : {_format(result.exposure_pct, ' %')}")
    print(f"Trades clôturés : {len(result.trades)}")
    print(f"Trades gagnants : {_format(result.win_rate_pct, ' %')}")
    print(f"Position ouverte : {'oui' if result.open_position else 'non'}")


def _analyze(args: argparse.Namespace) -> int:
    result = BacktestEngine(
        config=_backtest_config(args),
        indicator_config=_indicator_config(args),
    ).run(read_bars(args.csv))

    serialized = json.dumps(
        result.to_dict(),
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )
    if args.output:
        args.output.write_text(serialized + "\n", encoding="utf-8")
    if args.json:
        print(serialized)
    else:
        _print_summary(result)
        if args.output:
            print(f"Rapport JSON : {args.output}")
    return 0


def _print_portfolio_summary(result: PortfolioResult) -> None:
    print("Portfolio multi-actifs")
    print(f"NAV initiale : {result.initial_cash:.2f}")
    print(f"NAV finale : {result.final_nav:.2f}")
    print(f"Cash final : {result.final_cash:.2f}")
    print(f"Rendement total : {_format(result.total_return_pct, ' %')}")
    print(f"Rendement annualisé : {_format(result.cagr_pct, ' %')}")
    print(f"Volatilité annualisée : {_format(result.annualized_volatility_pct, ' %')}")
    print(f"Ratio de Sharpe : {_format(result.sharpe_ratio)}")
    print(f"Ratio de Sortino : {_format(result.sortino_ratio)}")
    print(f"Drawdown maximal : {_format(result.max_drawdown_pct, ' %')}")
    print(f"Calmar : {_format(result.calmar)}")
    print(f"Frais totaux : {result.total_fees:.2f}")
    print(f"Slippage total : {result.total_slippage_cost:.2f}")
    print(f"Turnover two-way : {_format(result.turnover * 100.0, ' %')}")
    print(f"Turnover annualisé : {_format(result.annualized_turnover * 100.0, ' %')}")
    print(f"Profit Factor : {_format(result.profit_factor)}")
    win_rate = result.win_rate * 100.0 if result.win_rate is not None else None
    print(f"Win Rate (sorties) : {_format(win_rate, ' %')}")
    print(f"Max Pertes Consécutives : {result.max_consecutive_losses}")
    print(f"Exécutions : {result.fills_count}")
    print("Actifs")
    print(
        "Symbole | Quantité | Valeur | PnL réalisé | PnL latent | "
        "PnL total | Contribution | Frais"
    )
    for asset in result.assets:
        print(
            f"{asset.symbol} | {asset.final_quantity:.8g} | "
            f"{asset.market_value:.2f} | {asset.realized_pnl:.2f} | "
            f"{asset.unrealized_pnl:.2f} | {asset.total_pnl:.2f} | "
            f"{_format(asset.pnl_contribution_pct * 100.0, ' %')} | "
            f"{asset.total_fees:.2f}"
        )
    if result.benchmark is not None:
        benchmark = result.benchmark
        print(f"Benchmark ({benchmark.mode})")
        benchmark_return = benchmark.total_return * 100.0
        print(f"Rendement benchmark : {_format(benchmark_return, ' %')}")
        excess_return = (
            benchmark.excess_total_return * 100.0
            if benchmark.excess_total_return is not None
            else None
        )
        print(f"Excès de rendement : {_format(excess_return, ' %')}")
        print(f"Tracking error : {_format(benchmark.tracking_error)}")
        print(f"Information ratio : {_format(benchmark.information_ratio)}")
        print(f"Beta : {_format(benchmark.beta)}")
    if 2 <= len(result.assets) <= 8:
        symbols = [asset.symbol for asset in result.assets]
        print("Matrice de corrélation")
        print("Symbole | " + " | ".join(symbols))
        for left in symbols:
            values = [
                _format(result.correlation_matrix.get(left, {}).get(right))
                for right in symbols
            ]
            print(f"{left} | " + " | ".join(values))
    else:
        print("Matrice de corrélation disponible via --json / --output.")


def _portfolio(args: argparse.Namespace) -> int:
    universe = load_universe(args.manifest)
    result = run_portfolio(
        universe,
        equity_csv_path=args.equity_csv,
        trades_csv_path=args.trades_csv,
        retain_fills=not args.no_fills,
    )
    serialized = json.dumps(
        result.to_dict(),
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )
    if args.output:
        args.output.write_text(serialized + "\n", encoding="utf-8")
    if args.json:
        print(serialized)
    else:
        _print_portfolio_summary(result)
        if args.output:
            print(f"Rapport JSON : {args.output}")
        if args.equity_csv:
            print(f"Export équité CSV : {args.equity_csv}")
        if args.trades_csv:
            print(f"Export exécutions CSV : {args.trades_csv}")
    return 0


def _validate(args: argparse.Namespace) -> int:
    count = 0
    first = None
    last = None
    for bar in read_bars(args.csv):
        if first is None:
            first = bar.timestamp
        last = bar.timestamp
        count += 1
    print(f"OK : {count} barres valides, du {first.isoformat()} au {last.isoformat()}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="market-analysis",
        description="Analyse technique et backtesting de données OHLCV.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate", help="Valider un fichier OHLCV CSV.")
    validate.add_argument("csv", type=Path)
    validate.set_defaults(handler=_validate)

    analyze = subparsers.add_parser("analyze", help="Analyser et backtester un CSV.")
    analyze.add_argument("csv", type=Path)
    analyze.add_argument("--fast", type=int, default=20, help="Période de la SMA rapide.")
    analyze.add_argument("--slow", type=int, default=50, help="Période de la SMA lente.")
    analyze.add_argument("--rsi", type=int, default=14, help="Période du RSI.")
    analyze.add_argument("--atr", type=int, default=14, help="Période de l’ATR.")
    analyze.add_argument("--bollinger", type=int, default=20, help="Période des bandes de Bollinger.")
    analyze.add_argument("--bollinger-std", type=float, default=2.0)
    analyze.add_argument("--macd-fast", type=int, default=12)
    analyze.add_argument("--macd-slow", type=int, default=26)
    analyze.add_argument("--macd-signal", type=int, default=9)
    analyze.add_argument("--initial-cash", type=float, default=100_000.0)
    analyze.add_argument("--fee-bps", type=float, default=5.0, help="Frais en points de base.")
    analyze.add_argument("--slippage-bps", type=float, default=1.0, help="Slippage en points de base.")
    analyze.add_argument("--periods-per-year", type=int, default=252)
    analyze.add_argument("--rsi-threshold", type=float, default=50.0)
    analyze.add_argument("--no-rsi-filter", action="store_true")
    analyze.add_argument("--output", type=Path, help="Écrire le rapport JSON complet.")
    analyze.add_argument("--json", action="store_true", help="Afficher le JSON au lieu du résumé.")
    analyze.set_defaults(handler=_analyze)

    portfolio = subparsers.add_parser(
        "portfolio",
        help="Exécuter un portefeuille multi-actifs depuis un manifeste TOML.",
    )
    portfolio.add_argument("manifest", type=Path)
    portfolio.add_argument("--output", type=Path, help="Écrire le rapport JSON complet.")
    portfolio.add_argument("--json", action="store_true", help="Afficher le JSON au lieu du résumé.")
    portfolio.add_argument("--equity-csv", type=Path, help="Exporter la courbe d’équité en streaming.")
    portfolio.add_argument("--trades-csv", type=Path, help="Exporter chaque exécution en streaming.")
    portfolio.add_argument(
        "--no-fills",
        action="store_true",
        help="Ne pas conserver les exécutions dans le rapport JSON.",
    )
    portfolio.set_defaults(handler=_portfolio)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (OSError, ValueError, OverflowError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 2
