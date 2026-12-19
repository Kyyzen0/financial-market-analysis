from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Iterator
from contextlib import ExitStack
from itertools import chain
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from .backtest import BacktestConfig, BacktestEngine, BacktestResult
from .data import DataValidationError, iter_asset_slices, read_bars
from .indicators import IndicatorConfig, IndicatorSnapshot, IndicatorSuite
from .models import PortfolioResult, WalkForwardResult
from .portfolio import run_portfolio
from .universe import load_universe
from .walkforward import run_walk_forward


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
    print(f"Net Exposure : {_format(result.avg_net_exposure * 100.0, ' %')}")
    print(f"Frais totaux : {result.total_fees:.2f}")
    print(f"Slippage total : {result.total_slippage_cost:.2f}")
    if result.total_borrow_fees != 0.0:
        print(f"Borrow Fees : {result.total_borrow_fees:.2f}")
    if result.total_margin_interest != 0.0:
        print(f"Margin Interest : {result.total_margin_interest:.2f}")
    if result.total_fx_fees != 0.0:
        print(f"FX Fees : {result.total_fx_fees:.2f}")
    print(f"Turnover two-way : {_format(result.turnover * 100.0, ' %')}")
    print(f"Turnover annualisé : {_format(result.annualized_turnover * 100.0, ' %')}")
    print(f"Profit Factor : {_format(result.profit_factor)}")
    win_rate = result.win_rate * 100.0 if result.win_rate is not None else None
    print(f"Win Rate (sorties) : {_format(win_rate, ' %')}")
    print(f"Max Pertes Consécutives : {result.max_consecutive_losses}")
    print(f"Exécutions : {result.fills_count}")
    print("Actifs")
    base_currency = result.config.get("portfolio", {}).get("base_currency")
    multi_currency = any(
        asset.currency != base_currency for asset in result.assets
    )
    currency_header = "Devise | " if multi_currency else ""
    print(
        f"Symbole | {currency_header}Quantité | Valeur | PnL réalisé | "
        "PnL latent | PnL total | Contribution | Frais"
    )
    for asset in result.assets:
        currency_value = f"{asset.currency} | " if multi_currency else ""
        print(
            f"{asset.symbol} | {currency_value}{asset.final_quantity:.8g} | "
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


def _print_walk_forward_summary(result: WalkForwardResult) -> None:
    print(f"Walk-forward {result.mode}")
    print(
        f"Train : {result.train_bars} | Embargo : {result.embargo_bars} | "
        f"Test : {result.test_bars} | Step : {result.step_bars}"
    )
    print(f"Objectif : {result.objective} (min_fills={result.min_fills})")
    print("Plis")
    print(
        "Pli | Test | Paramètres | Score IS | Rendement OOS | "
        "Sharpe OOS | MaxDD OOS | Fills OOS"
    )
    for fold in result.folds:
        params = (
            json.dumps(
                fold.selected_params,
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
                separators=(",", ":"),
            )
            if fold.selected_params is not None
            else "aucun candidat"
        )
        period = (
            f"{fold.test_start.date()} → {fold.test_end.date()}"
            if fold.test_start is not None and fold.test_end is not None
            else "N/A"
        )
        total_return = (
            fold.oos_total_return * 100.0
            if fold.oos_total_return is not None
            else None
        )
        max_drawdown = (
            fold.oos_max_drawdown * 100.0
            if fold.oos_max_drawdown is not None
            else None
        )
        print(
            f"{fold.fold_index} | {period} | {params} | "
            f"{_format(fold.is_score)} | {_format(total_return, ' %')} | "
            f"{_format(fold.oos_sharpe)} | {_format(max_drawdown, ' %')} | "
            f"{fold.oos_fills_count}"
        )
    if result.oos_aggregated:
        total_return = (
            result.oos_total_return * 100.0
            if result.oos_total_return is not None
            else None
        )
        max_drawdown = (
            result.oos_max_drawdown * 100.0
            if result.oos_max_drawdown is not None
            else None
        )
        print("Agrégat OOS")
        print(f"NAV finale : {_format(result.oos_final_nav)}")
        print(f"Rendement OOS : {_format(total_return, ' %')}")
        print(f"CAGR OOS : {_format(result.oos_cagr)}")
        print(f"Sharpe OOS : {_format(result.oos_sharpe)}")
        print(f"Sortino OOS : {_format(result.oos_sortino)}")
        print(f"MaxDD OOS : {_format(max_drawdown, ' %')}")
        print(f"Calmar OOS : {_format(result.oos_calmar)}")
        print(f"Frais OOS : {_format(result.oos_total_fees)}")
        if result.step_bars > result.test_bars and len(result.folds) > 1:
            print(
                "Sharpe et Sortino agrégés non calculés : les fenêtres OOS "
                "sont discontinues. Le capital reste en cash entre les fenêtres."
            )
    else:
        print(
            "Agrégation OOS omise : step_bars < test_bars, "
            "les fenêtres se chevauchent."
        )
    print("Chaque pli OOS repart à plat (close_on_end=True).")


def _walk_forward(args: argparse.Namespace) -> int:
    universe = load_universe(args.manifest)
    result = run_walk_forward(
        universe,
        output_oos_equity_csv=args.equity_csv,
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
        _print_walk_forward_summary(result)
        if args.output:
            print(f"Rapport JSON : {args.output}")
        if args.equity_csv:
            print(f"Equité OOS CSV : {args.equity_csv}")
    return 0


_INDICATOR_FIELDS = (
    "timestamp",
    "symbol",
    "close",
    "sma_fast",
    "sma_slow",
    "rsi",
    "atr",
    "macd_line",
    "macd_signal",
    "macd_histogram",
    "bollinger_middle",
    "bollinger_upper",
    "bollinger_lower",
)


def _indicator_row(snapshot: IndicatorSnapshot, symbol: str) -> dict[str, Any]:
    macd = snapshot.macd
    bollinger = snapshot.bollinger
    return {
        "timestamp": snapshot.timestamp.isoformat(),
        "symbol": symbol,
        "close": snapshot.close,
        "sma_fast": snapshot.sma_fast,
        "sma_slow": snapshot.sma_slow,
        "rsi": snapshot.rsi,
        "atr": snapshot.atr,
        "macd_line": macd.line if macd else None,
        "macd_signal": macd.signal if macd else None,
        "macd_histogram": macd.histogram if macd else None,
        "bollinger_middle": bollinger.middle if bollinger else None,
        "bollinger_upper": bollinger.upper if bollinger else None,
        "bollinger_lower": bollinger.lower if bollinger else None,
    }


def _indicator_rows(
    target: Path,
    config: IndicatorConfig,
    symbol: str | None,
) -> Iterator[dict[str, Any]]:
    if target.suffix.lower() != ".toml":
        if symbol is not None:
            raise DataValidationError("--symbol est réservé à un manifeste TOML.")
        suite = IndicatorSuite(config)
        label = target.stem.upper()
        for bar in read_bars(target):
            yield _indicator_row(suite.update(bar), label)
        return

    universe = load_universe(target)
    assets = universe.assets
    if symbol is not None:
        normalized = symbol.strip().upper()
        assets = tuple(asset for asset in assets if asset.symbol == normalized)
        if not assets:
            raise DataValidationError(f"Symbole absent du manifeste : {normalized}.")
    suites = {asset.symbol: IndicatorSuite(config) for asset in assets}
    for market_slice in iter_asset_slices(assets, universe.portfolio.calendar_mode):
        for current_symbol in sorted(market_slice.bars):
            snapshot = suites[current_symbol].update(
                market_slice.bars[current_symbol]
            )
            yield _indicator_row(snapshot, current_symbol)


def _indicators(args: argparse.Namespace) -> int:
    config = IndicatorConfig(
        fast_period=args.fast,
        slow_period=args.slow,
        rsi_period=args.rsi,
        atr_period=args.atr,
        bollinger_period=args.bb_period,
        bollinger_std=args.bb_stddev,
        macd_fast_period=args.macd_fast,
        macd_slow_period=args.macd_slow,
        macd_signal_period=args.macd_signal,
    )
    rows = _indicator_rows(args.target, config, args.symbol)
    with ExitStack() as stack:
        close_rows = getattr(rows, "close", None)
        if close_rows is not None:
            stack.callback(close_rows)
        first_row = next(rows, None)
        if first_row is not None:
            rows = chain((first_row,), rows)
        handle = (
            stack.enter_context(
                args.output.open("w", encoding="utf-8", newline="")
            )
            if args.output is not None
            else sys.stdout
        )
        if args.format == "csv":
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(_INDICATOR_FIELDS)
            for row in rows:
                writer.writerow(
                    tuple(
                        "" if row[field] is None else row[field]
                        for field in _INDICATOR_FIELDS
                    )
                )
        else:
            for row in rows:
                handle.write(
                    json.dumps(
                        row,
                        ensure_ascii=False,
                        allow_nan=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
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

    indicators = subparsers.add_parser(
        "indicators",
        help="Exporter les indicateurs techniques en streaming CSV ou JSONL.",
    )
    indicators.add_argument("target", type=Path)
    indicators.add_argument("--fast", type=int, default=20)
    indicators.add_argument("--slow", type=int, default=50)
    indicators.add_argument("--rsi", type=int, default=14)
    indicators.add_argument("--atr", type=int, default=14)
    indicators.add_argument("--macd-fast", type=int, default=12)
    indicators.add_argument("--macd-slow", type=int, default=26)
    indicators.add_argument("--macd-signal", type=int, default=9)
    indicators.add_argument("--bb-period", type=int, default=20)
    indicators.add_argument("--bb-stddev", type=float, default=2.0)
    indicators.add_argument("--symbol", help="Filtrer un actif du manifeste TOML.")
    indicators.add_argument(
        "--format",
        choices=("csv", "jsonl"),
        default="csv",
    )
    indicators.add_argument("--output", type=Path)
    indicators.set_defaults(handler=_indicators)

    walk_forward = subparsers.add_parser(
        "walk-forward",
        help="Valider une stratégie par fenêtres rolling ou expanding.",
    )
    walk_forward.add_argument("manifest", type=Path)
    walk_forward.add_argument("--json", action="store_true")
    walk_forward.add_argument("--output", type=Path)
    walk_forward.add_argument("--equity-csv", type=Path)
    walk_forward.set_defaults(handler=_walk_forward)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (OSError, ValueError, OverflowError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 2
