# Financial Market Analysis

Programme Python d’analyse de marchés financiers multi-actifs. Il valide des données OHLCV, calcule des indicateurs techniques en streaming, détecte des signaux de tendance et évalue une stratégie avec frais, slippage et métriques de risque.

## Fonctionnalités

- Ingestion CSV streaming avec validation des prix, volumes et horodatages.
- SMA, EMA, RSI de Wilder, ATR, MACD et bandes de Bollinger.
- Stratégie long-only combinant croisement de moyennes mobiles et filtre RSI.
- Exécution des ordres à l’ouverture de la barre suivante pour éviter l’anticipation.
- Frais et slippage exprimés en points de base.
- Rendement total, CAGR, Sharpe, Sortino, volatilité, drawdown, exposition et trades gagnants.
- Résumé lisible dans le terminal et rapport JSON complet.
- Aucune dépendance d’exécution tierce.

## Performance

Les barres sont consommées une seule fois. Les moyennes glissantes, le RSI, l’ATR, le MACD et les bandes de Bollinger utilisent des états incrémentaux : leur coût est constant par barre et leur mémoire est bornée par leurs périodes. Le backtest conserve uniquement les signaux et trades pour le rapport, pas toute la courbe de prix.

## Installation

Python 3.11 ou supérieur est requis.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

La commande `market-analysis` est alors disponible. Il est aussi possible de lancer le programme sans installation avec `python3 -m market_analysis` depuis la racine du dépôt.

## Format des données

Le CSV doit contenir les colonnes `timestamp`, `open`, `high`, `low` et `close`. La colonne `volume` est facultative. `date` est accepté comme alias de `timestamp`.

```csv
timestamp,open,high,low,close,volume
2024-01-01T09:30:00Z,100.0,101.2,99.8,100.7,125000
2024-01-02T09:30:00Z,100.7,102.1,100.4,101.8,138000
2024-01-03T09:30:00Z,101.8,102.4,100.9,101.2,121000
```

Les horodatages ISO 8601 sont normalisés en UTC. Les dates sans fuseau sont interprétées comme UTC. Les lignes doivent être strictement croissantes et les prix strictement positifs.

## Utilisation

Valider un fichier :

```bash
market-analysis validate prices.csv
```

Lancer l’analyse avec les paramètres par défaut :

```bash
market-analysis analyze prices.csv
```

Personnaliser la stratégie et écrire le rapport complet :

```bash
market-analysis analyze prices.csv \
  --fast 20 \
  --slow 50 \
  --rsi 14 \
  --rsi-threshold 50 \
  --initial-cash 100000 \
  --fee-bps 5 \
  --slippage-bps 1 \
  --periods-per-year 252 \
  --output report.json
```

Afficher directement le JSON :

```bash
market-analysis analyze prices.csv --json
```

Désactiver le filtre RSI :

```bash
market-analysis analyze prices.csv --no-rsi-filter
```

Pour des données cryptographiques cotées en continu, utiliser par exemple `--periods-per-year 365`.

## Méthodologie du backtest

La stratégie vise une position longue lorsque la SMA rapide est au-dessus de la SMA lente et que le RSI atteint le seuil configuré. Elle vise une position neutre dans les autres cas. Le programme n’autorise ni vente à découvert ni effet de levier et investit tout le capital disponible lors d’une entrée.

Un signal calculé à la clôture de la barre `t` est exécuté à l’ouverture de la barre `t + 1`. Les frais sont déduits de chaque exécution et le slippage défavorable est appliqué au prix. Une position encore ouverte à la fin est évaluée au dernier cours de clôture, sans frais de liquidation simulés.

Les ratios de Sharpe et de Sortino utilisent un taux sans risque nul. Le CAGR est calculé à partir du temps calendaire écoulé. Le drawdown maximal est mesuré sur les valeurs de clôture du portefeuille.

## Tests

```bash
python3 -m unittest discover -s tests -v
python3 -m compileall -q market_analysis tests
```

## Structure

```text
market_analysis/
  backtest.py     Moteur d’exécution et métriques
  cli.py          Commandes validate et analyze
  data.py         Lecture et validation CSV
  indicators.py   Indicateurs incrémentaux
  models.py       Modèle OHLCV
  strategy.py     Signaux de position
tests/            Tests unitaires et tests CLI
```

## Avertissement

Ce projet est un outil d’analyse et de recherche. Il ne constitue pas un conseil en investissement et ne garantit aucun résultat financier. Les performances passées ne préjugent pas des performances futures.
