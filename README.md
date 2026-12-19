# Financial Market Analysis

Moteur Python 3.11+ d’analyse de marchés financiers, sans dépendance d’exécution tierce. Il combine validation OHLCV streaming, indicateurs incrémentaux, backtest mono-actif, portefeuille multi-actifs, conversion FX, vente à découvert et validation walk-forward.

## Fonctionnalités

- Lecture CSV en une passe, avec validation des prix, volumes et horodatages UTC.
- Fusion multi-actifs `union` ou `intersection` à mémoire bornée.
- SMA, EMA, RSI de Wilder, ATR, MACD et bandes de Bollinger.
- Backtest mono-actif `analyze` et moteur multi-actifs `portfolio` partageant la discipline d’exécution `t` → `t+1`.
- Stratégies `equal_weight`, `fixed_weights`, `sma_rsi`, `cross_sectional_momentum` et `inverse_volatility`.
- Positions longues et short, flips en deux fills, exposition brute/nette, frais d’emprunt et intérêt sur marge.
- Conversion FX directe ou inverse vers la devise de base, sans triangulation.
- Benchmarks `equal_weight` et `asset`, métriques relatives, corrélations en ligne et JSON strict.
- Export streaming des fills, de l’équité et des indicateurs.
- Validation walk-forward `rolling` ou `expanding` avec grille de paramètres déterministe.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

La commande `market-analysis` est alors disponible. Sans installation, utiliser `python3 -m market_analysis` depuis la racine du dépôt.

## Format OHLCV

Les colonnes `timestamp`, `open`, `high`, `low` et `close` sont obligatoires ; `volume` est facultatif et `date` est un alias de `timestamp`.

```csv
timestamp,open,high,low,close,volume
2024-01-01T09:30:00Z,100.0,101.2,99.8,100.7,125000
2024-01-02T09:30:00Z,100.7,102.1,100.4,101.8,138000
```

Les dates ISO 8601 sont normalisées en UTC. Les dates sans fuseau sont interprétées comme UTC. Les horodatages doivent être strictement croissants et les prix strictement positifs.

## Commandes

### Valider et analyser un actif

```bash
market-analysis validate prices.csv
market-analysis analyze prices.csv
market-analysis analyze prices.csv \
  --fast 20 --slow 50 --rsi 14 --atr 14 \
  --initial-cash 100000 --fee-bps 5 --slippage-bps 1 \
  --output report.json --json
```

`analyze` conserve le comportement mono-actif long-only : signal à la clôture `t`, exécution à l’ouverture `t+1`, frais et slippage défavorable.

### Exécuter un portefeuille

```bash
market-analysis portfolio examples/portfolio.toml
market-analysis portfolio examples/portfolio.toml --json
market-analysis portfolio examples/portfolio_fx_short.toml
market-analysis portfolio examples/portfolio.toml \
  --equity-csv /tmp/equity.csv \
  --trades-csv /tmp/trades.csv \
  --no-fills
```

`--output` écrit le rapport JSON, `--json` l’affiche, `--equity-csv` et `--trades-csv` écrivent les flux au fil de l’eau. `--no-fills` conserve les compteurs et exports mais pas la liste des fills en mémoire.

L’en-tête de l’équité est :

```text
timestamp,nav,cash,invested_value,gross_exposure,cash_weight,period_return,drawdown,cumulative_fees,benchmark_nav,benchmark_return,benchmark_drawdown,net_exposure,cumulative_borrow_fees,cumulative_margin_interest,cumulative_fx_fees
```

### Exporter les indicateurs

Sur un CSV unique :

```bash
market-analysis indicators prices.csv \
  --fast 20 --slow 50 --rsi 14 --atr 14 \
  --macd-fast 12 --macd-slow 26 --macd-signal 9 \
  --bb-period 20 --bb-stddev 2 \
  --format csv --output indicators.csv
```

Sur un manifeste, avec filtre facultatif :

```bash
market-analysis indicators examples/portfolio.toml \
  --symbol ASSET_A --format jsonl --output indicators.jsonl
```

Le schéma plat commun est `timestamp`, `symbol`, `close`, `sma_fast`, `sma_slow`, `rsi`, `atr`, `macd_line`, `macd_signal`, `macd_histogram`, `bollinger_middle`, `bollinger_upper`, `bollinger_lower`. Les valeurs de warmup sont des cellules vides en CSV et `null` en JSONL. Les actifs absents d’une tranche ne reçoivent aucune barre synthétique.

### Valider en walk-forward

```bash
market-analysis walk-forward examples/walkforward.toml
market-analysis walk-forward examples/walkforward.toml \
  --json --output walkforward.json --equity-csv oos.csv
```

Le résumé présente les fenêtres, les paramètres sélectionnés, les scores IS, les métriques OOS par pli et l’agrégat lorsqu’il est valide.

## Manifeste `portfolio.toml`

Exemple minimal :

```toml
[portfolio]
base_currency = "USD"
initial_cash = 100000.0
periods_per_year = 252
allow_short = false
allow_fractional = true
missing_order_policy = "carry"
close_on_end = false

[execution]
default_fee_bps = 5.0
default_slippage_bps = 1.0
cash_buffer = 0.01
fx_fee_bps = 0.0

[risk]
max_weight = 0.40
max_gross_exposure = 1.0
rebalance_schedule = "monthly"
rebalance_threshold = 0.02

[strategy]
name = "equal_weight"
active_only = false

[[assets]]
symbol = "ASSET_A"
path = "data/asset_a.csv"
currency = "USD"

[benchmark]
mode = "equal_weight"
```

Les chemins sont résolus relativement au manifeste, pas au répertoire courant. Les sections et clés inconnues, les booléens utilisés comme nombres et les valeurs `NaN`/`Inf` sont rejetés.

### FX et vente à découvert

```toml
[portfolio]
base_currency = "USD"
allow_short = true
borrow_rate_annual = 0.05
margin_rate_annual = 0.02

[execution]
fx_fee_bps = 2.0
fx_max_age_days = 4           # jours écoulés, borne incluse

[risk]
max_weight = 0.60
max_gross_exposure = 1.50
max_net_exposure = 0.80

[strategy]
name = "cross_sectional_momentum"
lookback = 20
top_k = 2
short_bottom_k = 1
positive_only = false
weighting = "equal"

[[assets]]
symbol = "EURO_ASSET"
path = "data/euro_asset.csv"
currency = "EUR"

[[fx_rates]]
base = "EUR"
quote = "USD"
path = "data/eurusd.csv"
```

Une paire `base/quote` signifie `1 base = rate quote`. Ainsi `EUR/USD` multiplie un montant EUR par le taux pour obtenir des USD ; `USD/EUR` utilise `1 / rate`. Seules les paires à un saut vers `base_currency` sont acceptées. Une devise étrangère sans paire directe ou inverse est refusée.

Le règlement est immédiat en devise de base : il n’existe pas de poches de cash multidevises. Les prix, notionnels et frais des `Fill` sont également exprimés en devise de base ; `last_close_local` conserve le prix local et `last_fx_rate` le taux de marking. À l’exécution, le moteur utilise l’`open` FX de la barre horodatée à l’identique, à défaut le dernier `close` antérieur s’il est encore frais. `[execution] fx_max_age_days` fixe l’âge maximal en jours écoulés (4 par défaut, borne incluse ; 0 exige le même horodatage). Si aucun taux n’est utilisable, l’ordre étranger est reporté (`carry`) ou annulé (`drop`). La valorisation indicative d’une position ouverte conserve le dernier `close` connu et avertit lorsqu’il devient périmé. Une liquidation de fin de test (`close_on_end`) échoue explicitement si elle exige un taux périmé : elle ne transforme pas cette valorisation indicative en exécution.

Les ventes short créditent le produit net en devise de base. Les rachats sont des `buy`. Un flip long ↔ short produit une clôture exacte puis une ouverture distincte. Toutes les jambes réductrices précèdent les jambes augmentant le risque. `close_on_end` vend les longs et rachète les shorts avec le slippage défavorable.

L’identité comptable est :

```text
final_nav - initial_cash
  == sum(realized_pnl + unrealized_pnl - borrow_fees) - total_margin_interest
```

Le cost basis signé et les PnL incluent déjà frais de trade, slippage et frais FX. `total_fees` inclut les frais FX, également isolés dans `total_fx_fees`. `avg_entry_price` est exprimé en devise de base et exclut les frais, tandis que le cost basis les inclut. L’emprunt titre utilise le notionnel short du dernier marking et `dt / 365.0` ; l’intérêt de marge s’applique au cash négatif.

Pour `short_bottom_k`, la jambe short exclut les symboles longs. Si `top_k` est défini, la sélection long est prioritaire ; s’il est omis, les plus mauvais actifs sont d’abord réservés au short. En mode `equal`, les poids sont `±1 / (n_long + n_short)`. En mode `proportional`, les scores short utilisent `abs(score)` et les deux jambes sont normalisées ensemble.

### Walk-forward

```toml
[walk_forward]
mode = "rolling"             # ou "expanding"
train_bars = 4
test_bars = 3
step_bars = 3                # défaut : test_bars
embargo_bars = 0
objective = "total_return"  # sharpe, sortino, calmar, cagr ou information_ratio
min_fills = 1

[walk_forward.param_grid]
lookback = [1, 2]
top_k = [1]
```

Les intervalles sont semi-ouverts `[train_start, train_end)` et `[test_start, test_end)`. La grille est un produit cartésien déterministe à clés triées ; les égalités sont départagées par une clé canonique des paramètres. `information_ratio` exige un benchmark.

Chaque candidat IS et chaque pli OOS repart à plat avec `close_on_end=True` et `retain_fills=False`. Les flux sont relus avec `itertools.islice` ; seules les dates sont indexées, pas les historiques de prix. Trois cas sont distingués :

- `step_bars == test_bars` : les plis de test sont contigus, le capital est reporté et les métriques agrégées sont disponibles.
- `step_bars > test_bars` : si plusieurs plis laissent un trou dans le calendrier testé, le capital reste en cash sans rendement entre eux. Le CSV n’invente pas de lignes pour ces barres. La NAV, le rendement cumulé et le CAGR calendaire restent disponibles, mais les ratios de Sharpe et de Sortino agrégés sont `null` : leur annualisation suppose un pas régulier. Les ratios par pli restent inchangés.
- `step_bars < test_bars` : les fenêtres se chevauchent ; il n’y a ni agrégat ni CSV d’équité concaténé, pour ne pas compter deux fois les mêmes rendements.

## Streaming et métriques

Les indicateurs et stratégies conservent uniquement leurs fenêtres bornées. Le moteur garde les états courants par actif, les statistiques incrémentales et, par défaut, les fills du rapport. Les corrélations utilisent un état `O(N²)` par paires. Les exports ne conservent pas la courbe d’équité.

Le drawdown maximal est une fraction positive. Sharpe et volatilité utilisent la variance échantillon ; Sortino utilise la semi-déviation négative excédentaire du taux sans risque. Le CAGR utilise le temps calendaire. Si la NAV est nulle ou négative, les expositions et le poids de cash affichés valent `0.0`. Toute métrique indéfinie vaut `None` et les sérialisations utilisent `allow_nan=False`.

## Exemples

- `examples/portfolio.toml` : trois actifs USD synthétiques et benchmark `equal_weight`.
- `examples/portfolio_fx_short.toml` : actif EUR, actif USD, short, emprunt et paire EUR/USD avec date manquante.
- `examples/walkforward.toml` : validation rolling sur 12 barres synthétiques.

## Tests

```bash
python3 -m unittest discover -s tests -v
python3 -m compileall -q market_analysis tests
```

La CI construit et installe le wheel, puis exécute les tests et un smoke test sur Python 3.11, 3.12 et 3.13.

## Structure

```text
market_analysis/
  backtest.py      Backtest mono-actif
  cli.py           Commandes validate, analyze, portfolio, indicators, walk-forward
  data.py          Lecture CSV et fusion streaming
  fx.py            Conversion FX directe/inverse bornée
  indicators.py    Indicateurs incrémentaux
  metrics.py       Métriques et corrélations en ligne
  models.py        Modèles gelés et rapports JSON
  portfolio.py     Moteur multi-actifs partagé, FX, short et exports
  risk.py          Poids cibles, seuils et expositions
  strategy.py      Stratégies mono et multi-actifs
  universe.py      Validation TOML
  walkforward.py   Sélection IS et évaluation OOS streaming
tests/             Tests unitaires, comptabilité et CLI
examples/          Manifestes et données synthétiques
```

## Avertissement

Ce projet est un outil d’analyse et de recherche. Il ne constitue pas un conseil en investissement et ne garantit aucun résultat financier. Les performances passées ne préjugent pas des performances futures.
