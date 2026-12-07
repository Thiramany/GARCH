# Sources et instantanés

Les calculs finaux utilisent exclusivement ces fichiers. Les dates de découpage et effectifs effectivement obtenus sont dans `results/samples.csv`.

| Fichier | Source | Récupération | Paramètres et unités |
| --- | --- | --- | --- |
| `lvmh_2025.csv` | Yahoo Finance, `MC.PA` | 25 novembre 2026 | `start="2025-01-01"`, `end="2025-12-31"`, `auto_adjust=True` ; cours en EUR |
| `bitcoin_2020_2026.csv` | Yahoo Finance, `BTC-USD` | 7 décembre 2026 | `start="2020-01-01"`, `end="2026-11-01"`, `auto_adjust=True` ; cours en USD |
| `vix_2021_2026.csv` | Yahoo Finance, `^VIX` | 7 décembre 2026 | `start="2021-01-01"`, `end="2026-11-01"`, `auto_adjust=True` ; points d'indice |
| `france_birth_rate.csv` | UN WPP 2024, traité par Our World in Data | 7 décembre 2026 | France (`FRA`), 1960–2023 ; naissances vivantes par an pour 1 000 habitants |

Les bornes `end` de `yfinance.Ticker(...).history(...)` sont exclusives. La transformation financière est `100 * log(Close).diff()`. Les jours calendaires de la place d'origine sont conservés avant de retirer le fuseau : Europe/Paris pour LVMH, America/Chicago pour VIX, UTC pour Bitcoin. Les prix ajustés et les données historiques peuvent être révisés par les fournisseurs.

Le fichier natalité provient de [Birth rate — Our World in Data](https://ourworldindata.org/grapher/crude-birth-rate), avec extraction du CSV `https://ourworldindata.org/grapher/crude-birth-rate.csv` puis filtrage `Code == "FRA"` et `1960 <= Year <= 2023`. Le fichier `birth_rate_metadata.json` conserve les métadonnées du fournisseur. La source primaire est **United Nations, Department of Economic and Social Affairs, Population Division (2024), World Population Prospects 2024, Online Edition**. Il s'agit des estimations historiques, pas des projections.

Les fichiers Yahoo ont été obtenus via `yfinance` ; leur redistribution et leur réutilisation restent soumises aux conditions du fournisseur. La provenance des données tierces est distincte de celle du code du projet.
