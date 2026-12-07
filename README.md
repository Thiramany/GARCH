# Projet GARCH — 5ModIA

Étude de la moyenne et de la variance conditionnelles : LVMH, Bitcoin, VIX et taux de natalité français. Les fichiers historiques restent disponibles ; le rapport final s'appuie sur une analyse reproductible hors ligne.

## Livrables

- [Rapport PDF](Garch_report.pdf) — 11 pages, dont la couverture ; [source LaTeX](Garch_report.tex).
- [Présentation PDF](Garch_slides.pdf) — 16 diapositives ; [source Beamer](Garch_slides.tex).
- [Notebook final exécuté](projet_final.ipynb) — référence numérique du rapport.
- [État et vérifications](STATUS.md).

## Résultats principaux

| Série | Résultat |
| --- | --- |
| LVMH | Moyenne constante ; le BIC préfère une variance constante avec innovations de Student. Pas d'effet ARCH détecté sur ce train. |
| Bitcoin | Moyenne constante ; GARCH(1,1)-Student retenu. Meilleure QLIKE glissante que la variance constante gaussienne, avec une persistance à la frontière de 1. |
| VIX | AR(2) retenu ; amélioration sur le naïf, plus modeste à un pas qu'à origine fixe. |
| Natalité française | ARIMA(1,1,0) avec dérive ; RMSE à origine fixe de 0,695 contre 1,377 pour le naïf. |

Le rapport distingue sélection sur train et classement sur test, prévision de moyenne et prévision de risque. Pour Bitcoin, la persistance estimée ne permet pas de conclure à une variance inconditionnelle finie. Les intervalles sont des intervalles de prévision, avec paramètres considérés connus.

## Reproduire les analyses

Python 3.11 a été utilisé. Depuis la racine du dépôt :

```sh
python -m venv .venv
```

Activer l'environnement avec `.venv\Scripts\Activate.ps1` sous PowerShell ou `source .venv/bin/activate` sous Linux/macOS, puis :

```sh
python -m pip install -r requirements.txt
python -m jupyterlab
```

Ouvrir `projet_final.ipynb` et exécuter toutes les cellules. Le notebook appelle `final_analysis.py`, affiche les résultats et construit les tableaux LaTeX. Les quatre séries sont conservées dans `data/` : aucun téléchargement n'est nécessaire pour les calculs. Les versions effectivement utilisées sont dans `results/summary.json` et à la fin du notebook. `requirements.txt` décrit les dépendances directes, sans verrouillage exact.

Exécution sans interface :

```sh
python final_analysis.py
python scripts/build_tables.py
```

Ou, pour vérifier le notebook dans un noyau neuf sans écraser sa copie publiée :

```sh
python -m jupyter nbconvert --to notebook --execute projet_final.ipynb --ExecutePreprocessor.timeout=300 --output projet_final.executed.ipynb
```

## Compiler les PDF

Installer une distribution LaTeX avec `latexmk`, ou Tectonic, puis lancer depuis la racine :

```sh
latexmk -pdf -interaction=nonstopmode Garch_report.tex
latexmk -pdf -interaction=nonstopmode Garch_slides.tex
```

Alternative utilisée pour la vérification : `tectonic Garch_report.tex` et `tectonic Garch_slides.tex` (version 0.17.0). Tectonic télécharge ses ressources à la première compilation. Les PDF sont versionnés pour une consultation immédiate.

## Organisation et conservation de l'existant

| Chemin | Usage |
| --- | --- |
| `projet.ipynb`, `utils.py` | Exploration historique conservée ; téléchargement en ligne, protocole initial |
| `projet_garch.ipynb`, `utils_garch.py` | Étude détaillée LVMH et module des modèles de variance |
| `projet_final.ipynb`, `final_analysis.py` | Analyse finale des quatre séries, calculs et contrôles |
| `data/` | Instantanés, métadonnées et [provenance](data/SOURCES.md) |
| `results/` | Candidats, convergence, diagnostics, prévisions, métriques et tableaux LaTeX |
| `fig/` | Figures historiques et figures `final_*` utilisées dans les livrables |
| `scripts/` | Construction des tableaux, du notebook et export historique des figures |

Le notebook historique impose notamment un AR(1) aux rendements Bitcoin et ne filtre pas systématiquement les défauts de convergence. Le protocole final sélectionne aussi cet ordre par BIC et exclut les ajustements non convergés. Les différences sont expliquées dans le rapport. L'historique Git conserve les anciennes versions du rapport et des diapositives.
