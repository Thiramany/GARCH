# Projet GARCH ? 5ModIA

?tude des mod?les de moyenne AR, MA et ARMA, puis de la variance conditionnelle ARCH/GARCH. Les fichiers historiques restent ? leur emplacement initial.

## Contenu

| Fichier | R?le |
| --- | --- |
| `projet.ipynb`, `utils.py` | Base historique : LVMH, Bitcoin et VIX ; mod?les lin?aires |
| `projet_garch.ipynb`, `utils_garch.py` | Extension exploratoire ARCH/GARCH sur LVMH |
| `data/lvmh_2025.csv` | Cours permettant de rejouer l?extension hors ligne |
| `data/lvmh_2025_source.txt` | Provenance, ajustement et bornes du t?l?chargement |
| `Garch_report.tex` | Proposition de rapport en anglais, encore ? compl?ter |
| `Garch_slides.tex` | Proposition de pr?sentation |
| `STATUS.md` | Avancement, limites et prochaines ?tapes |
| `scripts/export_figures.py` | Export des figures existantes et ACF LVMH |

## Ex?cution

Python 3.11 est utilis? pour les v?rifications. Depuis la racine du d?p?t :

```sh
python -m venv .venv
# Activer cet environnement avant de poursuivre.
python -m pip install -r requirements.txt
python -m jupyterlab
```

Ouvrir `projet.ipynb` pour les mod?les lin?aires, puis `projet_garch.ipynb` pour la variance. Ex?cuter les cellules dans l?ordre avec un noyau utilisant cet environnement. Le premier notebook t?l?charge les cours avec Yahoo Finance ; ses r?sultats peuvent varier si le fournisseur r?vise les donn?es. Le second utilise le CSV versionn?. La borne `end="2025-12-31"` est exclusive : le dernier rendement du cache est celui du 30 d?cembre.

Pour v?rifier l?extension dans un noyau neuf, sans ?craser ses sorties :

```sh
python -m jupyter nbconvert --to notebook --execute projet_garch.ipynb --output projet_garch.executed.ipynb
```

## Rapport et pr?sentation

La proposition transmise le 7 d?cembre 2026 correspond au `Garch_report.tex` d?j? pr?sent sur GitHub. Elle reste la base de travail ; les nombres du rapport ne sont pas tous rev?rifi?s par ce nettoyage.

```sh
python scripts/export_figures.py
latexmk -pdf -interaction=nonstopmode Garch_report.tex
latexmk -pdf -interaction=nonstopmode Garch_slides.tex
```

La compilation exige une distribution LaTeX avec `latexmk`. Les figures export?es du notebook historique sont des sorties enregistr?es, pas une nouvelle ex?cution des t?l?chargements. Les logos sont facultatifs dans le rapport. Consulter `STATUS.md` avant de consid?rer les documents comme finalis?s.

## Provenance

L?extension locale signale une assistance IA pour son code et ses analyses. Cette mention est conserv?e. Le rapport contient une section de d?claration ? compl?ter selon les usages effectifs et les consignes du cours. Le nettoyage, la documentation et les corrections techniques de d?cembre 2026 ont ?t? assist?s par Codex (OpenAI).
