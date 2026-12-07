# Finalisation technique — 7 décembre 2026

## Travail réalisé

- Base historique `projet.ipynb` et `utils.py` conservée.
- Quatre séries disponibles localement avec provenance : LVMH, Bitcoin, VIX, natalité française.
- Grilles AR/MA/ARMA recalculées ; candidats non convergés exclus et warnings conservés.
- Analyse ARIMA avec dérive de la natalité, train 1960–2013 et test 2014–2023.
- Comparaisons ARCH/GARCH gaussiennes et Student sur les rendements LVMH et Bitcoin.
- Diagnostics avant/après, BIC, prévisions à origine fixe et glissantes, QLIKE, erreurs de variance et couverture des intervalles.
- Rapport anglais complété : 11 pages avec couverture, sans sections à remplir.
- Présentation anglaise synchronisée : 16 diapositives, adaptée à environ 15 minutes.
- Sources LaTeX et PDF incluses dans le dépôt.

## Vérifications

- `projet_final.ipynb` exécuté intégralement dans un noyau neuf sur les fichiers CSV versionnés.
- Contrôles de causalité des prévisions GARCH : modifier une observation future ne change pas les prévisions antérieures ou contemporaines.
- Première variance glissante comparée à la prévision analytique à un pas du modèle ajusté.
- Tableaux LaTeX construits directement depuis les résultats CSV.
- Rapport et présentation compilés avec Tectonic 0.17.0 et toutes les pages inspectées visuellement.
- Cohérence des effectifs, absence d'erreurs de notebook et vérification Git avant publication.

## Points scientifiques à retenir

LVMH ne sélectionne pas une variance dynamique. Bitcoin sélectionne GARCH(1,1)-Student, mais sa persistance est à la frontière de 1 : aucune variance inconditionnelle finie ni demi-vie finie n'est annoncée. Les degrés de liberté Student inférieurs à quatre excluent un quatrième moment fini.

Le classement sur le test ne redéfinit pas la sélection sur train. La couverture des intervalles ne prouve pas seule leur qualité. La natalité utilise une série révisée et seulement dix années test : l'exercice n'est ni causal ni une reconstruction des millésimes disponibles en 2013.

La lecture et l'appropriation des résultats par les trois membres restent nécessaires pour la soutenance. Les prolongements scientifiques proposés dans le rapport sont des perspectives, pas des analyses présentées comme déjà effectuées.
