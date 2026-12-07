# ?tat du projet ? 7 d?cembre 2026

## Base conserv?e

Le nettoyage part du commit GitHub `a820bbe`. `projet.ipynb` et `utils.py` sont conserv?s sans modification ; les copies locales ne diff?raient que par les fins de ligne. `Garch_slides.tex` est conserv?. Le rapport fourni dans la conversation est identique au rapport GitHub : pas de deuxi?me version concurrente. Seul l?espacement vertical de sa page de titre a ?t? corrig? (`vfill`).

## Avancement v?rifi?

| Partie | ?tat |
| --- | --- |
| AR / MA / ARMA sur LVMH | Notebook historique avec r?sultats enregistr?s |
| Bitcoin et VIX | Analyses lin?aires et sorties enregistr?es ; t?l?chargements non rejou?s dans cet audit |
| ARCH / GARCH sur LVMH | Extension locale int?gr?e et r?ex?cut?e enti?rement dans un noyau neuf, sans erreur |
| GARCH sur Bitcoin | ? r?aliser |
| Natalit? | ? r?aliser ; pays, source pr?cise et p?riodes ? d?finir |
| Rapport et pr?sentation | Trames existantes conserv?es, encore incompl?tes |
| Figures du rapport | 7 PNG extraits des sorties historiques ; ACF recalcul?e sur le cache LVMH train |

## R?sultat LVMH ? int?grer au rapport

?chantillon : 213 rendements train, 40 rendements test. Le test ARCH-LM ? 10 retards donne une p-valeur d?environ 0,969 : pas d?effet ARCH d?tect? au seuil de 5 % sur ce train. Cela ne prouve pas l?absence g?n?rale d?h?t?rosc?dasticit?.

Le BIC pr?f?re la variance constante avec innovations de Student (environ 909,64), devant GARCH(1,1)-Student (environ 918,89). L?ajout de queues ?paisses est ici mieux soutenu que la dynamique de variance. Le GARCH(1,1) reste un mod?le de comparaison, pas le mod?le retenu par le BIC. Le classement hors ?chantillon ne remplace pas la s?lection sur train, et 40 observations test ne suffisent pas ? une conclusion g?n?rale.

Le notebook import? contenait une ancienne erreur d?import parmi ses sorties. Il a ?t? enti?rement r?ex?cut?. Le chemin de travail a ?t? adapt? ? la racine du d?p?t. Le diagnostic du quatri?me moment exige maintenant un quatri?me moment fini des innovations, y compris lorsque alpha est nul ; cette correction ?vite d?affirmer ? tort un moment fini avec une Student de degr? inf?rieur ou ?gal ? 4.

## Prochaines ?tapes

1. Compl?ter la section GARCH du rapport avec les diagnostics et comparaisons r?ellement obtenus, sans annoncer une sup?riorit? syst?matique de GARCH.
2. Appliquer le m?me protocole au Bitcoin et conserver les donn?es sources utilis?es.
3. Choisir et analyser la s?rie d?mographique, ou d?cider explicitement de la retirer du p?rim?tre.
4. V?rifier les chiffres du rapport contre les sorties : dates, ordres, crit?res, m?triques, s?lection versus mod?le impos?.
5. Nuancer ? VIX stationnaire par nature ? : le rejet ADF sur cet ?chantillon n?est pas une garantie structurelle. Distinguer exponentielle de la pr?vision des log-prix et esp?rance du prix. Parler d?intervalles de pr?vision pour les observations futures.
6. Compl?ter les tableaux et les d?clarations d?usage IA, puis synchroniser les diapositives.
7. Compiler et relire visuellement les PDF : aucun moteur LaTeX n??tait disponible dans cet environnement lors du nettoyage ; la compilation n?a donc pas ?t? v?rifi?e.

## V?rifications du nettoyage

- Ex?cution int?grale de `projet_garch.ipynb` avec `nbclient`, sur le CSV versionn?.
- Export de 8 figures ; r?f?rences aux images du rapport et des diapositives pr?sentes (logos facultatifs exclus).
- Base historique conserv?e ; dossier local `GARCH-main` laiss? intact.
- D?pendances directes document?es ; `requirements.txt` n?est pas un verrouillage exact. Les versions utilis?es sont affich?es ? la fin du notebook GARCH.

La mention de provenance IA d?j? pr?sente dans l?extension est conserv?e. Ce d?p?t reste un travail en cours, pas un rendu d?clar? final.
