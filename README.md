# RiskEval : votre modèle généralise-t-il vraiment ?

Projet de fin d'année (L3 Mathématiques Appliquées, Faculté des Sciences de Tunis).

RiskEval vise à devenir une bibliothèque Python qui vérifie si la performance annoncée d'un modèle de risque de crédit est fiable, ou si elle dépend surtout de la façon dont elle est mesurée.

> **In short:** on 1 million US small business loans, the measured AUC of a credit risk model drops from 0.741 (random cross-validation) to 0.587 (future loans). Confidence intervals that account for lenders are 5 to 7 times wider than naive ones.

## Résultat principal

Une banque veut prédire, **le jour où elle accorde un prêt**, s'il sera remboursé. Le score mesuré change beaucoup selon la méthode d'évaluation.

| Évaluation (AUC) | Régression logistique | Gradient boosting |
|---|---|---|
| A. Validation croisée classique (mélange aléatoire) | 0,663 | 0,741 |
| B. Validation par banque (banques jamais vues) | 0,598 | 0,636 |
| C. Prêts futurs (2010-2019) | **0,524** | **0,587** |

Sur les prêts futurs, les modèles surestiment aussi fortement le risque : 26,4 % (logistique) et 23,6 % (boosting) de défauts prédits, contre 7,9 % observés. La cause de la chute n'est pas encore isolée.

## Incertitude : les prêts ne sont pas indépendants

Intervalles de confiance à 95 % sur les prêts futurs (bootstrap, 200 tirages) :

| AUC | Tirage prêt par prêt | Tirage banque par banque |
|---|---|---|
| Logistique | [0,521 ; 0,527] | [0,502 ; 0,546] |
| Boosting | [0,584 ; 0,590] | [0,572 ; 0,602] |
| Écart (boosting - logistique) | [0,060 ; 0,065] | [0,047 ; 0,081] |

Tirer les prêts un par un donne probablement une fausse impression de précision. L'avantage du boosting reste positif dans les deux cas.

## Une fuite de données détectée

La durée du prêt (`TermInMonths`) semble modifiée après le défaut :

- 82,0 % des prêts remboursés ont une durée multiple de 12 mois, contre 8,9 % des défauts ;
- utilisée seule, elle atteint une AUC de 0,780 ;
- aucune des 15 autres variables testées ne dépasse 0,638.

Elle est donc exclue des modèles. Les données montrent l'anomalie, mais pas la manière dont le champ est rempli.

## Données

Prêts aux petites entreprises garantis par le programme **7(a)** de la Small Business Administration (États-Unis), publiés sur [data.sba.gov](https://data.sba.gov) (jeu « 7(a) & 504 FOIA », domaine public).

| | Entraînement (1999-2009) | Test (2010-2019) |
|---|---|---|
| Nombre de prêts | 615 140 | 421 921 |
| Taux de défaut | 23,6 % | 7,9 % |

Sur 1 236 084 prêts bruts, 1 037 061 ont une issue connue : remboursé (`P I F`) ou passé en perte (`CHGOFF`). Les données ne sont pas incluses dans le dépôt.

## Organisation

| Chemin | Contenu |
|---|---|
| `notebooks/01_exploration.ipynb` | Données, cible, découpage temporel, censure |
| `notebooks/02_fuites.ipynb` | Recherche de fuites |
| `notebooks/03_modeles.ipynb` | Modèles, trois évaluations, bootstrap |
| `scripts/prepare_sba.py` | Préparation des données |
| `src/riskeval/` | Bibliothèque (seules les métriques de classification sont écrites) |
| `tests/` | Tests des métriques |
| `docs/specification.md` | Spécification du projet |

## Reproduire les résultats

1. Installer les dépendances :

   ```bash
   pip install -r requirements.txt jupyter
   ```

2. Télécharger les fichiers `FOIA_7a_FY*.csv` dans un dossier `Desktop/DATASETS` de votre répertoire utilisateur.

3. Préparer les données :

   ```bash
   python scripts/prepare_sba.py --dossier <chemin vers DATASETS>
   ```

4. Créer `statuts.csv.gz` avec le script de la section 7 du notebook 01, en adaptant le chemin.

5. Exécuter les notebooks dans l'ordre.

Pour lancer les tests :

```bash
pip install -e ".[dev]"
pytest
```

## Limites

- La cible est **provisoire** : les prêts en cours sont écartés, ce qui introduit un biais, surtout pour les années récentes (25,8 % de prêts en cours en 2019).
- Les colonnes liées à la banque, comme `BankState`, décrivent peut-être la banque actuelle du prêt et non celle d'origine.
- Le test de fuite examine les variables une par une.
- Le bootstrap ne mesure que l'incertitude liée au test : les modèles restent fixes. La dépendance par emprunteur ou par année n'est pas traitée.
- La couverture réelle des intervalles n'a pas encore été vérifiée par simulation.

## Prochaines étapes

1. Passer à une cible à horizon fixe (défaut dans les 60 mois).
2. Étudier la calibration et la période 2010-2014, où la censure est faible.
3. Transformer le bootstrap par groupes en fonction réutilisable et testée.
4. Vérifier la couverture des intervalles par simulation.

## Glossaire

| Terme | Explication |
|---|---|
| **Défaut** | L'emprunteur ne rembourse pas et le prêteur constate une perte |
| **Variable** | Information sur un prêt utilisée par le modèle (montant, secteur…) |
| **Entraînement / test** | Données pour apprendre, puis données nouvelles pour vérifier |
| **Validation croisée** | Découpage en plusieurs parts, chacune servant de test à son tour |
| **AUC** | Capacité à classer les risques : 0,5 correspond au hasard, 1 à un classement parfait |
| **Fuite de données** | Information indisponible au moment réel de la décision |
| **Censure** | L'issue finale n'est pas encore connue (prêt en cours) |
| **Bootstrap** | Rééchantillonnage répété pour mesurer l'incertitude |
| **Intervalle de confiance** | Plage de valeurs reflétant l'incertitude d'une estimation |

---

*Développé avec l'aide d'outils d'IA.*
