# RiskEval : votre modèle généralise-t-il vraiment ?

Projet de fin d'année (L3 Mathématiques Appliquées, Faculté des Sciences de Tunis).

RiskEval vise à devenir une bibliothèque Python qui vérifie si la performance annoncée d'un modèle de risque de crédit est fiable, ou si elle dépend surtout de la façon dont elle est mesurée.

> **In short:** on 1 million US small business loans, the AUC of a gradient boosting model drops from 0.720 (random cross-validation) to 0.587 (future loans). Confidence intervals clustered by current loan holder are 4 to 5 times wider than intervals clustered by borrower.

## Résultat principal

Une banque veut prédire, **le jour où elle accorde un prêt**, s'il sera remboursé. Un bon score mesuré sur le passé ne garantit pas un bon score sur les nouveaux prêts.

| Évaluation (AUC) | Régression logistique | Gradient boosting |
|---|---|---|
| A. Validation croisée classique (mélange aléatoire) | 0,646 | 0,720 |
| B. Groupée par détenteur actuel du prêt | 0,622 | 0,682 |
| E. Groupée par emprunteur | 0,646 | 0,720 |
| C. Prêts futurs (2010-2019) | **0,524** | **0,587** |

- La baisse la plus forte apparaît sur les prêts futurs.
- Le groupement par emprunteur n'a pas d'effet visible.
- Sur les prêts futurs, les modèles prédisent 28,2 % (logistique) et 25,8 % (boosting) de défauts, contre 7,9 % observés.

La cause de la chute temporelle n'est pas encore isolée.

## Incertitude : le choix du groupe compte

Intervalles de confiance à 95 % sur les prêts futurs (bootstrap, 200 tirages) :

| AUC | Par prêt | Par emprunteur | Par détenteur actuel |
|---|---|---|---|
| Logistique | [0,521 ; 0,527] | [0,520 ; 0,527] | [0,506 ; 0,540] |
| Boosting | [0,584 ; 0,590] | [0,584 ; 0,590] | [0,572 ; 0,600] |
| Écart (boosting - logistique) | [0,060 ; 0,067] | [0,060 ; 0,067] | [0,050 ; 0,080] |

L'avantage du boosting reste positif dans les trois cas. Le détenteur actuel n'étant pas forcément la banque d'origine, la dernière colonne est une analyse de sensibilité.

## Deux variables problématiques

**La durée du prêt (`TermInMonths`)** semble modifiée après le défaut :

- 82,0 % des prêts remboursés ont une durée multiple de 12 mois, contre 8,9 % des défauts ;
- utilisée seule, elle atteint une AUC de 0,780 ;
- aucune des 15 autres variables testées ne dépasse 0,638.

**L'état de la banque (`BankState`)** décrit très probablement la banque à laquelle le prêt est attribué aujourd'hui. Le dictionnaire SBA définit la banque ainsi.

Les deux variables sont exclues des modèles. Retirer `BankState` a nettement réduit l'écart entre les évaluations A et B (de 0,065 à 0,024 pour la régression logistique).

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
| `notebooks/03_modeles.ipynb` | Modèles, évaluations, bootstrap |
| `notebooks/04_verification_banque.ipynb` | Test de l'identifiant du prêteur |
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
- La banque d'origine n'est pas identifiée dans les données utilisées.
- L'identifiant de l'emprunteur est approximatif (nom et adresse).
- Le test de fuite examine les variables une par une.
- Le bootstrap ne mesure que l'incertitude liée au test : les modèles restent fixes.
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
| **Validation groupée** | Tous les prêts d'un même groupe restent du même côté du découpage |
| **AUC** | Capacité à classer les risques : 0,5 correspond au hasard, 1 à un classement parfait |
| **Fuite de données** | Information indisponible au moment réel de la décision |
| **Censure** | L'issue finale n'est pas encore connue (prêt en cours) |
| **Bootstrap** | Rééchantillonnage répété pour mesurer l'incertitude |
| **Intervalle de confiance** | Plage de valeurs reflétant l'incertitude d'une estimation |

---

*Développé avec l'aide d'outils d'IA.*
