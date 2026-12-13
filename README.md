# RiskEval : votre modèle généralise-t-il vraiment ?

Projet de fin d'année (L3 Mathématiques Appliquées, Faculté des Sciences de Tunis).

RiskEval vise à devenir une bibliothèque Python qui vérifie si la performance annoncée d'un modèle de risque de crédit est fiable, ou si elle dépend surtout de la façon dont elle est mesurée.

> **État du projet :** exploration des données et recherche de fuites terminées. Les modèles et la bibliothèque sont en cours de développement.

## La question, en termes simples

Une banque veut prédire, **le jour où elle accorde un prêt**, s'il sera remboursé. Un modèle peut sembler excellent sur les données passées et se tromper sur les nouveaux prêts, par exemple parce qu'il a utilisé une information connue seulement après coup. C'est ce qu'on appelle une **fuite de données**.

## Résultat principal : la durée du prêt contient une fuite

Sur les prêts d'entraînement, la durée (`TermInMonths`) se comporte différemment selon l'issue :

| Observation | Prêts remboursés | Prêts en défaut |
|---|---|---|
| Durées multiples de 12 mois | 82,0 % | 8,9 % |

- Utilisée **seule**, la durée atteint une AUC de **0,780**.
- Aucune des 15 autres variables testées ne dépasse **0,638**.
- Interprétation : la durée semble modifiée après le défaut. Elle est donc exclue du modèle. Les données montrent l'anomalie, mais pas la manière dont le champ est rempli.

## Autres constats

| | Entraînement (1999-2009) | Test (2010-2019) |
|---|---|---|
| Nombre de prêts | 615 140 | 421 921 |
| Taux de défaut | 23,6 % | 7,9 % |

- **Le niveau de risque change fortement** : environ 37 % de défauts pour les prêts de 2007, environ 6 % pour ceux de 2012.
- **Censure** : la part de prêts encore en cours (`EXEMPT`) passe de moins de 1,3 % jusqu'en 2009 à 25,8 % en 2019. Le taux de défaut des années récentes est probablement sous-estimé.

## Données

Prêts aux petites entreprises garantis par le programme **7(a)** de la Small Business Administration (États-Unis), publiés sur [data.sba.gov](https://data.sba.gov) (jeu « 7(a) & 504 FOIA », domaine public).

- 1 236 084 prêts bruts (exercices 2000 à 2019).
- 1 037 061 prêts dont l'issue est connue : remboursé (`P I F`) ou passé en perte (`CHGOFF`).

Cette cible est **provisoire**. La cible prévue est le défaut dans les 60 mois suivant l'approbation.

Les données ne sont pas incluses dans le dépôt.

## Organisation

| Chemin | Contenu |
|---|---|
| `notebooks/01_exploration.ipynb` | Données, cible, découpage temporel, censure |
| `notebooks/02_fuites.ipynb` | Recherche de fuites |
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
4. Créer `statuts.csv.gz` avec le script donné en section 7 du notebook 01, en adaptant le chemin du dossier.
5. Exécuter les notebooks dans l'ordre.

Pour lancer les tests :
```bash
pip install -e ".[dev]"
pytest
```

## Limites actuelles

- Le test de fuite examine les variables **une par une** : il ne détecte pas les fuites faibles ou combinées.
- La cible écarte les prêts en cours, ce qui introduit un biais.
- Les colonnes liées à la banque, comme `BankState`, décrivent peut-être la banque actuelle du prêt et non celle d'origine. Leur usage reste à confirmer.

## Prochaines étapes

1. Comparer la régression logistique et le gradient boosting avec trois validations : aléatoire, par banque et temporelle.
2. Mesurer la calibration, puis l'incertitude par bootstrap.
3. Développer les modules de diagnostic, de comparaison, de simulation et de rapport.

## Glossaire

| Terme | Explication |
|---|---|
| **Défaut** | L'emprunteur ne rembourse pas et le prêteur constate une perte |
| **Variable** | Information sur un prêt utilisée par le modèle (montant, secteur…) |
| **Entraînement / test** | Données pour apprendre, puis données nouvelles pour vérifier |
| **AUC** | Capacité à classer les risques : 0,5 correspond au hasard, 1 à un classement parfait |
| **Fuite de données** | Information indisponible au moment réel de la décision |
| **Censure** | L'issue finale n'est pas encore connue (prêt en cours) |
| **Calibration** | Accord entre les probabilités prédites et les fréquences observées |
| **Bootstrap** | Rééchantillonnage répété pour mesurer l'incertitude |

---

*Développé avec l'aide d'outils d'IA.*