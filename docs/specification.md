# RiskEval — Spécification

> **Votre modèle généralise-t-il vraiment ?**
> Une bibliothèque Python de diagnostic statistique de l'évaluation des modèles de machine learning, appliquée au risque de crédit.

*Ce document décrit la bibliothèque visée. L'état actuel du projet est présenté dans le README. La version 1 (notebooks) utilise une cible provisoire qui exclut les prêts en cours.*

---

## 1. Objectif

RiskEval est une bibliothèque Python qui aide à **vérifier si la performance annoncée d'un modèle de machine learning est fiable**.

Elle répond à deux types de problèmes :

1. **L'incertitude statistique** : une métrique calculée sur un échantillon de test est une estimation. Il faut quantifier son incertitude.
2. **La validité de la méthode d'évaluation** : si le découpage entre entraînement et test ne respecte pas la structure des données (individus répétés, ordre temporel, variables connues après coup), la performance mesurée peut être **trop optimiste**, et l'incertitude calculée peut être fausse.

RiskEval se concentre sur la **classification binaire de risque** (défaut de crédit, sinistre, fraude) sur **données tabulaires**.

---

## 2. Problématique

### 2.1 Une métrique est une estimation

Une métrique comme le ROC-AUC calculée sur un ensemble de test dépend de l'échantillon utilisé. Une différence observée entre deux modèles peut donc venir du hasard de l'échantillonnage plutôt que d'une vraie différence de performance.

### 2.2 Une mauvaise validation donne une mauvaise estimation

Le découpage aléatoire classique (`train_test_split`) suppose que les observations sont **indépendantes et identiquement distribuées**. Dans les données de risque réelles, cette hypothèse est souvent fausse :

| Structure des données | Ce qui se passe avec un découpage aléatoire | Conséquence |
|---|---|---|
| **Individus répétés** (un emprunteur a plusieurs prêts) | Le même emprunteur se retrouve en entraînement et en test | Performance surestimée |
| **Évolution dans le temps** (crises, changements de politique de crédit) | Le modèle est testé sur la même période que celle où il a appris | Il paraît robuste alors qu'il échouerait sur le futur |
| **Variables connues après coup** (date de remboursement, montant perdu…) | Le modèle utilise une information indisponible au moment de la décision | Performance irréaliste |
| **Résultats pas encore observés** (prêts encore en cours) | Les prêts en cours sont exclus ou mal étiquetés | Échantillon biaisé |

De plus, si les observations d'un même groupe sont corrélées, les intervalles de confiance calculés comme si elles étaient indépendantes sont **trop étroits**.

### 2.3 Questions auxquelles RiskEval doit répondre

- Ma méthode de validation contient-elle une fuite de données ?
- Quelle est l'incertitude de ma métrique, en tenant compte des groupes ?
- La performance change-t-elle selon la stratégie de validation (aléatoire, par groupe, temporelle) ?
- Deux modèles sont-ils réellement différents, et de combien ?
- Les conclusions restent-elles valables sur une autre période ou un autre sous-groupe ?

---

## 3. Fonctionnalités

La bibliothèque est organisée en sept modules.

### 3.1 `validation` — Diagnostic de la méthode d'évaluation

Détecter automatiquement les erreurs qui compromettent une évaluation :

- **chevauchement de groupes** : un même groupe (emprunteur, entreprise) présent à la fois en entraînement et en test ;
- **ordre temporel** : des observations de test antérieures aux observations d'entraînement ;
- **fuite par variable** : variables trop liées à la cible, ou datées après le moment de la décision ;
- **doublons** entre ensembles d'entraînement et de test ;
- **délai d'observation de la cible** : entraînement sur des résultats qui n'étaient pas encore connus à la date simulée.

Chaque diagnostic produit un avertissement clair et explicable.

### 3.2 `metrics` — Métriques de performance

- **Discrimination** (capacité à classer les risques) : ROC-AUC, PR-AUC.
- **Qualité des probabilités** : score de Brier, log-loss, calibration (courbe de fiabilité, erreur de calibration).
- **Métriques à seuil** : accuracy, précision, rappel, F1. Elles sont fournies, mais signalées comme peu informatives lorsque les classes sont déséquilibrées.

En risque de crédit, la probabilité de défaut est utilisée directement (tarification, provisions). La calibration est donc aussi importante que la discrimination.

### 3.3 `uncertainty` — Quantification de l'incertitude

- **Bootstrap classique** : intervalle de confiance d'une métrique.
- **Bootstrap par groupes** : on rééchantillonne des groupes entiers (par exemple des emprunteurs) plutôt que des observations, pour respecter la dépendance à l'intérieur des groupes.
- Comparaison des deux intervalles, pour montrer l'effet de la dépendance.

Exemple de résultat attendu :

$$
\widehat{AUC} = 0{,}76, \qquad IC_{95\%} = [0{,}74 \,;\, 0{,}78]
$$

### 3.4 `comparison` — Comparaison de modèles

Comparer deux modèles ou plus évalués **sur les mêmes observations** :

- différence de performance avec intervalle de confiance (bootstrap apparié) :

$$
\Delta AUC = AUC_A - AUC_B
$$

- test d'hypothèse sur cette différence ;
- **taille d'effet**, pour distinguer une différence significative d'une différence importante ;
- **correction pour comparaisons multiples** (Holm, Benjamini-Hochberg) lorsque plusieurs modèles sont comparés.

### 3.5 `robustness` — Sensibilité à la stratégie de validation

- Évaluer le même modèle avec plusieurs stratégies : **aléatoire**, **par groupes** (`GroupKFold`), **temporelle** (entraînement sur le passé, test sur le futur).
- Mesurer l'écart de performance entre ces stratégies, avec son incertitude.
- Analyser la performance par **sous-groupe** (région, secteur, période) pour repérer les zones où le modèle se dégrade.

### 3.6 `simulation` — Banc d'essai statistique

Vérifier sur des données synthétiques, dont la vérité est connue, que les méthodes de RiskEval se comportent comme prévu :

- **taux de couverture** des intervalles de confiance (un intervalle à 95 % contient-il la vraie valeur dans environ 95 % des cas ?) ;
- **taux de faux positifs** des tests de comparaison ;
- comportement de chaque méthode lorsque la dépendance entre observations augmente.

### 3.7 `reporting` — Rapports

Produire un rapport synthétique et reproductible, au format Markdown ou HTML, contenant :

- la configuration de l'expérience (données, découpage, modèles, graine aléatoire) ;
- les diagnostics de validation et leurs avertissements ;
- les métriques avec intervalles de confiance ;
- les comparaisons et résultats des tests ;
- une conclusion en langage clair.

---

## 4. Cas d'étude : prêts aux petites entreprises (SBA 7(a))

### 4.1 Source et licence

- **Données** : prêts garantis par le programme 7(a) de la Small Business Administration (SBA) des États-Unis.
- **Source** : `data.sba.gov`, jeu de données « 7(a) & 504 FOIA ».
- **Licence** : domaine public (U.S. Government Works). Les données peuvent être utilisées, modifiées et redistribuées librement.
- **Fichiers utilisés** : exercices fiscaux 2000–2009 et 2010–2019, extraits au 30/09/2026.

Le jeu de données est le cas d'application de la bibliothèque. Il n'est pas l'objectif du projet à lui seul.

### 4.2 Volume

| Fichier | Prêts | Colonnes |
|---|---|---|
| FY2000–2009 | 690 333 | 42 |
| FY2010–2019 | 545 751 | 42 |
| **Total brut** | **1 236 084** | 42 |

### 4.3 Statut des prêts

| Code | Signification | Traitement |
|---|---|---|
| `P I F` | Remboursé intégralement | Conservé |
| `CHGOFF` | Passé en perte (défaut) | Conservé |
| `EXEMPT` | Décaissé, toujours en cours (statut non divulgué) | Conservé |
| `CANCLD` | Annulé, jamais décaissé | Exclu |
| `COMMIT` | Pas encore décaissé | Exclu |

### 4.4 Définition de la cible : défaut à horizon fixe

Les prêts encore en cours (`EXEMPT`) représentent jusqu'à 25 % des prêts récents. Les exclure biaiserait l'échantillon : pour les années récentes, il ne resterait que des prêts déjà terminés, ce qui fait artificiellement monter le taux de défaut observé.

La cible est donc définie **à horizon fixe** :

$$
y = \begin{cases}
1 & \text{si le prêt est passé en perte dans les 60 mois suivant son approbation} \\
0 & \text{sinon}
\end{cases}
$$

Avec une extraction au 30/09/2026 et des approbations jusqu'au 30/09/2019, chaque prêt est observé pendant au moins 7 ans. L'horizon de 60 mois est donc entièrement observable pour tous les prêts, y compris ceux encore en cours.

### 4.5 Variables exclues (fuites)

Ces colonnes ne sont connues qu'après la décision d'octroi. Elles sont retirées des variables explicatives :

| Variable | Raison |
|---|---|
| `LoanStatus`, `PaidInFullDate`, `ChargeOffDate`, `GrossChargeOffAmount` | Contiennent directement le résultat |
| `FirstDisbursementDate` | Son absence révèle une annulation ; connue après l'approbation |
| `SoldSecMrktInd` | La revente sur le marché secondaire a lieu après l'octroi |
| `BankName` et colonnes de la banque | Décrivent la banque **actuelle** du prêt, pas forcément la banque d'origine |
| `TermInMonths` | Semble modifiée après le défaut (voir `notebooks/02_fuites.ipynb`) |
| `AsOfDate` | Constante |

Les noms et adresses des emprunteurs sont retirés après la construction des identifiants de groupe (protection des personnes physiques).

### 4.6 Structure de groupes

| Groupe | Construction | Intérêt |
|---|---|---|
| **Emprunteur** | Nom, rue et code postal normalisés, puis numérotés | Généralisation à des emprunteurs non vus |
| **Détenteur actuel** | `BankName` (banque à laquelle le prêt est attribué aujourd'hui) | Analyse de sensibilité ; le prêteur d'origine n'est pas identifié |
| **Temps** | `ApprovalFY` | Généralisation à des périodes non vues |
| **Géographie / secteur** | `ProjectState`, code NAICS à 2 chiffres | Analyse par sous-groupe |

### 4.7 Un choc temporel réel : la crise de 2008

Calculs préliminaires par exercice fiscal ; les notebooks utilisent l'année civile.

Taux de passage en perte selon l'année d'approbation (statuts bruts) :

| Exercice d'approbation | Passés en perte |
|---|---|
| 2000–2003 | environ 12–13 % |
| 2005 | 21,6 % |
| 2006 | 28,6 % |
| 2007 | 32,5 % |
| 2009 | 13,1 % |
| 2010–2019 | environ 5–8 % |

Les prêts accordés juste avant la crise ont dû être remboursés pendant la récession. Ce choc permet de tester la généralisation temporelle dans des conditions réelles.

### 4.8 Limites connues

- L'identifiant emprunteur est approximatif : une même entreprise écrite de deux façons différentes compte comme deux emprunteurs. La part d'emprunteurs répétés est donc un **minimum**.
- `JobsSupported` est déclaré par le prêteur, sans vérification par la SBA.
- La date de passage en perte est postérieure au défaut réel de paiement.
- Les prêts garantis par la SBA ne représentent pas l'ensemble du crédit aux entreprises.

---

## 5. Protocole expérimental

### Expérience 1 — Fuite par groupe

Entraîner les mêmes modèles avec un découpage **aléatoire**, puis **par emprunteur**. Comparer les performances et leurs intervalles de confiance (bootstrap classique contre bootstrap par groupes).

*Question* : le découpage aléatoire surestime-t-il la performance, et de combien ?

### Expérience 2 — Généralisation temporelle

Simuler un modèle construit avant la crise et testé sur les prêts de 2006–2007.

- **Version honnête** : entraînement uniquement sur les prêts dont le résultat à 60 mois était connu à la date simulée.
- **Version avec fuite temporelle** : entraînement sur des prêts dont le résultat n'était pas encore connu.

*Question* : de combien la performance chute-t-elle face à un changement d'environnement, et la fuite temporelle masque-t-elle cette chute ?

*Prérequis* : avec un horizon de 60 mois, peu de prêts des fichiers actuels ont un résultat connu avant 2006. Le fichier FY1991–FY1999 sera probablement nécessaire.

### Expérience 3 — Comparaison de modèles

Comparer plusieurs modèles (régression logistique, gradient boosting…) sous chaque stratégie de validation, avec correction pour comparaisons multiples.

*Question* : le classement des modèles change-t-il selon la méthode de validation ?

### Expérience 4 — Simulation

Générer des données synthétiques avec une dépendance de groupe contrôlée. Mesurer la couverture des intervalles et le taux de faux positifs des tests.

*Question* : les méthodes de RiskEval sont-elles statistiquement valides, et quand les méthodes classiques échouent-elles ?

---

## 6. Validation de la bibliothèque

- **Tests unitaires** (pytest) pour chaque fonction, y compris les cas limites.
- **Validation par simulation** : propriétés statistiques vérifiées sur données synthétiques (expérience 4).
- **Validation sur données réelles** : application au cas SBA (expériences 1 à 3).

---

## 7. Périmètre

**Inclus**
- Classification binaire de risque sur données tabulaires.
- Diagnostic de validation, incertitude, comparaison, robustesse, simulation, rapports.

**Exclu**
- Construction du « meilleur » modèle de crédit : les modèles servent d'exemples d'évaluation.
- Mise en production, API, interface web.
- Évaluation de modèles de langage (LLM) et d'agents : perspective à long terme uniquement.

---

## 8. Outils

Python, NumPy, pandas, SciPy, scikit-learn, Matplotlib, pytest, Jinja2 (rapports), PyArrow (format Parquet).

Uniquement des outils libres et gratuits.

---

## 9. Résultats attendus

- Une bibliothèque Python installable, documentée et testée.
- Des expériences reproductibles sur le cas SBA et sur données simulées.
- Un rapport montrant, chiffres à l'appui, **quand et de combien une mauvaise méthode de validation fausse les conclusions**.

---

## Glossaire

| Terme | Explication simple |
|---|---|
| **Défaut / passage en perte** | L'emprunteur ne rembourse pas ; le prêteur constate la perte |
| **ROC-AUC** | Probabilité que le modèle donne un score plus élevé à un prêt en défaut qu'à un prêt sain (0,5 = hasard, 1 = parfait) |
| **Calibration** | Accord entre probabilités prédites et fréquences observées |
| **Bootstrap** | Rééchantillonnage répété des données pour estimer la variabilité d'une métrique |
| **Fuite de données** | Information disponible pendant l'évaluation mais pas au moment réel de la décision |
| **Validation par groupes** | Découpage qui garde toutes les observations d'un même groupe du même côté |
| **Validation temporelle** | Entraînement sur le passé, test sur le futur |
| **Horizon fixe** | Fenêtre de temps identique pour tous les prêts pour observer le défaut |
| **Censure** | Situation où le résultat final n'est pas encore connu (prêt en cours) |

