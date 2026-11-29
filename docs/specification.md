# RiskEval — Spécification initiale

## 1. Objectif

RiskEval est une bibliothèque Python destinée à améliorer l'évaluation des modèles de machine learning en intégrant des méthodes statistiques permettant de quantifier l'incertitude, comparer les modèles et analyser la robustesse de leurs performances.

## 2. Problème

Une métrique de performance telle que l'accuracy, le F1-score ou le ROC-AUC fournit généralement une estimation ponctuelle de la performance d'un modèle.

Cependant, cette estimation dépend de l'échantillon utilisé pour l'évaluation.

Une différence observée entre deux modèles peut donc provenir de la variabilité d'échantillonnage plutôt que d'une réelle différence de performance.

RiskEval vise à fournir des outils permettant de répondre à des questions telles que :

- Quelle est l'incertitude associée à une métrique ?
- Quel est l'intervalle de confiance d'une performance ?
- Deux modèles ont-ils une différence de performance statistiquement significative ?
- Quelle est la taille de cette différence ?
- Les conclusions restent-elles valables lorsque les données ou la stratégie de validation changent ?

## 3. Fonctionnalités principales

### 3.1 Validation des données

RiskEval doit permettre de détecter certaines erreurs susceptibles de compromettre l'évaluation d'un modèle :

- chevauchement entre ensembles de données ;
- incohérences dans les données ;
- problèmes liés au découpage train/test ;
- risque de fuite de données ;
- validation temporelle lorsque cela est pertinent.

### 3.2 Évaluation des modèles

La bibliothèque doit calculer plusieurs métriques de classification, notamment :

- Accuracy ;
- Precision ;
- Recall ;
- F1-score ;
- ROC-AUC ;
- PR-AUC.

### 3.3 Quantification de l'incertitude

RiskEval doit permettre d'estimer l'incertitude associée aux métriques à l'aide notamment du bootstrap.

Exemple :

\[
\widehat{AUC}=0.76
\]

avec :

\[
IC_{95\%}=[0.74,0.78].
\]

### 3.4 Comparaison de modèles

RiskEval doit permettre de comparer deux modèles évalués sur les mêmes observations.

Exemple :

\[
\Delta AUC = AUC_A-AUC_B.
\]

La bibliothèque doit fournir une estimation de la différence ainsi qu'une mesure de son incertitude.

### 3.5 Robustesse

RiskEval doit permettre d'étudier l'influence de la stratégie d'évaluation sur les résultats :

- différents échantillons ;
- différentes méthodes de validation ;
- validation temporelle ;
- analyse de sensibilité.

### 3.6 Reporting

La bibliothèque doit pouvoir produire un rapport synthétique contenant :

- métriques ;
- intervalles de confiance ;
- comparaisons ;
- résultats des tests ;
- conclusions ;
- informations sur la configuration de l'expérience.

## 4. Cas d'étude

Un jeu de données Lending Club sera utilisé pour valider expérimentalement RiskEval dans un problème réel de prédiction du risque de crédit.

Le dataset constitue un cas d'application de la bibliothèque et ne constitue pas à lui seul l'objectif du projet.

## 5. Validation de la bibliothèque

RiskEval sera évalué à deux niveaux :

### Validation par simulation

Des données synthétiques seront utilisées afin de vérifier le comportement statistique des méthodes implémentées.

### Validation sur données réelles

La bibliothèque sera appliquée au dataset Lending Club afin d'étudier son utilisation dans un problème réel de machine learning.

## 6. Résultat attendu

Le projet doit aboutir à une bibliothèque Python reproductible, documentée et testée, accompagnée d'expériences permettant de démontrer la validité et l'utilité des méthodes proposées 