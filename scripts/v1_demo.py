"""RiskEval V1 : "Votre modele generalise-t-il vraiment ?"

Usage :
    python v1_demo.py --donnees C:\\Users\\USER\\Desktop\\DATASETS\\sba_prepare.csv.gz --sortie resultats

Idee : on entraine 2 modeles sur 2000-2009, puis on compare TROIS facons de
mesurer leur qualite (l'AUC, entre 0.5 = hasard et 1 = parfait) :
  A. validation croisee classique (melange aleatoire)      -> la plus optimiste
  B. validation croisee par banque (aucune banque partagee) -> plus honnete
  C. test sur le futur reel (prets approuves en 2010-2019)  -> la verite
Si A est bien au-dessus de C, la validation classique ment : c'est le probleme
que RiskEval veut detecter.
"""
import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas de fenetre, on sauvegarde l'image
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ANNEE_COUPURE = 2009  # entrainement <= 2009, test > 2009
GRAINE = 42

# ATTENTION : TermInMonths est volontairement EXCLUE. Pour les prets radies, elle
# semble reecrite apres coup (valeurs non rondes : 53, 54, 61 mois...) et contient
# donc l'issue du pret. Avec elle, l'AUC du boosting monte a 0.95 (fuite) ; sans
# elle, elle tombe a un niveau plausible. A documenter dans le README.
NUMERIQUES = ["GrossApproval", "SBAGuaranteedApproval",
              "ratio_garanti", "est_franchise", "CongressionalDistrict", "naics2"]
CATEGORIELLES = ["ProcessingMethod", "BusinessType", "BusinessAge", "RevolverStatus",
                 "CollateralInd", "BorrState", "ProjectState", "BankState",
                 "SBADistrictOffice"]


def modele_logistique():
    """Modele simple et lisible : regression logistique."""
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), NUMERIQUES),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CATEGORIELLES),
    ])
    return Pipeline([("prep", prep),
                     ("clf", LogisticRegression(max_iter=300))])


def modele_boosting():
    """Modele plus flexible : arbres de gradient (HistGradientBoosting)."""
    prep = ColumnTransformer([
        ("num", "passthrough", NUMERIQUES),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value",
                               unknown_value=np.nan, encoded_missing_value=np.nan),
         CATEGORIELLES),
    ])
    masque_cat = [False] * len(NUMERIQUES) + [True] * len(CATEGORIELLES)
    return Pipeline([("prep", prep),
                     ("clf", HistGradientBoostingClassifier(
                         categorical_features=masque_cat, max_iter=200,
                         learning_rate=0.1, random_state=GRAINE))])


MODELES = {"Regression logistique": modele_logistique,
           "Gradient boosting": modele_boosting}


def auc_validation_croisee(fabrique, X, y, decoupeur, groupes=None):
    """AUC moyenne sur 5 plis. 'decoupeur' decide comment on separe train/test."""
    scores = []
    for tr, te in decoupeur.split(X, y, groupes):
        m = fabrique().fit(X.iloc[tr], y.iloc[tr])
        scores.append(roc_auc_score(y.iloc[te], m.predict_proba(X.iloc[te])[:, 1]))
    return float(np.mean(scores))


def bootstrap_auc(y, probas, n_rep=200, graine=GRAINE):
    """Intervalle de confiance bootstrap de l'AUC de chaque modele, et de leur ecart.

    Bootstrap = on retire au hasard (avec remise) des lignes du jeu de test,
    on recalcule l'AUC, et on recommence n_rep fois : la dispersion des AUC
    obtenues donne l'incertitude. Les memes tirages servent aux deux modeles,
    ce qui permet de comparer leurs AUC de facon appariee.
    """
    rng = np.random.default_rng(graine)
    n = len(y)
    y = np.asarray(y)
    aucs = {nom: [] for nom in probas}
    for _ in range(n_rep):
        idx = rng.integers(0, n, n)
        for nom, p in probas.items():
            aucs[nom].append(roc_auc_score(y[idx], p[idx]))
    return {nom: np.array(v) for nom, v in aucs.items()}


def main(chemin_donnees, dossier_sortie):
    t0 = time.time()
    dossier_sortie = Path(dossier_sortie)
    dossier_sortie.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(chemin_donnees)
    train = df[df["annee_approbation"] <= ANNEE_COUPURE].reset_index(drop=True)
    test = df[df["annee_approbation"] > ANNEE_COUPURE].reset_index(drop=True)
    cols = NUMERIQUES + CATEGORIELLES
    Xtr, ytr, gtr = train[cols], train["defaut"], train["id_banque"]
    Xte, yte = test[cols], test["defaut"]
    print(f"Entrainement : {len(train):,} prets (defaut {ytr.mean():.1%})")
    print(f"Test futur   : {len(test):,} prets (defaut {yte.mean():.1%})")

    lignes = []
    probas_test = {}
    for nom, fabrique in MODELES.items():
        print(f"\n--- {nom} ---")
        a = auc_validation_croisee(
            fabrique, Xtr, ytr, StratifiedKFold(5, shuffle=True, random_state=GRAINE))
        print(f"A. validation croisee classique : AUC = {a:.3f}  ({time.time()-t0:.0f}s)")
        b = auc_validation_croisee(fabrique, Xtr, ytr, GroupKFold(5), groupes=gtr)
        print(f"B. validation croisee par banque : AUC = {b:.3f}  ({time.time()-t0:.0f}s)")
        m = fabrique().fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]
        c = roc_auc_score(yte, p)
        probas_test[nom] = p
        print(f"C. test sur le futur reel        : AUC = {c:.3f}  ({time.time()-t0:.0f}s)")
        print(f"   defaut moyen predit = {p.mean():.1%} | observe = {yte.mean():.1%}")
        lignes.append({"modele": nom, "AUC_A_classique": a, "AUC_B_par_banque": b,
                       "AUC_C_futur": c, "defaut_predit_test": p.mean(),
                       "defaut_observe_test": yte.mean()})

    # Incertitude : bootstrap sur le test futur
    print("\nBootstrap (200 tirages) sur le test futur...")
    aucs = bootstrap_auc(yte, probas_test)
    noms = list(MODELES)
    for ligne in lignes:
        v = aucs[ligne["modele"]]
        ligne["IC95_bas"], ligne["IC95_haut"] = np.percentile(v, [2.5, 97.5])
    diff = aucs[noms[1]] - aucs[noms[0]]
    d_bas, d_haut = np.percentile(diff, [2.5, 97.5])
    print(f"Ecart d'AUC ({noms[1]} - {noms[0]}) : {diff.mean():+.3f} "
          f"IC95 [{d_bas:+.3f} ; {d_haut:+.3f}]")
    print("Si l'intervalle ne contient pas 0, la difference est statistiquement nette.")

    res = pd.DataFrame(lignes)
    res.to_csv(dossier_sortie / "resultats_v1.csv", index=False)
    print("\n", res.round(3).to_string(index=False))

    # --- Figure ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    x = np.arange(len(noms))
    w = 0.26
    for i, (cle, lab) in enumerate([("AUC_A_classique", "A. Validation classique"),
                                    ("AUC_B_par_banque", "B. Par banque"),
                                    ("AUC_C_futur", "C. Futur reel (2010-2019)")]):
        ax1.bar(x + (i - 1) * w, res[cle], w, label=lab)
    for j, ligne in enumerate(lignes):  # barre d'erreur bootstrap sur C
        ax1.errorbar(j + w, ligne["AUC_C_futur"],
                     yerr=[[ligne["AUC_C_futur"] - ligne["IC95_bas"]],
                           [ligne["IC95_haut"] - ligne["AUC_C_futur"]]],
                     color="black", capsize=4)
    ax1.set_xticks(x)
    ax1.set_xticklabels(noms)
    ax1.set_ylim(0.5, max(0.9, res[["AUC_A_classique"]].max().iloc[0] + 0.03))
    ax1.set_ylabel("AUC (0.5 = hasard)")
    ax1.set_title("Le score depend de la facon de le mesurer")
    ax1.set_ylim(0.5, 0.9)
    ax1.legend(loc="upper left", fontsize=8)

    ax2.bar(x - 0.18, res["defaut_predit_test"] * 100, 0.36, label="Predit par le modele")
    ax2.bar(x + 0.18, res["defaut_observe_test"] * 100, 0.36, label="Observe")
    ax2.set_xticks(x)
    ax2.set_xticklabels(noms)
    ax2.set_ylabel("Taux de defaut moyen (%)")
    ax2.set_title("Sur le futur, les defauts sont surestimes")
    ax2.legend(fontsize=8)
    fig.suptitle("RiskEval V1 - prets SBA 7(a) : entrainement 2000-2009, test 2010-2019")
    fig.tight_layout()
    fig.savefig(dossier_sortie / "figure_v1.png", dpi=150)
    print(f"\nFigure et resultats ecrits dans : {dossier_sortie}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--donnees", required=True, help="chemin de sba_prepare.csv.gz")
    p.add_argument("--sortie", default="resultats", help="dossier de sortie")
    a = p.parse_args()
    main(a.donnees, a.sortie)