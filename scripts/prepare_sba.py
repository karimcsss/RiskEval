"""Etape 2 : preparer le jeu de donnees SBA 7(a) pour RiskEval.

Usage (depuis n'importe quel dossier) :
    python prepare_sba.py --dossier C:\\Users\\USER\\Desktop\\DATASETS

Ce que fait le script :
  1. lit les fichiers FOIA_7a_FY*.csv du dossier et les met bout a bout ;
  2. garde uniquement les prets dont l'issue est connue (rembourse / defaut) ;
  3. cree la cible "defaut" (1 = pret radie, 0 = rembourse) ;
  4. ecarte les colonnes qui trichent (elles connaissent l'avenir) ou inutiles ;
  5. cree quelques variables simples et deux identifiants de groupe ;
  6. sauvegarde le resultat et affiche un resume.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

# --- Variables conservees dans le jeu prepare --- (connues AU MOMENT de l'approbation) ---
# Attention : TermInMonths et BankState sont conservées pour l'analyse des fuites.
# Elles ne doivent PAS être utilisées comme variables explicatives.
VARIABLES_CONSERVEES = [
    "GrossApproval",            # montant du pret
    "SBAGuaranteedApproval",    # part garantie par la SBA
    "TermInMonths",             # duree
    "ProcessingMethod",         # type de procedure
    "BusinessType",             # forme juridique
    "BusinessAge",              # anciennete de l'entreprise
    "RevolverStatus",           # credit renouvelable (Y/N)
    "CollateralInd",            # garantie reelle (Y/N)
    "NaicsCode",                # secteur d'activite
    "BorrState",                # etat de l'emprunteur
    "ProjectState",             # etat du projet
    "BankState",                # etat de la banque
    "SBADistrictOffice",        # bureau SBA
    "CongressionalDistrict",    # circonscription
]

# --- Colonnes ecartees et pourquoi (a garder en tete pour le README) ---
# LoanStatus, PaidInFullDate, ChargeOffDate, GrossChargeOffAmount :
#     elles decrivent l'issue du pret = la reponse. Les utiliser serait tricher (fuite).
# InitialInterestRate, FixedorVariableInterestInd :
#     absentes a ~95 % dans 2000-2009, donc non comparables entre les deux periodes.
# SoldSecMrktInd, FirstDisbursementDate, JobsSupported :
#     peut-etre connues apres l'approbation, on les ecarte en V1 par prudence.
# Noms, rues, villes, codes postaux, LocationID, FDIC/NCUA, AsOfDate, Program :
#     identifiants ou constantes, pas des variables utiles.


def charger(dossier):
    fichiers = sorted(Path(dossier).glob("FOIA_7a_FY*.csv"))
    if not fichiers:
        sys.exit(f"Aucun fichier FOIA_7a_FY*.csv trouve dans {dossier}")
    morceaux = []
    for f in fichiers:
        print("Lecture de", f.name)
        morceaux.append(pd.read_csv(f, low_memory=False))
    return pd.concat(morceaux, ignore_index=True)


def nettoyer(txt):
    """Met un texte en majuscules, sans espaces autour (pour comparer des noms)."""
    return txt.fillna("").astype(str).str.upper().str.strip()


def preparer(df):
    print(f"\nLignes au depart : {len(df):,}")
    print("Repartition de LoanStatus :")
    print(df["LoanStatus"].str.strip().value_counts())

    # 2. On garde seulement les prets dont on connait l'issue.
    #    CANCLD = annule (jamais verse), EXEMPT = statut masque, COMMIT = pas encore verse.
    statut = df["LoanStatus"].str.strip()
    df = df[statut.isin(["P I F", "CHGOFF"])].copy()
    statut = df["LoanStatus"].str.strip()

    # 3. La cible : 1 si le pret a ete radie (defaut), 0 s'il a ete rembourse.
    df["defaut"] = (statut == "CHGOFF").astype(int)

    # 5. Variables derivees simples.
    df["date_approbation"] = pd.to_datetime(df["ApprovalDate"])
    df["annee_approbation"] = df["date_approbation"].dt.year
    df["ratio_garanti"] = df["SBAGuaranteedApproval"] / df["GrossApproval"]
    df["est_franchise"] = df["FranchiseCode"].notna().astype(int)
    df["naics2"] = (df["NaicsCode"] // 10000).astype("Int64")  # secteur large

    # Identifiants de groupe : servent a verifier qu'un meme emprunteur
    # (ou une meme banque) n'est pas a la fois en entrainement et en test.
    cle_emprunteur = (
        nettoyer(df["BorrName"]) + "|" + nettoyer(df["BorrStreet"]) + "|"
        + df["BorrZip"].astype(str)
    )
    df["id_emprunteur"] = pd.factorize(cle_emprunteur)[0]
    df["id_banque"] = pd.factorize(nettoyer(df["BankName"]))[0]

    colonnes = (
        ["defaut", "date_approbation", "annee_approbation", "id_emprunteur", "id_banque"]
        + VARIABLES_CONSERVEES
        + ["ratio_garanti", "est_franchise", "naics2"]
    )
    return df[colonnes].reset_index(drop=True)


def resume(df):
    print(f"\nLignes apres filtrage : {len(df):,}")
    print(f"Taux de defaut global : {df['defaut'].mean():.1%}")
    print(f"Emprunteurs distincts : {df['id_emprunteur'].nunique():,}")
    print(f"Banques distinctes    : {df['id_banque'].nunique():,}")
    par_annee = df.groupby("annee_approbation")["defaut"].agg(n_prets="size", taux_defaut="mean")
    par_annee["taux_defaut"] = (par_annee["taux_defaut"] * 100).round(1)
    print("\nPrets et taux de defaut (%) par annee d'approbation :")
    print(par_annee.to_string())
    print("\nValeurs manquantes (%) dans les variables gardees :")
    print((df.isna().mean() * 100).round(1).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dossier", required=True, help="dossier contenant les CSV SBA")
    p.add_argument("--sortie", default=None,
                   help="fichier de sortie (defaut : <dossier>/sba_prepare.csv.gz)")
    args = p.parse_args()

    donnees = preparer(charger(args.dossier))
    resume(donnees)

    sortie = Path(args.sortie) if args.sortie else Path(args.dossier) / "sba_prepare.csv.gz"
    donnees.to_csv(sortie, index=False)
    print("\nFichier ecrit :", sortie)