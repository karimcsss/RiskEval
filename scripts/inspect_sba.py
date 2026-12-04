"""Etape 1 : inspecter les fichiers SBA 7(a) pour voir ce qu'ils contiennent.

Usage :
    python inspect_sba.py chemin/fichier_2000_2009.csv chemin/fichier_2010_2019.csv

Ce script ne modifie rien : il lit les fichiers et affiche un resume.
"""
import sys

import pandas as pd


def lire(chemin):
    # Les fichiers du gouvernement US sont parfois en latin-1 et pas en utf-8.
    try:
        return pd.read_csv(chemin, low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(chemin, low_memory=False, encoding="latin-1")


def resume(chemin):
    print("=" * 70)
    print("FICHIER :", chemin)
    df = lire(chemin)
    print("Lignes, colonnes :", df.shape)

    print("\n--- Colonnes (type, % de valeurs manquantes, exemple) ---")
    for col in df.columns:
        manquant = df[col].isna().mean() * 100
        exemple = df[col].dropna().iloc[0] if df[col].notna().any() else "-"
        print(f"{col:<35} {str(df[col].dtype):<10} {manquant:5.1f}%  ex: {exemple}")

    # Colonnes dont le nom evoque l'etat du pret (candidate pour la cible).
    mots = ("status", "chargeoff", "paid")
    candidates = [c for c in df.columns if any(m in c.lower() for m in mots)]
    print("\n--- Colonnes candidates pour la cible (defaut) ---")
    for col in candidates:
        print(f"\n{col} :")
        print(df[col].value_counts(dropna=False).head(10))

    # Colonnes dont le nom evoque la date d'approbation.
    dates = [c for c in df.columns if "approval" in c.lower()]
    print("\n--- Colonnes liees a l'approbation ---")
    for col in dates:
        print(col, "-> exemples :", df[col].dropna().unique()[:5])
    return df


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Donnez au moins un fichier CSV en argument.")
    for chemin in sys.argv[1:]:
        resume(chemin)