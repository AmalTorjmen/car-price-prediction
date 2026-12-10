"""Logique de l'application (sans Streamlit) : chargement du modèle, options, construction de la ligne."""
import os
import numpy as np
import pandas as pd
import joblib

# Mêmes colonnes et même ordre que dans le notebook de modélisation
COLS_NUM = ["mileage_km", "age", "km_par_an", "fiscal_power",
            "engine_capacity", "is_diesel", "is_populaire"]
COLS_CAT = ["vehicle_condition", "fuel_type", "transmission",
            "body_type", "location", "brand"]
COL_MODELE = "brand_model"
FEATURES = COLS_NUM + COLS_CAT + [COL_MODELE]

# Erreur relative typique mesurée sur le test (MAPE du notebook : 17,3 %)
MAPE_TEST = 0.173

DEFAUTS_NUM = {  # utilisés seulement si train_prepared.csv est absent
    "mileage_km": (0, 100_000, 500_000),
    "age": (0, 6, 30),
    "fiscal_power": (3, 6, 40),
    "engine_capacity": (600, 1500, 6000),
}


def charger_modele(chemin):
    if not os.path.exists(chemin):
        raise FileNotFoundError(chemin)
    return joblib.load(chemin)


def options_categories(modele):
    """Lit les modalités vues à l'entraînement directement dans le pipeline ajusté."""
    pre = modele.named_steps["pre"]
    opts = {}
    for nom, cols in (("cat", COLS_CAT), ("modele", [COL_MODELE])):
        ohe = pre.named_transformers_[nom].named_steps["ohe"]
        for col, cats in zip(cols, ohe.categories_):
            opts[col] = sorted(str(c) for c in cats if pd.notna(c))
    return opts


def modeles_de_la_marque(marque, tous_les_modeles):
    """brand_model commence par le nom de la marque (ex. 'Toyota Land Cruiser')."""
    return [m for m in tous_les_modeles if m.lower().startswith(marque.lower() + " ")
            or m.lower() == marque.lower()]


def charger_stats(csv_path):
    """Optionnel : lit train_prepared.csv pour les bornes numériques et is_populaire."""
    if not os.path.exists(csv_path):
        return None
    df = pd.read_csv(csv_path)
    stats = {"num": {}, "pop_modele": {}, "pop_marque": {}}
    for c in DEFAUTS_NUM:
        if c in df.columns and df[c].notna().any():
            s = df[c].dropna()
            stats["num"][c] = (float(s.min()), float(s.median()), float(s.max()))
    if {"is_populaire", "brand_model", "brand"} <= set(df.columns):
        mode = lambda s: int(s.mode().iloc[0]) if s.notna().any() else 0
        stats["pop_modele"] = df.groupby("brand_model")["is_populaire"].agg(mode).to_dict()
        stats["pop_marque"] = df.groupby("brand")["is_populaire"].agg(mode).to_dict()
    return stats


def bornes(col, stats):
    if stats and col in stats["num"]:
        return stats["num"][col]
    return DEFAUTS_NUM[col]


def is_populaire(marque, modele, stats):
    if not stats:
        return 0
    return stats["pop_modele"].get(modele, stats["pop_marque"].get(marque, 0))


def construire_ligne(v, stats=None):
    """v : dictionnaire des choix de l'utilisateur -> DataFrame d'une ligne au format du pipeline."""
    age = float(v["age"]); km = float(v["mileage_km"])
    ligne = {
        "mileage_km": km,
        "age": age,
        "km_par_an": km / max(age, 1.0),        # hypothèse : kilométrage / max(âge, 1)
        "fiscal_power": float(v["fiscal_power"]),
        "engine_capacity": float(v["engine_capacity"]),
        "is_diesel": int(bool(v["is_diesel"])),
        "is_populaire": is_populaire(v["brand"], v["brand_model"], stats),
    }
    for c in COLS_CAT + [COL_MODELE]:
        ligne[c] = v[c]
    return pd.DataFrame([ligne])[FEATURES]


def predire(modele, v, stats=None):
    prix = float(modele.predict(construire_ligne(v, stats))[0])
    return prix, prix * (1 - MAPE_TEST), prix * (1 + MAPE_TEST)


def fmt(x):
    return f"{x:,.0f}".replace(",", " ")
