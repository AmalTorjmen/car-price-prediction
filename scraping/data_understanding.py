#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CRISP-DM -- Phase 2 : Compréhension des données (Data Understanding)
Projet : Car Price Prediction -- marché tunisien (Automobile.tn + Baniola.tn)

Ce script travaille sur le jeu de données BRUT produit par scrape_cars.py :
  * aucune ligne n'est supprimée (les doublons sont seulement COMPTÉS) ;
  * aucune valeur manquante n'est remplacée (les NaN restent des NaN) ;
  * le CSV est lu en texte (dtype=str) et sans conversion automatique des
    chaînes "N/A", "NA", "null"... en valeurs manquantes, afin de ne rien altérer.

Pour pouvoir tracer des graphiques, des colonnes numériques *dérivées* sont
calculées dans une copie de travail (prix en DT, année, kilométrage...). Le
DataFrame brut n'est jamais modifié.

Utilisation :
    python data_understanding.py cars_raw.csv
    python data_understanding.py cars_raw.csv --output graphiques_comprehension

Dépendances : pandas, numpy, matplotlib, seaborn
Sorties     : PNG numérotés + rapport_qualite_donnees.txt dans le dossier de sortie
"""
import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : on enregistre seulement les images
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

# --------------------------------------------------------------------------- #
# CONFIGURATION
# --------------------------------------------------------------------------- #
EXPECTED_COLUMNS = [
    "source", "vehicle_condition", "price", "brand", "model", "year",
    "mileage_km", "fuel_type", "transmission", "fiscal_power",
    "engine_capacity", "body_type", "location",
]
COND_NEW, COND_USED = "Neuf", "Occasion"
MISSING_LABEL = "Non renseigné"          # étiquette d'affichage uniquement
TOP_N = 15                               # marques / modèles affichés
TOP_BRANDS_PRICE = 10                    # marques dans les boxplots de prix
TOP_FUELS_PRICE = 6                      # carburants dans les boxplots de prix
YEAR_MIN, YEAR_MAX = 1980, datetime.now().year + 1   # bornes de plausibilité
PRICE_LOW, PRICE_HIGH = 5_000, 500_000   # prix "suspects" (DT), simple signalement
MILEAGE_HIGH = 500_000                   # kilométrage "suspect" (km)

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
plt.rcParams.update({
    "figure.dpi": 100,
    "savefig.dpi": 150,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "figure.titlesize": 16,
    "figure.titleweight": "bold",
})


# --------------------------------------------------------------------------- #
# FORMATAGE FRANÇAIS
# --------------------------------------------------------------------------- #
def fr_int(x):
    """12345 -> '12 345'"""
    return f"{x:,.0f}".replace(",", " ")


def fr_pct(x, d=1):
    """12.345 -> '12,3 %'"""
    return f"{x:.{d}f}".replace(".", ",") + " %"


def fr_num(x, d=1):
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


FMT_THOUSANDS = FuncFormatter(lambda v, _: fr_int(v))


def make_palette(values):
    values = list(dict.fromkeys(values))
    return dict(zip(values, sns.color_palette("Set2", max(len(values), 3))))


# --------------------------------------------------------------------------- #
# LECTURE + COLONNES DÉRIVÉES (la copie de travail ne touche pas au brut)
# --------------------------------------------------------------------------- #
def load_raw(path):
    df = pd.read_csv(
        path,
        dtype=str,                # aucune conversion implicite (ex. "09.2013" -> 9.2013)
        encoding="utf-8-sig",
        keep_default_na=False,    # "N/A", "null"... restent des textes
        na_values=[""],           # seules les cellules vides deviennent NaN
    )
    absent = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if absent:
        sys.exit(f"Colonnes absentes du fichier : {absent}\nColonnes trouvées : {list(df.columns)}")
    return df


def parse_number(value):
    """'139 990 DT' -> 139990 ; '60 000 km' -> 60000 ; '1.5 L' -> 1.5 ; sinon NaN."""
    if pd.isna(value):
        return np.nan
    s = str(value).replace("\xa0", " ").replace("\u202f", " ")
    m = re.search(r"\d[\d\s.,]*", s)
    if not m:
        return np.nan
    tok = re.sub(r"\s+", "", m.group(0)).rstrip(".,")
    if re.fullmatch(r"\d+[.,]\d{1,2}", tok):      # vrai séparateur décimal
        tok = tok.replace(",", ".")
    else:                                          # séparateur de milliers
        tok = re.sub(r"[.,]", "", tok)
    try:
        return float(tok)
    except ValueError:
        return np.nan


def parse_year(value):
    """'09.2013' -> 2013 ; '2011' -> 2011 ; sinon NaN."""
    if pd.isna(value):
        return np.nan
    found = re.findall(r"(?:19|20)\d{2}", str(value))
    return float(found[-1]) if found else np.nan


def canonical_labels(series):
    """Regroupe les variantes de casse (Kia / KIA) sous la graphie la plus fréquente.
    Sert uniquement à l'affichage ; la colonne brute n'est pas modifiée."""
    raw = series.astype("object").where(series.notna(), None)
    raw = raw.map(lambda x: str(x).strip() if x is not None else None)
    key = raw.map(lambda x: x.casefold() if x is not None else None)
    tmp = pd.DataFrame({"raw": raw, "key": key}).dropna()
    best = tmp.groupby("key")["raw"].agg(lambda x: x.value_counts().index[0])
    return key.map(best)


def build_analysis_frame(df):
    a = df.copy()
    a["price_num"] = a["price"].map(parse_number)
    a["year_num"] = a["year"].map(parse_year)
    a["mileage_num"] = a["mileage_km"].map(parse_number)
    a["brand_lbl"] = canonical_labels(a["brand"])
    a["model_lbl"] = canonical_labels(a["model"])
    a["brand_model"] = (a["brand_lbl"].fillna("?") + " " + a["model_lbl"].fillna("?")).where(
        a["brand_lbl"].notna() | a["model_lbl"].notna())
    return a


def show_missing(series):
    """Pour l'affichage seulement : les NaN / vides sont comptés dans une catégorie."""
    s = series.astype("object")
    s = s.where(s.notna(), MISSING_LABEL)
    return s.map(lambda x: MISSING_LABEL if str(x).strip() == "" else x)


# --------------------------------------------------------------------------- #
# OUTILS DE TRACÉ
# --------------------------------------------------------------------------- #
class Plotter:
    def __init__(self, outdir):
        self.outdir = Path(outdir)
        self.outdir.mkdir(parents=True, exist_ok=True)

    def save(self, fig, name, note=None):
        if note:
            fig.text(0.01, -0.01, note, fontsize=8.5, color="dimgray", ha="left", va="top")
        fig.savefig(self.outdir / name, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"  [OK] {name}")


def annotate_barh(ax, total):
    for p in ax.patches:
        w = p.get_width()
        if not np.isfinite(w) or w <= 0:
            continue
        ax.annotate(f"{fr_int(w)} ({fr_pct(100 * w / total)})",
                    (w, p.get_y() + p.get_height() / 2),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize=9)
    ax.margins(x=0.22)


def annotate_bar(ax, total):
    for p in ax.patches:
        h = p.get_height()
        if not np.isfinite(h) or h <= 0:
            continue
        ax.annotate(f"{fr_int(h)}\n({fr_pct(100 * h / total)})",
                    (p.get_x() + p.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    ax.margins(y=0.18)


def barh_counts(ax, counts, total, color="#3b7ea1"):
    sns.barplot(x=counts.values, y=[str(i) for i in counts.index], orient="h", ax=ax, color=color)
    annotate_barh(ax, total)
    ax.xaxis.set_major_formatter(FMT_THOUSANDS)


def log_price_axis(ax, axis="y"):
    getattr(ax, f"set_{axis}scale")("log")
    ax_obj = ax.yaxis if axis == "y" else ax.xaxis
    ax_obj.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax_obj.set_major_formatter(FMT_THOUSANDS)
    ax_obj.set_minor_formatter(NullFormatter())


# --------------------------------------------------------------------------- #
# GRAPHIQUES
# --------------------------------------------------------------------------- #
def plot_price_distribution(a, P):
    p = a.loc[a["price_num"] > 0, "price_num"]
    if p.empty:
        print("  [!] Aucun prix exploitable : graphique 01 ignoré")
        return
    p99 = p.quantile(0.99)
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[3, 1.2])

    ax1 = fig.add_subplot(gs[0, 0])
    sns.histplot(p[p <= p99], bins=40, kde=True, color="#3b7ea1", ax=ax1)
    ax1.set_title("Distribution des prix (99 % des annonces)")
    ax1.set_xlabel("Prix (DT)")
    ax1.set_ylabel("Nombre d'annonces")
    ax1.xaxis.set_major_formatter(FMT_THOUSANDS)
    ax1.yaxis.set_major_formatter(FMT_THOUSANDS)

    ax2 = fig.add_subplot(gs[0, 1])
    bins = np.logspace(np.log10(p.min()), np.log10(p.max()), 45)
    sns.histplot(p, bins=bins, color="#e76f51", ax=ax2)
    log_price_axis(ax2, "x")
    ax2.set_title("Distribution des prix (échelle log, toutes annonces)")
    ax2.set_xlabel("Prix (DT, échelle log)")
    ax2.set_ylabel("Nombre d'annonces")

    ax3 = fig.add_subplot(gs[1, :])
    sns.boxplot(x=p, color="#8ecae6", fliersize=2, ax=ax3)
    log_price_axis(ax3, "x")
    ax3.set_title("Boîte à moustaches des prix (échelle log)")
    ax3.set_xlabel("Prix (DT, échelle log)")

    stats = (f"n = {fr_int(len(p))}\nmin = {fr_int(p.min())} DT\nmédiane = {fr_int(p.median())} DT\n"
             f"moyenne = {fr_int(p.mean())} DT\nmax = {fr_int(p.max())} DT")
    ax1.text(0.97, 0.95, stats, transform=ax1.transAxes, ha="right", va="top", fontsize=9,
             bbox=dict(boxstyle="round", facecolor="white", edgecolor="lightgray"))
    fig.suptitle("Distribution des prix des voitures")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    n_out = int((p > p99).sum())
    P.save(fig, "01_distribution_prix.png",
           f"Graphique de gauche : {fr_int(n_out)} annonces > {fr_int(p99)} DT (99e centile) non affichées, "
           f"mais conservées dans les données. Prix non exploitables : {fr_int(len(a) - len(p))}.")


def plot_condition(a, P):
    counts = show_missing(a["vehicle_condition"]).value_counts()
    pal = make_palette(counts.index)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5), gridspec_kw={"width_ratios": [1.3, 1]})
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette=pal, legend=False, ax=ax1)
    annotate_bar(ax1, len(a))
    ax1.set_title("Nombre d'annonces par état")
    ax1.set_xlabel("État du véhicule")
    ax1.set_ylabel("Nombre d'annonces")
    ax1.yaxis.set_major_formatter(FMT_THOUSANDS)
    ax2.pie(counts.values, labels=counts.index, colors=[pal[k] for k in counts.index],
            autopct=lambda v: fr_pct(v), startangle=90, counterclock=False,
            wedgeprops=dict(width=0.45, edgecolor="white"))
    ax2.set_title("Répartition en pourcentage")
    fig.suptitle("Voitures neuves vs voitures d'occasion")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    P.save(fig, "02_repartition_neuf_occasion.png")


def plot_ads_per_source(a, P):
    src = show_missing(a["source"])
    cond = show_missing(a["vehicle_condition"])
    tab = pd.crosstab(src, cond)
    order = tab.sum(axis=1).sort_values(ascending=False).index
    long = tab.loc[order].reset_index().melt(id_vars="source", var_name="État", value_name="n")
    totals = tab.sum(axis=1)
    long["site"] = long["source"].map(lambda s: f"{s}\n(total : {fr_int(totals[s])})")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=long, x="site", y="n", hue="État", palette=make_palette(long["État"]), ax=ax)
    annotate_bar(ax, len(a))
    ax.set_title("Nombre d'annonces par site web")
    ax.set_xlabel("Site web")
    ax.set_ylabel("Nombre d'annonces")
    ax.yaxis.set_major_formatter(FMT_THOUSANDS)
    ax.legend(title="État du véhicule")
    fig.tight_layout()
    P.save(fig, "03_annonces_par_site.png")


def plot_top_brands(a, P):
    s = a["brand_lbl"].dropna()
    counts = s.value_counts()
    top = counts.head(TOP_N)
    fig, ax = plt.subplots(figsize=(11, 7.5))
    barh_counts(ax, top, len(a))
    ax.set_title(f"Les {len(top)} marques les plus fréquentes")
    ax.set_xlabel("Nombre d'annonces")
    ax.set_ylabel("Marque")
    fig.tight_layout()
    P.save(fig, "04_top_marques.png",
           f"{len(counts)} marques distinctes (variantes de casse regroupées pour l'affichage) ; "
           f"{fr_int(len(a) - len(s))} annonces sans marque. Pourcentages calculés sur {fr_int(len(a))} annonces.")


def plot_top_models(a, P):
    s = a["brand_model"].dropna()
    counts = s.value_counts()
    top = counts.head(TOP_N)
    fig, ax = plt.subplots(figsize=(11, 7.5))
    barh_counts(ax, top, len(a), color="#2a9d8f")
    ax.set_title(f"Les {len(top)} modèles les plus fréquents (marque + modèle)")
    ax.set_xlabel("Nombre d'annonces")
    ax.set_ylabel("Modèle")
    fig.tight_layout()
    P.save(fig, "05_top_modeles.png",
           f"{len(counts)} couples marque/modèle distincts ; pourcentages calculés sur {fr_int(len(a))} annonces.")


def plot_fuel_transmission(a, P):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw={"width_ratios": [1.25, 1]})
    fuel = show_missing(a["fuel_type"]).value_counts()
    barh_counts(axes[0], fuel.head(10), len(a), color="#e9c46a")
    axes[0].set_title("Types de carburant")
    axes[0].set_xlabel("Nombre d'annonces")
    axes[0].set_ylabel("Carburant (valeur brute)")
    trans = show_missing(a["transmission"]).value_counts()
    barh_counts(axes[1], trans, len(a), color="#9b5de5")
    axes[1].set_title("Types de transmission")
    axes[1].set_xlabel("Nombre d'annonces")
    axes[1].set_ylabel("Transmission")
    fig.suptitle("Répartition des types de carburant et de transmission")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    extra = f" ({len(fuel) - 10} autres valeurs non affichées)" if len(fuel) > 10 else ""
    P.save(fig, "06_carburant_transmission.png",
           f"{len(fuel)} valeurs de carburant distinctes dans les données brutes{extra}.")


def plot_year(a, P):
    d = a.loc[a["year_num"].notna(), ["year_num", "source"]]
    ok = d[(d["year_num"] >= YEAR_MIN) & (d["year_num"] <= YEAR_MAX)]
    if ok.empty:
        print("  [!] Aucune année exploitable : graphique 07 ignoré")
        return
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.histplot(data=ok, x="year_num", hue="source", discrete=True, multiple="stack",
                 palette="Set2", ax=ax)
    med = ok["year_num"].median()
    ax.axvline(med, color="crimson", ls="--", lw=1.5)
    ax.text(med, ax.get_ylim()[1] * 0.97, f" médiane : {int(med)}", color="crimson", va="top")
    ax.set_title("Distribution des années de mise en circulation")
    ax.set_xlabel("Année")
    ax.set_ylabel("Nombre d'annonces")
    ax.yaxis.set_major_formatter(FMT_THOUSANDS)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    leg = ax.get_legend()
    if leg is not None:
        leg.set_title("Site web")
    fig.tight_layout()
    hors = len(d) - len(ok)
    P.save(fig, "07_distribution_annees.png",
           f"{fr_int(len(ok))} annonces avec année valide sur {fr_int(len(a))} "
           f"(les annonces « Neuf » n'ont pas d'année). Hors bornes [{YEAR_MIN}-{YEAR_MAX}] : {hors}.")


def plot_mileage(a, P):
    m = a.loc[a["mileage_num"].notna() & (a["mileage_num"] >= 0), ["mileage_num", "source"]]
    if m.empty:
        print("  [!] Aucun kilométrage exploitable : graphique 08 ignoré")
        return
    p99 = m["mileage_num"].quantile(0.99)
    view = m[m["mileage_num"] <= p99]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.6, 1]})
    sns.histplot(data=view, x="mileage_num", bins=40, kde=True, color="#3b7ea1", ax=ax1)
    ax1.axvline(m["mileage_num"].median(), color="crimson", ls="--", lw=1.5,
                label=f"médiane : {fr_int(m['mileage_num'].median())} km")
    ax1.legend()
    ax1.set_title("Distribution du kilométrage (99 % des annonces)")
    ax1.set_xlabel("Kilométrage (km)")
    ax1.set_ylabel("Nombre d'annonces")
    ax1.xaxis.set_major_formatter(FMT_THOUSANDS)
    ax1.yaxis.set_major_formatter(FMT_THOUSANDS)
    sns.boxplot(data=m, x="source", y="mileage_num", hue="source", palette="Set2",
                fliersize=2, legend=False, ax=ax2)
    ax2.set_title("Kilométrage par site web")
    ax2.set_xlabel("Site web")
    ax2.set_ylabel("Kilométrage (km)")
    ax2.yaxis.set_major_formatter(FMT_THOUSANDS)
    fig.suptitle("Kilométrage des véhicules")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    P.save(fig, "08_distribution_kilometrage.png",
           f"{fr_int(len(m))} annonces avec kilométrage sur {fr_int(len(a))} (les annonces « Neuf » n'en ont pas). "
           f"Histogramme : {len(m) - len(view)} valeurs > {fr_int(p99)} km non affichées (conservées dans les données).")


def plot_price_by_brand(a, P):
    d = a[(a["price_num"] > 0) & a["brand_lbl"].notna()]
    top = d["brand_lbl"].value_counts().head(TOP_BRANDS_PRICE).index
    d = d[d["brand_lbl"].isin(top)].copy()
    if d.empty:
        return
    med = d.groupby("brand_lbl")["price_num"].median().sort_values(ascending=False)
    n = d["brand_lbl"].value_counts()
    order = list(med.index)
    d["marque"] = d["brand_lbl"].map(lambda b: f"{b}\n(n={fr_int(n[b])})")
    order_lbl = [f"{b}\n(n={fr_int(n[b])})" for b in order]
    d["État"] = show_missing(d["vehicle_condition"])
    fig, ax = plt.subplots(figsize=(15, 7))
    sns.boxplot(data=d, x="marque", y="price_num", hue="État", order=order_lbl,
                palette=make_palette(d["État"]), fliersize=2, ax=ax)
    log_price_axis(ax, "y")
    ax.set_title(f"Prix par marque et par état (top {len(top)} marques, triées par prix médian)")
    ax.set_xlabel("Marque")
    ax.set_ylabel("Prix (DT, échelle log)")
    ax.legend(title="État du véhicule")
    fig.tight_layout()
    P.save(fig, "09_prix_par_marque.png",
           "Marques les plus fréquentes uniquement ; échelle logarithmique pour lisibilité ; "
           "aucune valeur extrême retirée.")


def plot_price_by_condition(a, P):
    d = a[a["price_num"] > 0].copy()
    if d.empty:
        return
    d["État"] = show_missing(d["vehicle_condition"])
    d["Site"] = show_missing(d["source"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5))
    sns.boxplot(data=d, x="État", y="price_num", hue="Site", palette="Set2", fliersize=2, ax=ax1)
    log_price_axis(ax1, "y")
    ax1.set_title("Distribution des prix (échelle log)")
    ax1.set_xlabel("État du véhicule")
    ax1.set_ylabel("Prix (DT, échelle log)")
    ax1.legend(title="Site web")
    med = d.groupby(["État", "Site"])["price_num"].median().reset_index()
    sns.barplot(data=med, x="État", y="price_num", hue="Site", palette="Set2", ax=ax2)
    for c in ax2.containers:
        ax2.bar_label(c, labels=[fr_int(v) for v in c.datavalues], padding=3, fontsize=9)
    ax2.margins(y=0.15)
    ax2.yaxis.set_major_formatter(FMT_THOUSANDS)
    ax2.set_title("Prix médian")
    ax2.set_xlabel("État du véhicule")
    ax2.set_ylabel("Prix médian (DT)")
    ax2.legend(title="Site web")
    fig.suptitle("Comparaison des prix selon l'état du véhicule")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    P.save(fig, "10_prix_par_etat.png")


def plot_price_by_fuel(a, P):
    d = a[(a["price_num"] > 0) & a["fuel_type"].notna()].copy()
    top = d["fuel_type"].value_counts().head(TOP_FUELS_PRICE).index
    d = d[d["fuel_type"].isin(top)]
    if d.empty:
        return
    n = d["fuel_type"].value_counts()
    order = list(d.groupby("fuel_type")["price_num"].median().sort_values(ascending=False).index)
    d["carb"] = d["fuel_type"].map(lambda f: f"{f}\n(n={fr_int(n[f])})")
    d["État"] = show_missing(d["vehicle_condition"])
    fig, ax = plt.subplots(figsize=(14, 7))
    sns.boxplot(data=d, x="carb", y="price_num", hue="État",
                order=[f"{f}\n(n={fr_int(n[f])})" for f in order],
                palette=make_palette(d["État"]), fliersize=2, ax=ax)
    log_price_axis(ax, "y")
    ax.set_title("Prix par type de carburant et par état")
    ax.set_xlabel("Type de carburant (valeur brute)")
    ax.set_ylabel("Prix (DT, échelle log)")
    ax.legend(title="État du véhicule")
    fig.tight_layout()
    P.save(fig, "11_prix_par_carburant.png",
           f"Les {len(top)} types de carburant les plus fréquents ; échelle logarithmique ; aucune valeur retirée.")


def plot_missing(a, P):
    cols = EXPECTED_COLUMNS
    miss = a[cols].isna()
    pct = (miss.mean() * 100).sort_values(ascending=False)
    cnt = miss.sum()[pct.index]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1, 1.25]})
    sns.barplot(x=pct.values, y=pct.index, orient="h", color="#e76f51", ax=ax1)
    for p_, c, v in zip(ax1.patches, cnt.values, pct.values):
        ax1.annotate(f"{fr_int(c)} ({fr_pct(v)})", (p_.get_width(), p_.get_y() + p_.get_height() / 2),
                     xytext=(4, 0), textcoords="offset points", va="center", fontsize=9)
    ax1.set_xlim(0, 118)
    ax1.set_title("Valeurs manquantes par colonne")
    ax1.set_xlabel("Part de valeurs manquantes (%)")
    ax1.set_ylabel("Colonne")

    grp = (show_missing(a["source"]) + " – " + show_missing(a["vehicle_condition"]))
    heat = miss.groupby(grp).mean().T.loc[pct.index] * 100
    nb = grp.value_counts()
    heat.columns = [f"{c}\n(n={fr_int(nb[c])})" for c in heat.columns]
    sns.heatmap(heat, annot=True, fmt=".0f", cmap="YlOrRd", vmin=0, vmax=100,
                cbar_kws={"label": "% de valeurs manquantes"}, linewidths=0.5, ax=ax2)
    ax2.set_title("Valeurs manquantes par site et par état (%)")
    ax2.set_xlabel("Site – état")
    ax2.set_ylabel("")
    fig.suptitle("Analyse des valeurs manquantes (données brutes, rien n'a été imputé)")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    P.save(fig, "12_valeurs_manquantes.png")


def plot_quality(observations, n_rows, P):
    obs = [(lbl, c) for lbl, c in observations if c > 0]
    if not obs:
        print("  [!] Aucune anomalie détectée : graphique 13 ignoré")
        return
    obs.sort(key=lambda t: t[1])
    labels, counts = zip(*obs)
    fig, ax = plt.subplots(figsize=(13, max(5, 0.5 * len(obs) + 2)))
    ax.barh(labels, counts, color="#c1121f")
    for i, c in enumerate(counts):
        ax.annotate(f"{fr_int(c)} ({fr_pct(100 * c / n_rows)})", (c, i), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=9)
    ax.set_xlim(0, max(counts) * 1.25)
    ax.xaxis.set_major_formatter(FMT_THOUSANDS)
    ax.set_title("Observations sur la qualité des données (aucune correction appliquée)")
    ax.set_xlabel("Nombre de lignes concernées")
    fig.tight_layout()
    P.save(fig, "13_qualite_donnees.png",
           f"Pourcentages calculés sur {fr_int(n_rows)} lignes. Une ligne peut apparaître dans plusieurs catégories. "
           "Ces points sont à traiter lors de la phase Préparation des données.")


# --------------------------------------------------------------------------- #
# QUALITÉ DES DONNÉES : calculs + rapport texte
# --------------------------------------------------------------------------- #
def spelling_variants(series):
    raw = series.dropna().astype(str).str.strip()
    g = pd.DataFrame({"raw": raw, "key": raw.str.casefold()}).groupby("key")["raw"].unique()
    return {k: list(v) for k, v in g.items() if len(v) > 1}


def quality_analysis(df, a):
    n = len(df)
    used = a["vehicle_condition"] == COND_USED
    new = a["vehicle_condition"] == COND_NEW
    obs, lines = [], []

    def add(label, count, comment=None):
        obs.append((label, int(count)))
        lines.append(f"  - {label} : {fr_int(count)} ({fr_pct(100 * count / n)})" + (f"  -> {comment}" if comment else ""))

    # --- 1. Structure ---
    lines += ["=" * 78, "RAPPORT DE QUALITÉ DES DONNÉES -- COMPRÉHENSION DES DONNÉES (CRISP-DM)", "=" * 78,
              f"Date d'exécution : {datetime.now():%d/%m/%Y %H:%M}", "",
              "1. STRUCTURE", f"  - Lignes : {fr_int(n)} | Colonnes : {df.shape[1]}", ""]
    lines.append("  Répartition source x état :")
    for (s, c), k in a.groupby(["source", "vehicle_condition"], dropna=False).size().items():
        lines.append(f"      {s} / {c} : {fr_int(k)}")
    other = a.loc[~a["vehicle_condition"].isin([COND_NEW, COND_USED]), "vehicle_condition"]
    lines.append("")

    # --- 2. Valeurs manquantes ---
    lines.append("2. VALEURS MANQUANTES (cellules vides)")
    miss = df.isna().sum().sort_values(ascending=False)
    for c, k in miss.items():
        lines.append(f"  - {c:<18}: {fr_int(k):>7} ({fr_pct(100 * k / n)})")
    lines += ["",
              "  Les colonnes year, mileage_km et location sont vides pour les annonces « Neuf » :",
              "  absence STRUCTURELLE (les fiches catalogue ne contiennent pas ces champs), pas une erreur de collecte.",
              "  À ne pas confondre avec les manques « accidentels » sur les annonces d'occasion :"]
    for c in ["price", "brand", "model", "year", "mileage_km", "fuel_type", "transmission",
              "fiscal_power", "engine_capacity", "body_type", "location"]:
        k = int(df.loc[used, c].isna().sum())
        lines.append(f"      Occasion, {c:<16}: {fr_int(k):>6} manquants ({fr_pct(100 * k / max(used.sum(), 1))})")
    lines.append("")

    # --- 3. Anomalies ---
    lines.append("3. OBSERVATIONS SUR LA QUALITÉ (aucune correction appliquée)")

    dup_all = int(df.duplicated().sum())
    add("Lignes strictement dupliquées (copies en plus)", dup_all, "conservées ; à examiner en préparation")
    sub = a[used & a[["brand_lbl", "model_lbl", "year_num", "mileage_num", "price_num"]].notna().all(axis=1)]
    if not sub.empty:
        n_src = sub.groupby(["brand_lbl", "model_lbl", "year_num", "mileage_num", "price_num"])["source"].transform("nunique")
        add("Annonces d'occasion probablement présentes sur les 2 sites", int((n_src > 1).sum()),
            "même marque/modèle/année/km/prix")

    blank = int(sum(df[c].dropna().astype(str).str.strip().eq("").sum() for c in df.columns))
    add("Cellules contenant seulement des espaces", blank)
    ncv = df.apply(lambda col: col.dropna().astype(str).str.strip().str.casefold()
                   .str.match(r"^(n\.?\s?c\.?|n/?a|non (?:communiqu|renseign)\w*|-+|\?)(?:\s|$)").sum())
    add("Valeurs « non communiqué » (ex. « N.C. CV »)", int(ncv.sum()),
        "colonnes : " + ", ".join(f"{c}={int(v)}" for c, v in ncv[ncv > 0].items()) if ncv.sum() else None)

    p_raw = df["price"].notna()
    add("Prix présent mais non convertible en nombre", int((p_raw & a["price_num"].isna()).sum()))
    add("Prix <= 0", int((a["price_num"] <= 0).sum()))
    add(f"Prix < {fr_int(PRICE_LOW)} DT (suspect)", int((a["price_num"] < PRICE_LOW).sum()))
    add(f"Prix > {fr_int(PRICE_HIGH)} DT (suspect)", int((a["price_num"] > PRICE_HIGH).sum()))
    lp = np.log10(a.loc[a["price_num"] > 0, "price_num"])
    if len(lp) > 10:
        q1, q3 = lp.quantile([0.25, 0.75])
        iqr = q3 - q1
        add("Prix atypiques (règle IQR sur log10 du prix)", int(((lp < q1 - 1.5 * iqr) | (lp > q3 + 1.5 * iqr)).sum()))

    y_raw = df["year"].notna()
    add("Année présente mais non reconnue", int((y_raw & a["year_num"].isna()).sum()))
    add(f"Année hors de [{YEAR_MIN}, {YEAR_MAX}]", int(((a["year_num"] < YEAR_MIN) | (a["year_num"] > YEAR_MAX)).sum()))
    with_month = df["year"].notna() & df["year"].astype(str).str.contains(r"[./-]")
    by_src = df.loc[with_month, "source"].value_counts()
    add("Année au format MM.AAAA (au lieu de AAAA)", int(with_month.sum()),
        "par site : " + (", ".join(f"{k}={fr_int(v)}" for k, v in by_src.items()) or "aucun")
        + " ; seule l'année est utilisée pour les graphiques")

    m_raw = df["mileage_km"].notna()
    add("Kilométrage présent mais non convertible", int((m_raw & a["mileage_num"].isna()).sum()))
    add("Occasion avec kilométrage = 0 ou < 100 km", int((used & (a["mileage_num"] < 100)).sum()))
    add(f"Kilométrage > {fr_int(MILEAGE_HIGH)} km (suspect)", int((a["mileage_num"] > MILEAGE_HIGH).sum()))

    add("Neuf avec année / km / localisation renseignés (incohérence)",
        int((new & (df["year"].notna() | df["mileage_km"].notna() | df["location"].notna())).sum()))
    add("Occasion sans année ou sans kilométrage", int((used & (df["year"].isna() | df["mileage_km"].isna())).sum()))
    add("État différent de « Neuf » / « Occasion »", len(other))

    bv = spelling_variants(df["brand"])
    mv = spelling_variants(df["model"])
    add("Marques écrites sous plusieurs graphies (casse)",
        int(df["brand"].dropna().astype(str).str.strip().isin([v for vs in bv.values() for v in vs]).sum()),
        f"{len(bv)} marque(s) concernée(s)")
    add("Modèles écrits sous plusieurs graphies (casse)",
        int(df["model"].dropna().astype(str).str.strip().isin([v for vs in mv.values() for v in vs]).sum()),
        f"{len(mv)} modèle(s) concerné(s)")

    fuel = df["fuel_type"].dropna().astype(str)
    add("Carburant composite / hybride (ex. « Essence · Hybride »)",
        int(fuel.str.contains(r"hybrid|·|/", case=False).sum()),
        f"{fuel.nunique()} valeurs distinctes au total")

    eng = df["engine_capacity"].dropna().astype(str)
    in_l = int(eng.str.contains(r"\bL\b", case=False).sum())
    in_cc = int(eng.str.contains(r"cm", case=False).sum())
    add("Cylindrée en litres (« 1.5 L ») au lieu de cm³", in_l, f"{fr_int(in_cc)} valeurs en cm³ : unités mélangées")
    fisc = df["fiscal_power"].dropna().astype(str)
    n_up, n_lo = int(fisc.str.endswith("CV").sum()), int(fisc.str.endswith("cv").sum())
    add("Puissance fiscale : casse mixte (« CV » / « cv »)", min(n_up, n_lo),
        f"{fr_int(n_up)} en « CV » et {fr_int(n_lo)} en « cv »")
    loc = df["location"].dropna().astype(str)
    add("Localisation détaillée (« Ville, Délégation ») vs gouvernorat seul",
        int(loc.str.contains(",").sum()), "niveaux de granularité différents entre les sites")
    lines.append("")

    # --- 4. Exemples de graphies ---
    lines.append("4. EXEMPLES DE GRAPHIES MULTIPLES")
    for name, v in (("Marques", bv), ("Modèles", mv)):
        ex = [" / ".join(vs) for vs in list(v.values())[:10]]
        lines.append(f"  - {name} : " + (" ; ".join(ex) if ex else "aucune"))
    lines.append("")

    # --- 5. Statistiques descriptives ---
    lines.append("5. STATISTIQUES DESCRIPTIVES (valeurs converties pour l'analyse uniquement)")
    num = a[["price_num", "year_num", "mileage_num"]].rename(
        columns={"price_num": "prix_DT", "year_num": "année", "mileage_num": "kilométrage_km"})
    lines.append(num.describe(percentiles=[.01, .25, .5, .75, .99]).round(0).T.to_string())
    lines.append("")
    lines.append("6. CARDINALITÉ DES COLONNES CATÉGORIELLES")
    for c in ["source", "vehicle_condition", "brand", "model", "fuel_type", "transmission",
              "fiscal_power", "engine_capacity", "body_type", "location"]:
        lines.append(f"  - {c:<18}: {df[c].nunique(dropna=True)} valeurs distinctes")
    lines += ["", "7. POINTS D'ATTENTION POUR LA PHASE « PRÉPARATION DES DONNÉES »",
              "  - Convertir price, mileage_km, engine_capacity, fiscal_power en numériques ; extraire l'année.",
              "  - Harmoniser marques / modèles / carburants ; unifier les unités de cylindrée.",
              "  - Décider du traitement des doublons (dont inter-sites) et des valeurs atypiques.",
              "  - Les « Neuf » n'ont ni année ni kilométrage : envisager un traitement séparé ou une variable d'âge.",
              "  - Choisir une stratégie pour les valeurs manquantes (aucune n'a été imputée ici).", ""]
    return obs, "\n".join(lines)


# --------------------------------------------------------------------------- #
# MAIN
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="CRISP-DM : compréhension des données (Car Price Prediction)")
    ap.add_argument("input", nargs="?", default="data\\raw_cars.csv", help="CSV brut (défaut : raw_cars.csv)")
    ap.add_argument("-o", "--output", default="graphiques_comprehension_donnees",
                    help="dossier de sortie des graphiques")
    args = ap.parse_args()

    if not Path(args.input).exists():
        sys.exit(f"Fichier introuvable : {args.input}")

    print(f"Lecture du jeu de données brut : {args.input}")
    df = load_raw(args.input)
    snapshot = df.copy()                       # pour vérifier à la fin que le brut est intact
    a = build_analysis_frame(df)
    print(f"  {fr_int(len(df))} lignes x {df.shape[1]} colonnes\n")

    P = Plotter(args.output)
    print(f"Génération des graphiques dans « {P.outdir} » :")
    jobs = [
        ("prix", lambda: plot_price_distribution(a, P)),
        ("neuf/occasion", lambda: plot_condition(a, P)),
        ("annonces par site", lambda: plot_ads_per_source(a, P)),
        ("marques", lambda: plot_top_brands(a, P)),
        ("modèles", lambda: plot_top_models(a, P)),
        ("carburant/transmission", lambda: plot_fuel_transmission(a, P)),
        ("années", lambda: plot_year(a, P)),
        ("kilométrage", lambda: plot_mileage(a, P)),
        ("prix par marque", lambda: plot_price_by_brand(a, P)),
        ("prix par état", lambda: plot_price_by_condition(a, P)),
        ("prix par carburant", lambda: plot_price_by_fuel(a, P)),
        ("valeurs manquantes", lambda: plot_missing(a, P)),
    ]
    for name, job in jobs:
        try:
            job()
        except Exception as e:                  # un graphique en échec ne bloque pas les autres
            plt.close("all")
            print(f"  [ERREUR] graphique « {name} » : {type(e).__name__}: {e}")

    print("\nAnalyse de la qualité des données :")
    obs, report = quality_analysis(df, a)
    try:
        plot_quality(obs, len(df), P)
    except Exception as e:
        plt.close("all")
        print(f"  [ERREUR] graphique « qualité » : {type(e).__name__}: {e}")
    report_path = P.outdir / "rapport_qualite_donnees.txt"
    report_path.write_text(report, encoding="utf-8")
    print(f"  [OK] {report_path.name}\n")
    print(report)

    assert df.equals(snapshot), "Le jeu de données brut a été modifié !"
    print(f"Terminé. Données brutes inchangées (aucun doublon supprimé, aucune valeur imputée).\n"
          f"Résultats dans : {P.outdir.resolve()}")


if __name__ == "__main__":
    main()
