# 🚗 Car Price Prediction — Marché tunisien

Prédiction du prix des voitures d'occasion à partir d'annonces tunisiennes (Automobile.tn, Baniola.tn), selon la méthodologie **CRISP-DM**, avec une application **Streamlit** de démonstration.

## 📁 Structure du projet

```
car-price-prediction/
├── data/
│   ├── raw/raw_cars.csv              # Données brutes issues du scraping
│   └── processed/                    # Données préparées (train / test)
├── notebooks/
│   ├── 01_data_understanding.ipynb   # Exploration (EDA)
│   ├── 02_data_preparation.ipynb     # Nettoyage, encodage, split train/test
│   └── 03_modelisation.ipynb         # Entraînement, évaluation, export du modèle
├── scraping/
│   ├── scrape_cars.py                # Collecte des annonces
│   └── data_understanding.py         # Analyse du jeu brut (script)
├── app/
│   ├── app.py                        # Application Streamlit
│   ├── outils.py
│   └── modeles/modele_final.joblib   # Pipeline final (pré-traitement + modèle)
├── reports/figures/                  # Graphiques (avant / après pré-traitement)
├── docs/                             # Présentation, rapport, speech
└── requirements.txt
```

## ⚙️ Installation

```bash
git clone <url-du-repo>
cd car-price-prediction
python -m venv .venv
source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## ▶️ Utilisation

**Notebooks** — à exécuter dans l'ordre depuis le dossier `notebooks/` :
1. `01_data_understanding.ipynb`
2. `02_data_preparation.ipynb` → génère `data/processed/*.csv`
3. `03_modelisation.ipynb` → génère `app/modeles/modele_final.joblib`

**Application** :
```bash
cd app
streamlit run app.py
```
> Utiliser les mêmes versions de scikit-learn / xgboost que lors de l'entraînement, sinon le chargement du modèle peut échouer.

**Scraping** (optionnel, pour régénérer les données) :
```bash
cd scraping
python scrape_cars.py --output ../data/raw/raw_cars.csv
```

## 🔄 Démarche CRISP-DM

| Phase | Contenu |
|---|---|
| Business Understanding | Estimer le prix d'un véhicule d'occasion en Tunisie |
| Data Understanding | Scraping + EDA (`01`) |
| Data Preparation | Nettoyage, valeurs manquantes, encodage, split (`02`) |
| Modeling | Comparaison de modèles, dont XGBoost (`03`) |
| Evaluation | Métriques (R², MAE, RMSE) sur le jeu de test |
| Deployment | Application Streamlit (`app/`) |

## 🛠️ Technologies
Python · pandas · scikit-learn · XGBoost · Matplotlib · Streamlit · BeautifulSoup
