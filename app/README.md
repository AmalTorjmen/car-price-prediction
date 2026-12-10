# Déploiement – Estimation du prix des voitures (Streamlit)

## Structure attendue
```
app.py
outils.py
requirements.txt
modeles/modele_final.joblib   <- produit par le notebook de modélisation (section 6)
train_prepared.csv            <- optionnel (bornes des champs et variable is_populaire)
```

## Lancement
```bash
pip install -r requirements.txt
streamlit run app.py
```
Utiliser les **mêmes versions** de scikit-learn et xgboost que celles du notebook
(`pip freeze | findstr "scikit-learn xgboost"` sous Windows, `grep` sous Linux/Mac),
sinon le chargement du modèle sauvegardé peut échouer.

## Hypothèses à vérifier
- `km_par_an = kilométrage / max(âge, 1)`
- `is_populaire` est lu dans `train_prepared.csv` (valeur la plus fréquente pour le modèle, sinon la marque) ; sans ce fichier, il vaut 0.
- La cylindrée est saisie dans la même unité que `engine_capacity` du jeu d'entraînement.
