import streamlit as st
import outils as o

st.set_page_config(page_title="Prix des voitures – Tunisie", page_icon="🚗", layout="centered")

CHEMIN_MODELE = "modeles/modele_final.joblib"
CHEMIN_TRAIN = "../data/processed/train_prepared.csv"   # optionnel (bornes des champs + variable is_populaire)


@st.cache_resource
def charger():
    modele = o.charger_modele(CHEMIN_MODELE)
    return modele, o.options_categories(modele), o.charger_stats(CHEMIN_TRAIN)


st.title("🚗 Estimation du prix d'une voiture")
st.caption("Modèle XGBoost entraîné sur des annonces tunisiennes (Automobile.tn, Baniola.tn).")

try:
    modele, opts, stats = charger()
except FileNotFoundError:
    st.error(f"Modèle introuvable : `{CHEMIN_MODELE}`. Lance le notebook de modélisation "
             "(section 6) puis place le dossier `modeles/` à côté de `app.py`.")
    st.stop()

# ---------- Saisie ----------
st.subheader("Caractéristiques du véhicule")
c1, c2 = st.columns(2)

with c1:
    marque = st.selectbox("Marque", opts["brand"])
    liste_modeles = o.modeles_de_la_marque(marque, opts["brand_model"]) or opts["brand_model"]
    modele_voiture = st.selectbox("Modèle", liste_modeles)
    etat = st.selectbox("État", opts["vehicle_condition"])
    neuf = etat.strip().lower() == "neuf"
    amin, amed, amax = o.bornes("age", stats)
    age = st.number_input("Âge (années)", min_value=0, max_value=int(amax), step=1,
                          value=0 if neuf else int(amed), disabled=neuf)
    kmin, kmed, kmax = o.bornes("mileage_km", stats)
    km = st.number_input("Kilométrage (km)", min_value=0, max_value=int(kmax), step=1000,
                         value=0 if neuf else int(kmed), disabled=neuf)

with c2:
    carburant = st.selectbox("Type de carburant", opts["fuel_type"])
    diesel = st.checkbox("Moteur diesel")
    boite = st.selectbox("Boîte de vitesses", opts["transmission"])
    carrosserie = st.selectbox("Carrosserie", opts["body_type"])
    ville = st.selectbox("Localisation", opts["location"])
    fmin, fmed, fmax = o.bornes("fiscal_power", stats)
    puiss = st.number_input("Puissance fiscale (CV)", min_value=int(fmin), max_value=int(fmax),
                            value=int(fmed), step=1)
    emin, emed, emax = o.bornes("engine_capacity", stats)
    cyl = st.number_input("Cylindrée", min_value=float(emin), max_value=float(emax),
                          value=float(emed), step=50.0)

# ---------- Prédiction ----------
if st.button("Estimer le prix", type="primary", use_container_width=True):
    choix = {"brand": marque, "brand_model": modele_voiture, "vehicle_condition": etat,
             "age": age, "mileage_km": km, "fuel_type": carburant, "is_diesel": diesel,
             "transmission": boite, "body_type": carrosserie, "location": ville,
             "fiscal_power": puiss, "engine_capacity": cyl}
    prix, bas, haut = o.predire(modele, choix, stats)
    st.divider()
    st.metric("Prix estimé", f"{o.fmt(prix)} DT")
    st.write(f"Fourchette indicative (± {o.MAPE_TEST*100:.0f} %) : "
             f"**{o.fmt(bas)} – {o.fmt(haut)} DT**")
    st.caption("L'erreur moyenne du modèle sur le jeu de test est d'environ 17 % (MAE ≈ 11 400 DT). "
               "Les estimations sont moins fiables pour les voitures neuves très chères, "
               "les marques rares et les véhicules à moins de 33 000 DT.")
