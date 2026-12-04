import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API = "http://127.0.0.1:8000"        # adresse de ton API FastAPI

st.set_page_config(page_title="Cinéma : aide à la décision", page_icon="🎬", layout="wide")


@st.cache_data                        # garde le résultat en mémoire : l'API n'est appelée qu'une fois
def appeler(route):
    """Demande des données à l'API et les renvoie sous forme de tableau."""
    return pd.DataFrame(requests.get(f"{API}{route}").json())


# Vérifie que l'API tourne avant d'aller plus loin
try:
    requests.get(API, timeout=3)
except requests.exceptions.ConnectionError:
    st.error("L'API ne répond pas. Lance-la d'abord avec uvicorn.")
    st.stop()

# Menu de navigation à gauche
st.sidebar.title("🎬 Cinéma")
page = st.sidebar.radio("Navigation", ["Explorer le marché", "Estimer un projet"])


# ---------------------------------------------------------------- Page 1
if page == "Explorer le marché":
    st.title("Explorer le marché du cinéma")
    st.caption("6 015 films sortis entre 2000 et 2025 (source : TMDB)")

    genres = appeler("/stats/genres")
    genres["recettes_M"] = genres["recettes_moyennes"] / 1e6

    col1, col2 = st.columns(2)       # deux graphiques côte à côte
    with col1:
        fig = px.bar(genres.sort_values("nb_films"), x="nb_films", y="genre", orientation="h",
                     title="Nombre de films par genre",
                     labels={"nb_films": "Nombre de films", "genre": ""})
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.bar(genres.sort_values("recettes_M"), x="recettes_M", y="genre", orientation="h",
                     title="Recettes moyennes par genre (M$)",
                     labels={"recettes_M": "Recettes moyennes (M$)", "genre": ""})
        st.plotly_chart(fig, use_container_width=True)

    annees = appeler("/stats/annees")
    fig = px.line(annees, x="annee", y="rentabilite_mediane", markers=True,
                  title="Rentabilité médiane des films par année (recettes ÷ budget)",
                  labels={"annee": "Année", "rentabilite_mediane": "Rentabilité (×)"})
    fig.add_hline(y=1, line_dash="dash", line_color="red", annotation_text="Seuil de rentabilité")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Les réalisateurs les mieux notés")
    realisateurs = appeler("/stats/realisateurs")
    st.dataframe(realisateurs[["nom", "nb_films", "note_moyenne"]], hide_index=True)


# ---------------------------------------------------------------- Page 2
else:
    st.title("Estimer les recettes d'un projet de film")
    st.caption("Estimation à partir d'informations connues avant la sortie (régression linéaire)")

    liste_genres = sorted(appeler("/stats/genres")["genre"])

    with st.form("projet"):           # le calcul ne se lance qu'au clic sur le bouton
        col1, col2 = st.columns(2)
        with col1:
            budget = st.number_input("Budget (millions de $)", min_value=0.1, value=50.0)
            duree = st.slider("Durée (minutes)", 60, 200, 110)
            genres_choisis = st.multiselect("Genres", liste_genres, default=["Aventure"])
        with col2:
            mois = st.selectbox("Mois de sortie", range(1, 13), index=6)
            annee = st.number_input("Année de sortie", 2000, 2030, 2026)
            saga = st.checkbox("Le film fait partie d'une saga")
            anglais = st.checkbox("Le film est en anglais", value=True)
        envoye = st.form_submit_button("Estimer les recettes")

    if envoye:
        projet = {"budget": budget * 1e6, "duree_min": duree, "mois": mois, "annee": annee,
                  "saga": saga, "anglais": anglais, "genres": genres_choisis}
        resultat = requests.post(f"{API}/prediction", json=projet).json()

        c1, c2, c3 = st.columns(3)    # trois indicateurs côte à côte
        c1.metric("Recettes estimées", f"{resultat['recettes_estimees_M$']} M$")
        c2.metric("Fourchette probable",
                  f"{resultat['fourchette_M$'][0]} à {resultat['fourchette_M$'][1]} M$")
        c3.metric("Rentabilité estimée", f"× {resultat['rentabilite_estimee']}")
        st.info("Le modèle explique environ la moitié des écarts de recettes entre films : "
                "il donne un ordre de grandeur, pas un chiffre exact.")