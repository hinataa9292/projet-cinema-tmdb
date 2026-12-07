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
    requests.get(API, timeout=10)
except requests.exceptions.ConnectionError:
    st.error("L'API ne répond pas. Lance-la d'abord avec uvicorn.")
    st.stop()
except requests.exceptions.Timeout:
    st.warning("L'API est en train de démarrer (chargement du modèle). Patiente quelques secondes puis appuie sur R.")
    st.stop()

# Menu de navigation à gauche
st.sidebar.title("🎬 Cinéma")
page = st.sidebar.radio("Navigation", ["Explorer le marché", "Estimer un projet",
                                       "Films similaires", "Assistant IA"])


# ---------------------------------------------------------------- Page 1
if page == "Explorer le marché":
    st.title("Explorer le marché du cinéma")
    films = appeler("/films")

    # ----- Filtres dans la barre latérale -----
    st.sidebar.divider()
    st.sidebar.header("Filtres")
    annee_min, annee_max = int(films["annee"].min()), int(films["annee"].max())
    periode = st.sidebar.slider("Période", annee_min, annee_max, (annee_min, annee_max))
    liste_genres = sorted(films["genres"].explode().dropna().unique())
    genres_choisis = st.sidebar.multiselect("Genres", liste_genres, placeholder="Tous les genres")
    liste_familles = sorted(films["famille"].dropna().unique())
    familles_choisies = st.sidebar.multiselect("Familles de films (clustering)", liste_familles,
                                               placeholder="Toutes les familles")
    note_min = st.sidebar.slider("Note minimale", 0.0, 10.0, 0.0, 0.5)

    # ----- Application des filtres -----
    filtre = films["annee"].between(*periode) & (films["note_moyenne"] >= note_min)
    if genres_choisis:
        filtre &= films["genres"].apply(lambda g: isinstance(g, list) and any(x in g for x in genres_choisis))
    if familles_choisies:
        filtre &= films["famille"].isin(familles_choisies)
    selection = films[filtre]

    st.caption(f"{len(selection)} films sélectionnés sur {len(films)} (source : TMDB)")
    if selection.empty:
        st.warning("Aucun film ne correspond à ces filtres.")
        st.stop()

    # ----- Indicateurs clés -----
    argent = selection.dropna(subset=["budget", "recettes"])     # films dont on connaît budget ET recettes
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Films", len(selection))
    k2.metric("Note moyenne", f"{selection['note_moyenne'].mean():.2f} / 10")
    k3.metric("Budget médian", f"{argent['budget'].median() / 1e6:.1f} M$" if len(argent) else "—")
    k4.metric("Rentabilité médiane",
              f"× {(argent['recettes'] / argent['budget']).median():.2f}" if len(argent) else "—")

    # ----- Les genres -----
    par_genre = selection.explode("genres")                      # un film à 3 genres → 3 lignes
    stats_g = par_genre.groupby("genres").agg(nb_films=("titre", "count"),
                                              recettes_M=("recettes", "mean")).reset_index()
    stats_g["recettes_M"] = stats_g["recettes_M"] / 1e6
    # Les genres choisis dans le filtre sont mis en avant, les autres sont ceux qui leur sont associés
    stats_g["type"] = "Genre choisi"
    if genres_choisis:
        stats_g.loc[~stats_g["genres"].isin(genres_choisis), "type"] = "Genre associé"
        st.caption("En gris : les genres souvent combinés avec ta sélection "
                   "(un film peut avoir plusieurs genres).")
    couleurs = {"Genre choisi": "#83c9ff", "Genre associé": "#5a6270"}

    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(stats_g.sort_values("nb_films"), x="nb_films", y="genres", orientation="h",
                     color="type", color_discrete_map=couleurs, title="Nombre de films par genre",
                     labels={"nb_films": "Nombre de films", "genres": ""})
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width="stretch")
    with col2:
        fig = px.bar(stats_g.sort_values("recettes_M"), x="recettes_M", y="genres", orientation="h",
                     color="type", color_discrete_map=couleurs, title="Recettes moyennes par genre (M$)",
                     labels={"recettes_M": "Recettes moyennes (M$)", "genres": ""})
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width="stretch")

    # ----- Évolution dans le temps -----
    st.subheader("Évolution dans le temps")
    indicateur = st.radio("Indicateur", ["Nombre de films", "Budget moyen (M$)",
                                         "Recettes moyennes (M$)", "Rentabilité médiane"], horizontal=True)
    if indicateur == "Nombre de films":
        evolution = selection.groupby("annee").size()
    elif indicateur == "Budget moyen (M$)":
        evolution = argent.groupby("annee")["budget"].mean() / 1e6
    elif indicateur == "Recettes moyennes (M$)":
        evolution = argent.groupby("annee")["recettes"].mean() / 1e6
    else:
        evolution = (argent["recettes"] / argent["budget"]).groupby(argent["annee"]).median()
    evolution = evolution.reset_index(name="valeur")

    fig = px.line(evolution, x="annee", y="valeur", markers=True,
                  labels={"annee": "Année", "valeur": indicateur})
    if indicateur == "Rentabilité médiane":
        fig.add_hline(y=1, line_dash="dash", line_color="red", annotation_text="Seuil de rentabilité")
    st.plotly_chart(fig, width="stretch")

    # ----- Les films de la sélection -----
    st.subheader("Les films de la sélection")
    noms_tri = {"note_moyenne": "Note", "recettes": "Recettes", "budget": "Budget",
                "nb_votes": "Popularité (nombre de votes)"}
    tri = st.selectbox("Trier par", list(noms_tri), format_func=lambda c: noms_tri[c])
    connus = st.checkbox("Uniquement les films dont le budget et les recettes sont connus", value=True)
    base = argent if connus else selection
    top = base.sort_values(tri, ascending=False).head(20).copy()
    top["genres"] = top["genres"].apply(lambda g: ", ".join(g) if isinstance(g, list) else "")
    top["budget"] = top["budget"] / 1e6
    top["recettes"] = top["recettes"] / 1e6
    st.dataframe(
        top[["titre", "annee", "genres", "note_moyenne", "budget", "recettes", "famille"]],
        hide_index=True,
        column_config={
            "titre": "Titre", "annee": "Année", "genres": "Genres", "famille": "Famille",
            "note_moyenne": st.column_config.NumberColumn("Note", format="%.2f"),
            "budget": st.column_config.NumberColumn("Budget (M$)", format="%.1f"),
            "recettes": st.column_config.NumberColumn("Recettes (M$)", format="%.1f"),
        },
    )

    # ----- Réalisateurs (classement global) -----
    st.subheader("Les réalisateurs les mieux notés")
    st.caption("Classement global, non filtré (réalisateurs avec au moins 5 films)")
    realisateurs = appeler("/stats/realisateurs")
    st.dataframe(
        realisateurs[["nom", "nb_films", "note_moyenne"]],
        hide_index=True,
        column_config={
            "nom": "Réalisateur",
            "nb_films": "Nombre de films",
            "note_moyenne": st.column_config.NumberColumn("Note moyenne", format="%.2f"),
        },
    )


# ---------------------------------------------------------------- Page 2
elif page == "Estimer un projet":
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


# ---------------------------------------------------------------- Page 3
elif page == "Films similaires":
    st.title("Films similaires")
    st.caption("Recherche vectorielle sur les résumés des films (MongoDB Atlas Vector Search)")

    def afficher_resultats(reponse):
        """Affiche le tableau renvoyé par l'API, ou le message d'erreur."""
        if reponse.status_code == 404:
            st.error(reponse.json()["detail"])
            return
        resultats = pd.DataFrame(reponse.json())
        resultats["genres"] = resultats["genres"].str.join(", ")     # liste → texte lisible
        resultats["score"] = (resultats["score"] * 100).round(1)      # 0.83 → 83.0
        st.dataframe(
            resultats[["titre", "annee", "genres", "note_moyenne", "score"]],
            hide_index=True,
            column_config={
                "titre": "Titre", "annee": "Année", "genres": "Genres",
                "note_moyenne": st.column_config.NumberColumn("Note", format="%.2f"),
                "score": st.column_config.ProgressColumn(
                    "Similarité (%)", min_value=0, max_value=100, format="%.1f"),
            },
        )
        st.info("La similarité porte sur le résumé uniquement : elle rapproche des histoires, "
                "pas forcément le même style ou le même public.")

    @st.cache_data
    def liste_titres():
        """Liste des titres pour le menu déroulant."""
        return requests.get(f"{API}/titres").json()

    onglet_film, onglet_texte = st.tabs(["À partir d'un film", "Décrire une histoire"])

    # Onglet 1 : on part d'un film existant
    with onglet_film:
        titre = st.selectbox("Choisis un film (tu peux taper pour chercher)", liste_titres())
        nombre = st.slider("Nombre de films", 3, 10, 5, key="nombre_film")
        if st.button("Chercher", key="bouton_film"):
            afficher_resultats(requests.get(f"{API}/similaires",
                                            params={"titre": titre, "nombre": nombre}))

    # Onglet 2 : l'utilisateur décrit l'histoire avec ses propres mots
    with onglet_texte:
        st.caption("Décris une **histoire** (personnages, situation, thème). "
                   "Pour une question sur des personnes ou des chiffres, utilise l'Assistant IA.")
        texte = st.text_area("Décris l'histoire que tu cherches",
                             placeholder="Ex : un voleur qui s'infiltre dans les rêves des gens pour voler leurs secrets")
        nombre_texte = st.slider("Nombre de films", 3, 10, 5, key="nombre_texte")
        if st.button("Rechercher", key="bouton_texte") and texte:
            afficher_resultats(requests.get(f"{API}/recherche",
                                            params={"texte": texte, "nombre": nombre_texte}))


# ---------------------------------------------------------------- Page 4
elif page == "Assistant IA":
    st.title("Assistant IA")
    st.caption("Pose une question en français. L'assistant (Qwen 2.5 3B, exécuté en local) choisit "
               "la bonne analyse et répond uniquement à partir des données du projet (MongoDB et Neo4j).")

    # L'historique de la conversation est gardé en mémoire tant que la page est ouverte
    if "historique" not in st.session_state:
        st.session_state.historique = []

    # Affiche les messages précédents
    for message in st.session_state.historique:
        with st.chat_message(message["role"]):
            st.write(message["contenu"])
            if message.get("donnees") is not None:
                with st.expander("Voir la source des données"):
                    st.write(f"Outil : **{message['outil']}** | critère : **{message['critere']}**")
                    st.json(message["donnees"])

    # Barre de question en bas de la page
    question = st.chat_input("Ex : Quel genre est le plus rentable ?")
    if question:
        st.session_state.historique.append({"role": "user", "contenu": question})
        with st.spinner("L'assistant réfléchit…"):
            r = requests.post(f"{API}/assistant", json={"question": question}).json()
        st.session_state.historique.append({
            "role": "assistant", "contenu": r["reponse"],
            "outil": r["outil"], "critere": r["critere"], "donnees": r["donnees"],
        })
        st.rerun()                     # réaffiche la page avec la nouvelle réponse