import os
import re
import json
import difflib
from pathlib import Path
from typing import Literal

import certifi
import joblib
import neo4j
import numpy as np
import ollama
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from neo4j import GraphDatabase
from pydantic import BaseModel
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer


# =====================================================================
# CONNEXIONS
# =====================================================================
load_dotenv()                                            # lit le fichier .env

db = MongoClient(os.getenv("MONGO_URI"))["cinema"]       # connexion à MongoDB Atlas

# Connexion à Neo4j Aura (correctif SSL avec certifi, comme dans le notebook)
driver = GraphDatabase.driver(
    os.getenv("NEO4J_URI").replace("neo4j+s://", "neo4j://"),
    auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")),
    encrypted=True,
    trusted_certificates=neo4j.TrustCustomCAs(certifi.where()),
    notifications_min_severity="OFF",                    # masque les avertissements "deprecated"
)

app = FastAPI(
    title="API Cinéma",
    description="Outil d'aide à la décision pour un producteur de cinéma",
)


@app.get("/")
def accueil():
    """Vérifie que l'API fonctionne."""
    return {"message": "L'API Cinéma fonctionne"}


# =====================================================================
# STATISTIQUES (MongoDB, collections créées par les pipelines d'agrégation)
# =====================================================================
@app.get("/stats/genres")
def stats_genres():
    """Nombre de films, note moyenne, budget et recettes moyens par genre."""
    genres = list(db["stats_genres"].find())
    for g in genres:
        g["genre"] = g.pop("_id")                        # renomme _id en genre, plus lisible
    return genres


@app.get("/stats/annees")
def stats_annees():
    """Budget moyen, recettes moyennes et rentabilité médiane par année."""
    annees = list(db["stats_annees"].find().sort("_id", 1))   # tri chronologique
    for a in annees:
        a["annee"] = a.pop("_id")
    return annees


@app.get("/stats/realisateurs")
def stats_realisateurs():
    """Top 20 des réalisateurs les mieux notés (au moins 5 films)."""
    realisateurs = list(db["top_realisateurs"].find().sort("note_moyenne", -1))
    for r in realisateurs:
        r["personne_id"] = r.pop("_id")
    return realisateurs

@app.get("/films")
def liste_films():
    """Liste allégée des films (sans les vecteurs), pour les filtres dynamiques du front."""
    champs = {"_id": 0, "titre": 1, "annee": 1, "genres": 1, "budget": 1, "recettes": 1,
              "note_moyenne": 1, "nb_votes": 1, "langue_originale": 1, "famille": 1}
    return list(db["films"].find({}, champs))



# =====================================================================
# PRÉDICTION DES RECETTES (modèle de régression linéaire)
# =====================================================================
# Chargement du modèle de machine learning (une seule fois, au démarrage de l'API)
sauvegarde = joblib.load(Path(__file__).parent / "modeles" / "regression_recettes.joblib")
modele = sauvegarde["modele"]
variables = sauvegarde["variables"]


class ProjetFilm(BaseModel):
    """Description d'un projet de film, connue avant sa sortie."""
    budget: float               # en dollars
    duree_min: int
    mois: int                   # mois de sortie, de 1 à 12
    annee: int
    saga: bool                  # le film fait-il partie d'une saga ?
    anglais: bool               # le film est-il en anglais ?
    genres: list[str]           # par exemple ["Aventure", "Action"]


@app.post("/prediction")
def prediction(projet: ProjetFilm):
    """Estime les recettes d'un film avant sa sortie."""
    # On construit une ligne avec toutes les variables du modèle, à 0 par défaut
    ligne = {v: 0 for v in variables}
    ligne["log_budget"] = np.log10(projet.budget)
    ligne["duree_min"] = projet.duree_min
    ligne["mois"] = projet.mois
    ligne["annee"] = projet.annee
    ligne["saga"] = int(projet.saga)
    ligne["anglais"] = int(projet.anglais)
    for genre in projet.genres:
        if f"genre_{genre}" in ligne:
            ligne[f"genre_{genre}"] = 1

    log_recettes = modele.predict(pd.DataFrame([ligne])[variables])[0]
    recettes = 10 ** log_recettes        # on annule le logarithme pour revenir en dollars

    return {
        "recettes_estimees_M$": round(recettes / 1e6, 1),
        "fourchette_M$": [round(recettes / 2.5 / 1e6, 1), round(recettes * 2.5 / 1e6, 1)],
        "rentabilite_estimee": round(recettes / projet.budget, 2),
    }


# =====================================================================
# RECHERCHE VECTORIELLE (MongoDB Atlas Vector Search)
# =====================================================================
@app.get("/similaires")
def similaires(titre: str, nombre: int = 5):
    """Renvoie les films dont le résumé ressemble le plus à celui du film demandé."""
    film = db["films"].find_one({"titre": titre, "vecteur": {"$exists": True}},
                                {"titre": 1, "vecteur": 1})
    if film is None:
        # 404 = « introuvable » : le front pourra afficher un message clair
        raise HTTPException(status_code=404, detail=f"Film « {titre} » introuvable ou sans résumé")

    pipeline = [
        {"$vectorSearch": {
            "index": "index_vecteurs",
            "path": "vecteur",
            "queryVector": film["vecteur"],
            "numCandidates": 200,
            "limit": nombre + 1                  # +1 car le film se trouve lui-même
        }},
        {"$match": {"_id": {"$ne": film["_id"]}}},
        {"$project": {"_id": 0, "titre": 1, "annee": 1, "genres": 1, "note_moyenne": 1,
                      "score": {"$meta": "vectorSearchScore"}}}
    ]
    return list(db["films"].aggregate(pipeline))


@app.get("/titres")
def titres():
    """Renvoie la liste triée des titres des films qui ont un vecteur (menu déroulant du front)."""
    return sorted(db["films"].distinct("titre", {"vecteur": {"$exists": True}}))


# Même modèle que dans le notebook : la phrase et les résumés sont dans le même "espace"
modele_texte = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")


@app.get("/recherche")
def recherche(texte: str, nombre: int = 5):
    """Renvoie les films dont le résumé correspond le mieux à une description libre."""
    vecteur = modele_texte.encode(texte, normalize_embeddings=True).tolist()
    pipeline = [
        {"$vectorSearch": {
            "index": "index_vecteurs",
            "path": "vecteur",
            "queryVector": vecteur,              # le vecteur de la phrase tapée
            "numCandidates": 200,
            "limit": nombre
        }},
        {"$project": {"_id": 0, "titre": 1, "annee": 1, "genres": 1, "note_moyenne": 1,
                      "score": {"$meta": "vectorSearchScore"}}}
    ]
    return list(db["films"].aggregate(pipeline))


# =====================================================================
# NEO4J : personnes, filmographies et collaborations (GraphRAG)
# =====================================================================
TRADUCTION_ROLES = {"Director": "Réalisateur", "Writer": "Scénariste", "Screenplay": "Scénariste",
                    "Producer": "Producteur", "Executive Producer": "Producteur exécutif",
                    "Original Music Composer": "Compositeur", "Director of Photography": "Directeur de la photo",
                    "Editor": "Monteur", "Novel": "Auteur du roman", "Story": "Auteur de l'histoire"}

REQUETE_FILMOGRAPHIE = """
CALL db.index.fulltext.queryNodes('recherche_noms', $nom) YIELD node, score
WHERE node:Personne
WITH node AS p ORDER BY p.nb_films DESC LIMIT 1
MATCH (p)-[r:A_TRAVAILLE_SUR]->(f:Film)
RETURN p.nom AS personne, f.titre AS film, f.annee AS annee, f.note AS note,
       collect(CASE WHEN r.type = 'acteur' THEN 'Acteur (' + r.role + ')' ELSE r.role END) AS roles
ORDER BY annee
"""

REQUETE_COLLABORATIONS = """
CALL db.index.fulltext.queryNodes('recherche_noms', $nom1) YIELD node, score
WHERE node:Personne
WITH node AS p1 ORDER BY p1.nb_films DESC LIMIT 1
CALL db.index.fulltext.queryNodes('recherche_noms', $nom2) YIELD node, score
WHERE node:Personne
WITH p1, node AS p2 ORDER BY p2.nb_films DESC LIMIT 1
OPTIONAL MATCH (p1)-[:A_TRAVAILLE_SUR]->(f:Film)<-[:A_TRAVAILLE_SUR]-(p2)
RETURN p1.nom AS personne_1, p2.nom AS personne_2,
       [film IN collect(DISTINCT f) | {titre: film.titre, annee: film.annee}] AS films_communs
"""


def requete_nom(nom):
    """Recherche où TOUS les mots doivent être présents ("Samuel L. Jackson" → "Samuel AND L AND Jackson")."""
    return " AND ".join(re.findall(r"\w+", nom))


@app.get("/personnes/filmographie")
def filmographie(nom: str):
    """Films sur lesquels une personne a travaillé, avec ses rôles (d'après Neo4j)."""
    with driver.session() as session:
        lignes = [l.data() for l in session.run(REQUETE_FILMOGRAPHIE, nom=requete_nom(nom))]
    if not lignes:
        raise HTTPException(status_code=404, detail=f"Aucune personne trouvée pour « {nom} »")
    for l in lignes:
        l["roles"] = ", ".join(sorted(set(TRADUCTION_ROLES.get(r, r) for r in l["roles"])))
    return lignes


@app.get("/personnes/collaborations")
def collaborations(nom1: str, nom2: str):
    """Films sur lesquels deux personnes ont travaillé ensemble (d'après Neo4j)."""
    with driver.session() as session:
        ligne = session.run(REQUETE_COLLABORATIONS,
                            nom1=requete_nom(nom1), nom2=requete_nom(nom2)).single()
    if ligne is None:
        raise HTTPException(status_code=404, detail=f"« {nom1} » ou « {nom2} » introuvable")
    return ligne.data()


# =====================================================================
# ASSISTANT : un SLM (Qwen 2.5 3B via Ollama) branché sur les données
# ① le modèle choisit un outil  ② Python l'exécute  ③ le modèle rédige
# =====================================================================
MODELE_SLM = "qwen2.5:3b"


class Choix(BaseModel):
    """Forme imposée de la réponse du routeur."""
    outil: Literal["stats_genres", "stats_annees", "top_realisateurs", "recherche_histoire",
                   "films_similaires", "filmographie", "collaborations", "hors_sujet"]
    critere: Literal["recettes", "rentabilite", "note", "nombre_films", "budget", "aucun"]
    parametre: str
    parametre_2: str


CONSIGNES_ROUTEUR = """Tu es le routeur d'un assistant pour un producteur de cinéma.
Ta seule tâche : choisir L'OUTIL et le CRITÈRE qui permettent de répondre. Tu ne réponds pas à la question.

Outils :
- stats_genres : comparer les GENRES de films.
  Exemples : "Quel genre rapporte le plus ?", "Quel genre est le mieux noté ?", "Quel genre est le plus rentable ?"
- stats_annees : évolution du cinéma au fil des ANNÉES.
  Exemple : "Les films sont-ils plus rentables qu'il y a 10 ans ?"
- top_realisateurs : le classement des réalisateurs les mieux notés.
  Exemple : "Quels réalisateurs ont les meilleures notes ?"
- recherche_histoire : la question DÉCRIT une histoire sans citer de titre. parametre = la description.
  Exemple : "Un film sur un robot qui tombe amoureux"
- films_similaires : la question CITE le titre d'un film. parametre = uniquement le titre.
  Exemple : "Des films comme Inception" → parametre = "Inception"
- filmographie : les films d'UNE personne précise (acteur, réalisateur…). parametre = le nom de la personne.
  Exemple : "Dans quels films a joué Tarantino ?" → parametre = "Tarantino"
- collaborations : est-ce que DEUX personnes ont travaillé ensemble. parametre = 1re personne, parametre_2 = 2e personne.
  Exemple : "Nolan et Tarantino ont-ils travaillé ensemble ?" → parametre = "Nolan", parametre_2 = "Tarantino"
- hors_sujet : la question ne concerne pas le cinéma.

Critères (uniquement pour stats_genres, sinon "aucun") :
- recettes : rapporte le plus d'argent, recettes, box-office
- rentabilite : le plus rentable, meilleur retour sur investissement
- note : meilleures notes, mieux noté, préféré du public
- nombre_films : le plus de films, le plus produit
- budget : budget le plus élevé, le plus cher

Règles importantes :
- la question parle de GENRE → stats_genres (même si elle parle de notes)
- la question demande un CLASSEMENT de réalisateurs → top_realisateurs
- UNE personne précise est nommée → filmographie
- DEUX personnes sont nommées → collaborations
- un TITRE de film est cité → films_similaires
- une HISTOIRE est décrite sans titre → recherche_histoire
- parametre = "" sauf pour recherche_histoire, films_similaires, filmographie et collaborations
- parametre_2 = "" sauf pour collaborations
"""

CONSIGNES_REDACTION = """Tu es l'assistant d'un producteur de cinéma.
Tu réponds en français, en 2 à 4 phrases, de façon claire et professionnelle.

Règles strictes :
- Tu réponds DIRECTEMENT à la question.
- Pour un CLASSEMENT, il est déjà trié du plus grand au plus petit : le PREMIER élément est le plus élevé.
- Pour une LISTE de films, tu cites TOUS les films de la liste.
- « Jouer dans un film » = films_en_tant_qu_acteur. Si cette liste est vide, la personne n'a joué dans aucun film de la base.
- Tu utilises UNIQUEMENT les données fournies. Tu n'inventes aucun chiffre, aucun titre, aucun nom.
- Tu n'ajoutes aucune supposition ni commentaire sur ce qui n'est pas dans les données.
- Si films_communs est une liste vide, les deux personnes n'ont travaillé ensemble sur aucun film de la base.
- Si les données contiennent "erreur", tu expliques simplement que l'information n'a pas été trouvée.

Unités :
- les champs qui finissent par _M$ sont en millions de dollars (ex : 281.6 → 281,6 M$) ;
- la rentabilite est un multiplicateur, pas un montant (ex : 4.25 → « rapporte 4,25 fois son budget ») ;
- les notes sont sur 10.

Contexte : les données proviennent de 6 015 films (source TMDB) sortis entre 2000 et 2025."""

# Correspondance entre le critère choisi par le modèle et la colonne à trier
COLONNES = {"recettes": "recettes_moyennes_M$", "rentabilite": "rentabilite",
            "note": "note_moyenne", "nombre_films": "nb_films", "budget": "budget_moyen_M$"}


def choisir_outil(question):
    """① Le modèle choisit l'outil, le critère et les paramètres."""
    reponse = ollama.chat(
        model=MODELE_SLM,
        messages=[{"role": "system", "content": CONSIGNES_ROUTEUR},
                  {"role": "user", "content": question}],
        format=Choix.model_json_schema(),                # réponse obligatoirement au format Choix
        options={"temperature": 0},                      # toujours le même choix
    )
    return Choix.model_validate_json(reponse["message"]["content"])


def classement_genres(critere):
    """Top 5 des genres pour un seul critère, trié du plus grand au plus petit."""
    if critere not in COLONNES:
        critere = "recettes"                             # critère par défaut si le modèle a mis "aucun"
    genres = pd.DataFrame(stats_genres())                # appel direct de la fonction de la route
    genres["recettes_moyennes_M$"] = (genres["recettes_moyennes"] / 1e6).round(1)
    genres["budget_moyen_M$"] = (genres["budget_moyen"] / 1e6).round(1)
    genres["rentabilite"] = (genres["recettes_moyennes"] / genres["budget_moyen"]).round(2)
    genres["note_moyenne"] = genres["note_moyenne"].round(2)
    colonne = COLONNES[critere]
    top5 = genres.sort_values(colonne, ascending=False)[["genre", colonne, "nb_films"]].head(5)
    return {"critere": critere, "classement": top5.to_dict("records")}


def trouver_titre(texte):
    """Retrouve le titre exact d'un film à partir d'un titre approximatif."""
    liste = titres()                                     # appel direct de la route /titres
    candidats = [t for t in liste if texte.lower() in t.lower()]
    if candidats:
        return min(candidats, key=len)                   # le plus court est le plus proche
    proches = difflib.get_close_matches(texte, liste, n=1, cutoff=0.6)
    return proches[0] if proches else None


def resumer_filmographie(lignes):
    """Range les films d'une personne par métier, pour que le modèle n'ait pas à trier."""
    def films(metier):
        return [f"{l['film']} ({l['annee']})" for l in lignes if metier in l["roles"]]
    return {
        "personne": lignes[0]["personne"],
        "nombre_de_films": len(lignes),
        "films_en_tant_qu_acteur": films("Acteur"),
        "films_en_tant_que_realisateur": films("Réalisateur"),
        "films_en_tant_que_scenariste": films("Scénariste"),
        "films_en_tant_que_producteur": films("Producteur"),
    }


def executer_outil(choix):
    """② Python va chercher les vraies données (MongoDB ou Neo4j)."""
    if choix.outil == "stats_genres":
        return classement_genres(choix.critere)
    if choix.outil == "stats_annees":
        return stats_annees()
    if choix.outil == "top_realisateurs":
        return stats_realisateurs()
    if choix.outil == "recherche_histoire":
        return recherche(choix.parametre)
    if choix.outil == "films_similaires":
        titre = trouver_titre(choix.parametre)
        if titre is None:
            return {"erreur": f"Le film « {choix.parametre} » est introuvable dans la base."}
        return {"film_de_reference": titre, "films_similaires": similaires(titre)}
    if choix.outil == "filmographie":                    # Neo4j
        try:
            return resumer_filmographie(filmographie(choix.parametre))
        except HTTPException as e:
            return {"erreur": e.detail}
    if choix.outil == "collaborations":                  # Neo4j
        try:
            return collaborations(choix.parametre, choix.parametre_2)
        except HTTPException as e:
            return {"erreur": e.detail}
    return None                                          # hors_sujet


def preparer(donnees):
    """Montants en millions de $ et nombres arrondis, pour que le modèle n'ait rien à calculer."""
    if isinstance(donnees, list):
        return [preparer(d) for d in donnees]
    if isinstance(donnees, dict):
        propre = {}
        for cle, valeur in donnees.items():
            if isinstance(valeur, (int, float)) and ("budget" in cle or "recettes" in cle) \
                    and not cle.endswith("_M$"):
                propre[f"{cle}_M$"] = round(valeur / 1e6, 1)
            elif isinstance(valeur, float):
                propre[cle] = round(valeur, 2)
            else:
                propre[cle] = preparer(valeur)
        return propre
    return donnees


def rediger(question, donnees):
    """③ Le modèle rédige la réponse à partir des données uniquement (RAG)."""
    message = f"Question : {question}\n\nDonnées :\n{json.dumps(preparer(donnees), ensure_ascii=False)}"
    reponse = ollama.chat(
        model=MODELE_SLM,
        messages=[{"role": "system", "content": CONSIGNES_REDACTION},
                  {"role": "user", "content": message}],
        options={"temperature": 0},
    )
    return reponse["message"]["content"]


class Question(BaseModel):
    question: str


@app.post("/assistant")
def assistant(q: Question):
    """Répond à une question en français à partir des données du projet."""
    choix = choisir_outil(q.question)
    donnees = executer_outil(choix)
    if donnees is None:
        reponse = ("Je suis un assistant spécialisé dans l'analyse du marché du cinéma. "
                   "Je peux répondre sur les genres, l'évolution par année, les réalisateurs, "
                   "la filmographie d'une personne, les collaborations, ou trouver des films similaires.")
    else:
        reponse = rediger(q.question, donnees)
    return {"question": q.question, "outil": choix.outil, "critere": choix.critere,
            "donnees": donnees, "reponse": reponse}