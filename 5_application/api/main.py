import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pymongo import MongoClient
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import difflib
import json
from typing import Literal
import ollama



load_dotenv()                                            # lit le fichier .env
db = MongoClient(os.getenv("MONGO_URI"))["cinema"]       # connexion à MongoDB Atlas

app = FastAPI(
    title="API Cinéma",
    description="Outil d'aide à la décision pour un producteur de cinéma",
)


@app.get("/")
def accueil():
    """Vérifie que l'API fonctionne."""
    return {"message": "L'API Cinéma fonctionne"}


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


# ---------- Films similaires (recherche vectorielle) ----------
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
            "limit": nombre + 1
        }},
        {"$match": {"_id": {"$ne": film["_id"]}}},
        {"$project": {"_id": 0, "titre": 1, "annee": 1, "genres": 1, "note_moyenne": 1,
                      "score": {"$meta": "vectorSearchScore"}}}
    ]
    return list(db["films"].aggregate(pipeline))



# ---------- Liste des titres (pour le menu déroulant du front) ----------
@app.get("/titres")
def titres():
    """Renvoie la liste triée des titres des films qui ont un vecteur."""
    return sorted(db["films"].distinct("titre", {"vecteur": {"$exists": True}}))



# ---------- Recherche libre par description ----------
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
            "queryVector": vecteur,       # le vecteur de la phrase tapée
            "numCandidates": 200,
            "limit": nombre
        }},
        {"$project": {"_id": 0, "titre": 1, "annee": 1, "genres": 1, "note_moyenne": 1,
                      "score": {"$meta": "vectorSearchScore"}}}
    ]
    return list(db["films"].aggregate(pipeline))


# =====================================================================
# ASSISTANT : un SLM (Qwen 2.5 3B via Ollama) branché sur les données
# ① le modèle choisit un outil  ② Python l'exécute  ③ le modèle rédige
# =====================================================================
MODELE_SLM = "qwen2.5:3b"


class Choix(BaseModel):
    """Forme imposée de la réponse du routeur."""
    outil: Literal["stats_genres", "stats_annees", "top_realisateurs",
                   "recherche_histoire", "films_similaires", "hors_sujet"]
    critere: Literal["recettes", "rentabilite", "note", "nombre_films", "budget", "aucun"]
    parametre: str


CONSIGNES_ROUTEUR = """Tu es le routeur d'un assistant pour un producteur de cinéma.
Ta seule tâche : choisir L'OUTIL et le CRITÈRE qui permettent de répondre. Tu ne réponds pas à la question.

Outils :
- stats_genres : comparer les GENRES de films.
  Exemples : "Quel genre rapporte le plus ?", "Quel genre est le mieux noté ?", "Quel genre est le plus rentable ?"
- stats_annees : évolution du cinéma au fil des ANNÉES.
  Exemple : "Les films sont-ils plus rentables qu'il y a 10 ans ?"
- top_realisateurs : uniquement si la question parle de RÉALISATEURS.
  Exemple : "Quels réalisateurs ont les meilleures notes ?"
- recherche_histoire : la question DÉCRIT une histoire sans citer de titre. parametre = la description.
  Exemple : "Un film sur un robot qui tombe amoureux"
- films_similaires : la question CITE le titre d'un film. parametre = uniquement le titre.
  Exemple : "Des films comme Inception" → parametre = "Inception"
- hors_sujet : la question ne concerne pas le cinéma.

Critères (uniquement pour stats_genres, sinon "aucun") :
- recettes : rapporte le plus d'argent, recettes, box-office
- rentabilite : le plus rentable, meilleur retour sur investissement
- note : meilleures notes, mieux noté, préféré du public
- nombre_films : le plus de films, le plus produit
- budget : budget le plus élevé, le plus cher

Règles importantes :
- la question parle de GENRE → stats_genres (même si elle parle de notes)
- la question parle de RÉALISATEUR → top_realisateurs
- un TITRE de film est cité → films_similaires
- une HISTOIRE est décrite sans titre → recherche_histoire
- parametre = "" sauf pour recherche_histoire et films_similaires
"""

CONSIGNES_REDACTION = """Tu es l'assistant d'un producteur de cinéma.
Tu réponds en français, en 2 à 4 phrases, de façon claire et professionnelle.

Règles strictes :
- Tu réponds DIRECTEMENT à la question.
- Les classements sont déjà triés du plus grand au plus petit : le PREMIER élément est le plus élevé.
- Tu utilises UNIQUEMENT les données fournies. Tu n'inventes aucun chiffre, aucun titre, aucun nom.
- Tu n'ajoutes aucune supposition ni commentaire sur ce qui n'est pas dans les données.

Unités :
- les champs qui finissent par _M$ sont en millions de dollars (ex : 281.6 → 281,6 M$) ;
- la rentabilite est un multiplicateur, pas un montant (ex : 4.25 → « rapporte 4,25 fois son budget ») ;
- les notes sont sur 10.

Contexte : les données proviennent de 6 015 films (source TMDB) sortis entre 2000 et 2025."""

COLONNES = {"recettes": "recettes_moyennes_M$", "rentabilite": "rentabilite",
            "note": "note_moyenne", "nombre_films": "nb_films", "budget": "budget_moyen_M$"}


def choisir_outil(question):
    """① Le modèle choisit l'outil, le critère et le paramètre."""
    reponse = ollama.chat(
        model=MODELE_SLM,
        messages=[{"role": "system", "content": CONSIGNES_ROUTEUR},
                  {"role": "user", "content": question}],
        format=Choix.model_json_schema(),
        options={"temperature": 0},
    )
    return Choix.model_validate_json(reponse["message"]["content"])


def classement_genres(critere):
    """Top 5 des genres pour un seul critère, trié du plus grand au plus petit."""
    if critere not in COLONNES:
        critere = "recettes"
    genres = pd.DataFrame(stats_genres())                    # appel direct de la fonction de la route
    genres["recettes_moyennes_M$"] = (genres["recettes_moyennes"] / 1e6).round(1)
    genres["budget_moyen_M$"] = (genres["budget_moyen"] / 1e6).round(1)
    genres["rentabilite"] = (genres["recettes_moyennes"] / genres["budget_moyen"]).round(2)
    genres["note_moyenne"] = genres["note_moyenne"].round(2)
    colonne = COLONNES[critere]
    top5 = genres.sort_values(colonne, ascending=False)[["genre", colonne, "nb_films"]].head(5)
    return {"critere": critere, "classement": top5.to_dict("records")}


def trouver_titre(texte):
    """Retrouve le titre exact d'un film à partir d'un titre approximatif."""
    liste = titres()                                          # appel direct de la route /titres
    candidats = [t for t in liste if texte.lower() in t.lower()]
    if candidats:
        return min(candidats, key=len)
    proches = difflib.get_close_matches(texte, liste, n=1, cutoff=0.6)
    return proches[0] if proches else None


def executer_outil(choix):
    """② Python va chercher les vraies données."""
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
    return None                                               # hors_sujet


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
                   "Je peux répondre sur les genres, l'évolution par année, les réalisateurs "
                   "ou trouver des films similaires.")
    else:
        reponse = rediger(q.question, donnees)
    return {"question": q.question, "outil": choix.outil, "critere": choix.critere,
            "donnees": donnees, "reponse": reponse}