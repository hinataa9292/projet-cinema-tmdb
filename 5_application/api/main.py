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