import os
from dotenv import load_dotenv
from fastapi import FastAPI
from pymongo import MongoClient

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
