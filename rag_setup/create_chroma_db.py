"""Build the ChromaDB vector store from data/calories.csv (run once).

    python rag_setup/create_chroma_db.py

Each CSV row becomes one text document + metadata. Chroma embeds it with its
default model (all-MiniLM-L6-v2, runs locally, no API cost) and stores it in
the `chroma/` folder at the repo root, in the collection `nutrition_db`.
"""
import re
from pathlib import Path

import chromadb
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data" / "calories.csv"
CHROMA_PATH = ROOT / "chroma"
COLLECTION = "nutrition_db"


def _number(value) -> float:
    """'89 cal' -> 89.0"""
    match = re.search(r"[\d.]+", str(value))
    return float(match.group()) if match else 0.0


def build(force: bool = False) -> int:
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    if force:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
    collection = client.get_or_create_collection(COLLECTION)
    if collection.count() > 0 and not force:
        return collection.count()

    df = pd.read_csv(CSV_PATH).dropna(subset=["FoodItem"])
    ids, docs, metas = [], [], []
    for i, row in df.reset_index(drop=True).iterrows():
        kcal = _number(row["Cals_per100grams"])
        ids.append(f"food-{i}")
        docs.append(
            f"{row['FoodItem']} ({row['FoodCategory']}): {kcal:g} kcal per 100 g"
        )
        metas.append(
            {
                "food": str(row["FoodItem"]),
                "category": str(row["FoodCategory"]),
                "kcal_per_100g": kcal,
            }
        )
    for start in range(0, len(ids), 500):
        collection.add(
            ids=ids[start : start + 500],
            documents=docs[start : start + 500],
            metadatas=metas[start : start + 500],
        )
    return collection.count()


if __name__ == "__main__":
    print(f"Indexed {build(force=True)} foods into '{COLLECTION}' at {CHROMA_PATH}")
