"""Partie 2 du mini-projet RAG : embeddings et base vectorielle.

Entrée : data/chunks.jsonl (les passages préparés par la partie 1)
Sortie : data/chroma/      (la base) et search() (la recherche, pour la partie 3)

Déroulement :
    1. charger les passages
    2. transformer les textes en vecteurs (embeddings)
    3. ranger passages + vecteurs dans la base Chroma
    4. chercher les passages les plus proches d'une question

En ligne de commande :
    python src/vector_store.py build
    python src/vector_store.py search "Combien de livres puis-je emprunter ?"

Depuis un autre script de src/ :
    from vector_store import search
    passages = search("Combien de livres puis-je emprunter ?", k=4)
"""
import argparse
import os
import re
from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.config import Settings
from chromadb.errors import NotFoundError

from prepare_corpus import Chunk, load_jsonl

# ============================================================
# RÉGLAGES
# ============================================================

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CHUNKS_FILE = DATA_DIR / "chunks.jsonl"
DB_DIR = DATA_DIR / "chroma"

COLLECTION_NAME = "corpus_x"      # une collection Chroma = une table de passages
DEFAULT_MODEL = "BAAI/bge-m3"
DEFAULT_K = 4                     # nombre de passages renvoyés par défaut

# Certains modèles veulent un mot devant chaque texte : (question, passage).
# BGE-M3 n'en a pas besoin, il n'est donc pas dans cette liste.
PREFIXES = {"intfloat/multilingual-e5-small": ("query: ", "passage: ")}


# ============================================================
# ÉTAPE 1 : CHARGER LES PASSAGES
# ============================================================

def is_useful(chunk: Chunk) -> bool:
    """Faux pour les passages qui disent seulement « Version 2.1 — 1er septembre 2026 »."""
    return re.fullmatch(r"Version \d+(\.\d+)* — \d+(er)? \w+ \d{4}", chunk.text.strip()) is None


def load_chunks(path: str | Path = CHUNKS_FILE) -> list[Chunk]:
    """Lit les passages de la partie 1 et retire ceux qui n'apportent rien."""
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"{path} est introuvable. Lancez d'abord : python src/prepare_corpus.py")
    return [chunk for chunk in load_jsonl(path) if is_useful(chunk)]


# ============================================================
# ÉTAPE 2 : TRANSFORMER LES TEXTES EN VECTEURS
# ============================================================

@lru_cache(maxsize=1)
def load_model(model_name: str):
    """Charge le modèle (téléchargé la première fois, puis gardé en mémoire)."""
    # Sans ce réglage, BGE-M3 est téléchargé deux fois (2 x 2,3 Go, dans deux formats).
    os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"
    # Import placé ici car il est lent : on ne le paie que si on en a besoin.
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


def embed_passages(texts: list[str], model_name: str) -> list[list[float]]:
    """Un vecteur par passage."""
    prefix = PREFIXES.get(model_name, ("", ""))[1]
    return load_model(model_name).encode([prefix + text for text in texts]).tolist()


def embed_question(question: str, model_name: str) -> list[float]:
    """Le vecteur d'une question."""
    prefix = PREFIXES.get(model_name, ("", ""))[0]
    return load_model(model_name).encode([prefix + question]).tolist()[0]


# ============================================================
# ÉTAPE 3 : CRÉER LA BASE
# ============================================================

def connect(db_dir: str | Path = DB_DIR):
    """Ouvre la base Chroma, enregistrée dans un dossier du disque."""
    return chromadb.PersistentClient(str(db_dir), Settings(anonymized_telemetry=False))


def build_index(chunks: list[Chunk], model_name: str = DEFAULT_MODEL,
                db_dir: str | Path = DB_DIR, collection_name: str = COLLECTION_NAME) -> int:
    """Range les passages dans la base et renvoie leur nombre.

    La collection est refaite entièrement : aucun ancien passage ne peut y rester.
    """
    if not chunks:
        raise ValueError("Aucun passage à indexer.")

    # Les vecteurs sont calculés avant de supprimer l'ancienne collection :
    # si le modèle échoue, elle reste intacte.
    vectors = embed_passages([c.embedding_text for c in chunks], model_name)

    client = connect(db_dir)
    try:
        client.delete_collection(collection_name)
    except NotFoundError:
        pass  # première création : rien à supprimer

    collection = client.create_collection(
        collection_name,
        configuration={"hnsw": {"space": "cosine"}},  # comparer les sens (angles)
        metadata={"model": model_name},               # relu par search()
        embedding_function=None,                      # on fournit nos propres vecteurs
    )
    collection.add(
        ids=[c.chunk_id for c in chunks],
        embeddings=vectors,
        documents=[c.text for c in chunks],
        metadatas=[c.metadata for c in chunks],
    )
    return collection.count()


# ============================================================
# ÉTAPE 4 : CHERCHER
# ============================================================

def search(question: str, k: int = DEFAULT_K, db_dir: str | Path = DB_DIR,
           collection_name: str = COLLECTION_NAME) -> list[dict]:
    """Renvoie les k passages les plus proches de la question, du meilleur au moins bon.

    Chaque résultat contient : chunk_id, text, score, metadata.
    Plus le score est proche de 1, plus le sens est proche. Il y a toujours des
    résultats, même hors sujet : c'est à la partie 4 de refuser si le score est faible.
    """
    if not question.strip():
        raise ValueError("La question est vide.")

    try:
        collection = connect(db_dir).get_collection(collection_name, embedding_function=None)
    except NotFoundError:
        raise RuntimeError(
            "La base n'existe pas encore. Lancez d'abord : python src/vector_store.py build"
        ) from None

    # La question doit passer par le même modèle que les passages.
    vector = embed_question(question, collection.metadata["model"])
    found = collection.query(query_embeddings=[vector], n_results=k)

    return [
        {"chunk_id": chunk_id, "text": text, "score": 1 - distance, "metadata": metadata}
        for chunk_id, text, distance, metadata in zip(
            found["ids"][0], found["documents"][0],
            found["distances"][0], found["metadatas"][0])
    ]


# ============================================================
# LIGNE DE COMMANDE
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Créer ou interroger la base vectorielle.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="créer la base")
    search_parser = commands.add_parser("search", help="poser une question")
    search_parser.add_argument("question")
    search_parser.add_argument("-k", type=int, default=DEFAULT_K, help="nombre de passages")
    args = parser.parse_args()

    if args.command == "build":
        count = build_index(load_chunks())
        print(f"{count} passages rangés dans {DB_DIR}")
    else:
        for rank, result in enumerate(search(args.question, args.k), start=1):
            metadata = result["metadata"]
            print(f"\n{rank}. score {result['score']:.2f} | {metadata['filename']}")
            print(f"   section : {metadata['section']}")
            print(f"   {result['text']}")


if __name__ == "__main__":
    main()
