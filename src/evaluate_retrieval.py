"""Partie 2 : mesurer la qualité de la recherche et comparer deux modèles.

    python src/evaluate_retrieval.py                       (compare les deux modèles)
    python src/evaluate_retrieval.py --models BAAI/bge-m3  (un seul modèle)

Déroulement :
    1. lire les questions de test
    2. chercher le rang du bon passage pour chaque question
    3. comparer les scores des questions du corpus et des questions hors sujet
    4. afficher le bilan
"""
import argparse
import csv

from vector_store import DATA_DIR, DEFAULT_K, DEFAULT_MODEL, build_index, load_chunks, search

# ============================================================
# RÉGLAGES
# ============================================================

QUESTIONS_FILE = DATA_DIR / "corpus" / "questions_test.csv"
MODELS = [DEFAULT_MODEL, "intfloat/multilingual-e5-small"]
EVAL_COLLECTION = "evaluation"    # collection à part : la vraie base n'est pas touchée

# Passage(s) contenant la réponse, repérés à la main en lisant le corpus.
# Q13 en a deux, car deux documents donnent la même information.
# Q14 est absente : elle est hors sujet.
EXPECTED_PASSAGES = {
    "Q01": ["DOC-002-002"],
    "Q02": ["DOC-001-003"],
    "Q03": ["DOC-004-002"],
    "Q04": ["DOC-004-001"],
    "Q05": ["DOC-005-003"],
    "Q06": ["DOC-005-004"],
    "Q07": ["DOC-006-001"],
    "Q08": ["DOC-010-001"],
    "Q09": ["DOC-004-004"],
    "Q10": ["DOC-007-002"],
    "Q11": ["DOC-009-001"],
    "Q12": ["DOC-003-003"],
    "Q13": ["DOC-003-002", "DOC-001-004"],
    "Q15": ["DOC-004-002"],
}

# Questions sans réponse dans le corpus, ajoutées à Q14.
# Les premières ressemblent à de vraies questions d'étudiants : ce sont les plus difficiles.
OFF_TOPIC_QUESTIONS = [
    "Quel est le prix de l'abonnement au parking du campus ?",
    "Comment demander un visa étudiant ?",
    "Y a-t-il une crèche pour les enfants des étudiants ?",
    "Quand a lieu la cérémonie de remise des diplômes ?",
    "Combien d'années dure un doctorat ?",
    "Quel est le salaire d'un professeur ?",
    "Quelle est la capitale de l'Australie ?",
    "Comment préparer un couscous ?",
    "Qui a gagné la dernière Coupe du monde de football ?",
    "Quel temps fera-t-il demain ?",
]


# ============================================================
# ÉTAPE 1 : LIRE LES QUESTIONS
# ============================================================

def load_questions(path=QUESTIONS_FILE) -> dict[str, str]:
    """Renvoie {identifiant: question}.

    Certaines lignes du fichier sont entourées de guillemets en trop et sont donc
    lues comme une seule colonne : on les relit une seconde fois.
    """
    questions = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines()[1:]:
        if not line.strip():
            continue
        row = next(csv.reader([line]))
        if len(row) == 1:
            row = next(csv.reader(row))
        questions[row[0]] = row[1]
    return questions


# ============================================================
# ÉTAPE 2 : TROUVER LE RANG DU BON PASSAGE
# ============================================================

def find_rank(results: list[dict], expected: list[str]) -> int:
    """Position (1 = premier) du premier passage attendu dans les résultats."""
    for rank, result in enumerate(results, start=1):
        if result["chunk_id"] in expected:
            return rank
    raise ValueError(f"Passage attendu absent de la base : {expected}. "
                     "Si le découpage a changé, mettez EXPECTED_PASSAGES à jour.")


# ============================================================
# ÉTAPE 3 : COMPARER LES SCORES
# ============================================================

def describe_threshold(on_topic: list[float], off_topic: list[float]) -> str:
    """Dit si un score limite sépare les questions du corpus des questions hors sujet."""
    lowest, highest = min(on_topic), max(off_topic)
    text = (f"Score le plus bas (questions du corpus) : {lowest:.3f}\n"
            f"Score le plus haut (hors sujet)         : {highest:.3f}\n")
    if lowest > highest:
        return text + f"Seuil de refus possible : {(lowest + highest) / 2:.3f}"
    return text + "Les scores se chevauchent : un seuil seul ne suffit pas pour refuser."


# ============================================================
# ÉTAPE 4 : ÉVALUER UN MODÈLE ET AFFICHER LE BILAN
# ============================================================

def evaluate(model_name: str) -> None:
    chunks = load_chunks()
    questions = load_questions()
    build_index(chunks, model_name, collection_name=EVAL_COLLECTION)

    print(f"\n===== {model_name} =====")
    ranks, on_topic_scores = [], []
    for question_id, expected in EXPECTED_PASSAGES.items():
        # On demande tous les passages pour connaître le rang exact du bon.
        results = search(questions[question_id], k=len(chunks), collection_name=EVAL_COLLECTION)
        rank = find_rank(results, expected)
        ranks.append(rank)
        on_topic_scores.append(results[0]["score"])
        print(f"{question_id} : rang {rank:2d} | {questions[question_id]}")

    off_topic_scores = [
        search(question, k=1, collection_name=EVAL_COLLECTION)[0]["score"]
        for question in [questions["Q14"], *OFF_TOPIC_QUESTIONS]
    ]

    total = len(ranks)
    print(f"\nBon passage en 1re position : {sum(r == 1 for r in ranks)}/{total}")
    print(f"Bon passage dans les {DEFAULT_K} premiers : "
          f"{sum(r <= DEFAULT_K for r in ranks)}/{total}")
    print(f"Rang moyen : {sum(ranks) / total:.2f}")
    print(describe_threshold(on_topic_scores, off_topic_scores))


def main() -> None:
    parser = argparse.ArgumentParser(description="Évaluer la recherche de passages.")
    parser.add_argument("--models", nargs="+", default=MODELS)
    for model_name in parser.parse_args().models:
        evaluate(model_name)


if __name__ == "__main__":
    main()
