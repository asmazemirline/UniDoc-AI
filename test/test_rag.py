"""Passe les questions de questions_test.csv dans rag_pipeline, sans rien corriger.

    python test/run_questions.py                    (sans LLM)
    python test/run_questions.py --ollama mistral   (avec les réponses)

Les sorties sont aussi enregistrées dans data/resultats_questions.txt
"""
import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rag_pipeline import answer_question, ollama_llm  # noqa: E402

QUESTIONS = ROOT / "data" / "corpus" / "questions_test.csv"
OUTPUT = ROOT / "test" / "resultats_questions_test_rag.txt"


def load_questions() -> list[tuple[str, str]]:
    """(id, question) : les réponses attendues ne sont pas utilisées."""
    questions = []
    for line in QUESTIONS.read_text(encoding="utf-8-sig").splitlines()[1:]:
        if not line.strip():
            continue
        row = next(csv.reader([line]))
        if len(row) == 1:  # ligne entourée de guillemets en trop
            row = next(csv.reader(row))
        questions.append((row[0], row[1]))
    return questions


def main() -> None:
    parser = argparse.ArgumentParser(description="Exécuter toutes les questions.")
    parser.add_argument("--ollama", metavar="MODELE")
    args = parser.parse_args()
    llm = ollama_llm(args.ollama) if args.ollama else None

    with OUTPUT.open("w", encoding="utf-8") as file:
        def write(text: str) -> None:
            print(text)
            file.write(text + "\n")
            file.flush()

        for question_id, question in load_questions():
            write(f"\n===== {question_id} : {question}")
            start = time.perf_counter()
            try:
                result = answer_question(question, llm)
            except OSError as error:  # Ollama fermé ou trop lent
                write(f"ERREUR : {error}")
                continue
            for p in result["passages"]:
                write(f"[{p['source_id']}] score {p['score']:.2f} | "
                      f"{p['metadata']['filename']} | {p['metadata']['section']}\n"
                      f"    {p['text']}")
            write(f"RÉPONSE : {result['answer']}")
            write(f"Temps : {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()