"""Partie 4 : génération des réponses, citations et refus.

    python src/generation.py "Ma question"
    python src/generation.py                 (mode interactif)

Pour la partie 5 (interface) :
    from generation import generate_answer
    from rag_pipeline import ollama_llm
    result = generate_answer(question, ollama_llm("mistral"))
    result["answer"]    # réponse, ou message de refus
    result["refused"]   # True si l'information n'est pas disponible
    result["sources"]   # passages cités : number, filename, section, title, excerpt...
    result["warnings"]  # points à vérifier
"""
import argparse
import re
from typing import Callable

from rag_pipeline import REFUSAL, answer_question, ollama_llm

DEFAULT_MODEL = "mistral"

EXTRA_RULES = """
Règles supplémentaires :
- Si le CONTEXTE répond même en partie à la question, réponds avec ce qu'il contient.
  Ne refuse que s'il n'a aucune information utile.
- Pour une question sur des documents, réponds en deux parties :
  "Documents à joindre" : seulement ceux que le CONTEXTE demande de fournir.
  "Conditions à remplir" : les critères (âge, note, revenu...). Ce ne sont pas des documents.
- N'ajoute pas d'information sur un cas que la question ne concerne pas."""

RETRY_NOTE = ("\n\nTa réponse précédente ne citait pas correctement ses passages. "
              "Réponds à nouveau en citant uniquement les numéros du CONTEXTE, "
              "sous la forme [1].")

DOCUMENT_NOTE = ("\n\nTa réponse précédente a inventé ces documents : {}. "
                 "Ils ne figurent pas dans le CONTEXTE. Réécris la réponse sans eux, "
                 "en présentant les conditions comme des conditions, avec les citations.")

CITATION = re.compile(r"\[\s*(\d+(?:\s*[,;]\s*\d+)*)\s*\]")

DOCUMENT = re.compile(
    r"\b(attestation|certificat|justificatif|relevé|contrat|copie|formulaire|lettre|carte)s?"
    r"\s+(?:de\s+la\s+|de\s+l['’]|de\s+|d['’]|du\s+|des\s+)(\w+)")

NUMBER_WORDS = {"deux": "2", "trois": "3", "quatre": "4", "cinq": "5", "six": "6",
                "sept": "7", "huit": "8", "neuf": "9", "dix": "10", "douze": "12",
                "quinze": "15", "vingt": "20", "trente": "30"}


def cited_numbers(answer: str) -> list[int]:
    """Numéros cités, sans doublon : "[1] puis [2, 1]" -> [1, 2]."""
    numbers = []
    for group in CITATION.findall(answer):
        for value in re.split(r"[,;]", group):
            if int(value) not in numbers:
                numbers.append(int(value))
    return numbers


def is_refusal(answer: str) -> bool:
    """Reconnaît le refus même si le LLM change un peu la forme."""
    return "information non disponible" in answer.casefold()


def extract_numbers(text: str) -> set[str]:
    """Les nombres d'un texte, écrits en chiffres ou en lettres."""
    text = CITATION.sub(" ", text.casefold())
    text = re.sub(r"(?m)^\s*\d+[.)]\s+", "", text)      # numéros de liste
    text = re.sub(r"(?<=\d)[\s\u00a0\u202f](?=\d{3}\b)", "", text)  # 15 000 -> 15000
    numbers = set(re.findall(r"\d+", text))
    words = re.findall(r"\w+", text)
    return numbers | {NUMBER_WORDS[w] for w in words if w in NUMBER_WORDS}


def unsupported_numbers(answer: str, question: str, passages: list[dict]) -> list[str]:
    """Nombres de la réponse absents de la question et des passages cités."""
    known = extract_numbers(question)
    for p in passages:
        known |= extract_numbers(f"{p['text']} {p['metadata']['section']}")
    return sorted(extract_numbers(answer) - known, key=int)


def document_names(text: str) -> set[tuple[str, str]]:
    """Ex. : "une attestation de moyenne" -> ("attestation", "moyenne")."""
    return {(kind, word.rstrip("s")) for kind, word in DOCUMENT.findall(text.casefold())}


def unsupported_documents(answer: str, passages: list[dict]) -> list[str]:
    """Documents nommés dans la réponse mais dans aucun passage fourni."""
    known = document_names(" ".join(p["text"] for p in passages))
    return sorted(f"{kind} de {word}" for kind, word in document_names(answer) - known)


def to_source(passage: dict) -> dict:
    m = passage["metadata"]
    return {"number": passage["source_id"],
            "filename": m["filename"].split("/")[-1],
            "section": m["section"].split(" > ")[-1],
            "title": m["title"],
            "version": m["version"],
            "date": m["date"],
            "url": m["url"],
            "excerpt": passage["text"]}


def refusal(question: str, reason: str) -> dict:
    return {"question": question, "answer": REFUSAL, "refused": True,
            "sources": [], "warnings": [reason]}


def generate_answer(question: str, llm: Callable[[str, str], str]) -> dict:
    """Réponse avec ses sources, ou refus."""
    def strict_llm(system: str, user: str) -> str:
        return llm(system + EXTRA_RULES, user)

    result = answer_question(question, llm=strict_llm)
    passages = {p["source_id"]: p for p in result["passages"]}
    if not passages:
        return refusal(question, "Aucun passage assez proche de la question.")

    def citations_ok(text: str) -> bool:
        numbers = cited_numbers(text)
        return bool(numbers) and all(n in passages for n in numbers)

    def ask_again(note: str) -> str:
        return strict_llm(result["system_prompt"], result["user_prompt"] + note).strip()

    answer = result["answer"].strip()
    if not is_refusal(answer) and not citations_ok(answer):
        answer = ask_again(RETRY_NOTE)

    invented = unsupported_documents(answer, list(passages.values()))
    if invented and not is_refusal(answer):
        retry = ask_again(DOCUMENT_NOTE.format(", ".join(invented)))
        if citations_ok(retry):
            answer = retry

    if is_refusal(answer):
        return refusal(question, "Les passages trouvés ne répondent pas à la question.")
    if not citations_ok(answer):
        return refusal(question, "Réponse rejetée : citations absentes ou inexistantes.")

    cited = [passages[n] for n in cited_numbers(answer)]
    warnings = []
    unknown = unsupported_numbers(answer, question, cited)
    if unknown:
        warnings.append("Nombres absents des passages cités : " + ", ".join(unknown))
    invented = unsupported_documents(answer, list(passages.values()))
    if invented:
        warnings.append("Documents à vérifier (absents des passages) : " + ", ".join(invented))
    return {"question": question, "answer": answer, "refused": False,
            "sources": [to_source(p) for p in cited], "warnings": warnings}


def format_result(result: dict) -> str:
    """Affichage texte : réponse, sources, extraits."""
    lines = ["", "RÉPONSE : " + result["answer"]]
    if result["sources"]:
        lines.append("\nSOURCES :")
        for s in result["sources"]:
            lines.append(f"[{s['number']}] {s['filename']}, section « {s['section']} » "
                         f"(version {s['version']}, {s['date']})")
            lines.append(f"    Extrait : {s['excerpt']}")
    lines += [f"\nNote : {w}" for w in result["warnings"]]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Réponses avec citations et refus.")
    parser.add_argument("question", nargs="?", help="sans question : mode interactif")
    parser.add_argument("--ollama", default=DEFAULT_MODEL, metavar="MODELE")
    args = parser.parse_args()
    llm = ollama_llm(args.ollama)

    def show(question: str) -> None:
        try:
            print(format_result(generate_answer(question, llm)))
        except OSError as error:
            print(f"Erreur avec Ollama (est-il démarré ?) : {error}")

    if args.question:
        return show(args.question)
    while question := input("\nQuestion (Entrée pour quitter) : ").strip():
        show(question)


if __name__ == "__main__":
    main()
