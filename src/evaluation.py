"""Partie 5 : chargement des questions et évaluation automatique (refus, citations)."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "corpus"


def load_questions(path: Path = CORPUS / "questions_test.csv") -> list[dict]:
    """Lit le CSV, dont les lignes sont entourées de guillemets et finissent par ';'."""
    lines = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip().rstrip(";")
        if line.startswith('"') and line.endswith('"'):
            line = line[1:-1].replace('""', '"')
        if line:
            lines.append(line)
    return list(csv.DictReader(lines))


def expected_file(doc_id: str) -> str:
    """'DOC-004' -> '04_bourses.md', d'après metadata.csv."""
    with open(CORPUS / "metadata.csv", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["document_id"] == doc_id:
                return Path(row["fichier"]).name
    return ""


def evaluate(question: dict, result: dict) -> dict:
    off_topic = question["type"] == "hors_sujet"
    expected = expected_file(question["source_attendue"])
    cited = sorted({s["filename"] for s in result["sources"]})
    return {
        "refus_correct": "oui" if result["refused"] == off_topic else "non",
        "source_attendue": expected,
        "sources_citees": ", ".join(cited),
        # vide pour une question hors sujet : aucune source n'est attendue
        "citation_correcte": "" if not expected else ("oui" if expected in cited else "non"),
    }
