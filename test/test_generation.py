"""Tests de la partie 4, avec une fausse recherche et un faux LLM."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import generation  # noqa: E402
import rag_pipeline  # noqa: E402

PASSAGE = {
    "source_id": 1, "chunk_id": "c1", "score": 0.7,
    "text": "La connexion est limitée à trois appareils par étudiant.",
    "metadata": {"filename": "documents/05_acces_numerique.md", "section": "Accès > Wi-Fi",
                 "title": "Accès", "version": "2.0", "date": "2026-08-20", "url": "u"},
}


@pytest.fixture(autouse=True)
def fake_search(monkeypatch):
    monkeypatch.setattr(rag_pipeline, "retrieve", lambda question, k=5: [PASSAGE])


def fake_llm(*answers):
    replies = iter(answers)
    return lambda system, user: next(replies)


def ask(*answers):
    return generation.generate_answer("Combien d'appareils ?", fake_llm(*answers))


def test_citation_gives_source():
    result = ask("3 appareils [1].")
    assert not result["refused"]
    assert result["sources"][0]["filename"] == "05_acces_numerique.md"
    assert result["sources"][0]["section"] == "Wi-Fi"
    assert result["warnings"] == []


def test_llm_refusal_has_no_source():
    result = ask(generation.REFUSAL)
    assert result["refused"] and result["sources"] == []


def test_no_passage_refuses_without_llm(monkeypatch):
    monkeypatch.setattr(rag_pipeline, "retrieve", lambda question, k=5: [])
    assert ask()["refused"]


def test_missing_citation_is_retried():
    assert not ask("3 appareils.", "3 appareils [1].")["refused"]


@pytest.mark.parametrize("bad", ["3 appareils.", "3 appareils [7]."])
def test_bad_citation_twice_refuses(bad):
    assert ask(bad, bad)["refused"]


def test_invented_number_is_reported():
    assert "5" in ask("5 appareils [1].")["warnings"][0]


def test_cited_numbers():
    assert generation.cited_numbers("A [2]. B [1, 2][3]") == [2, 1, 3]


def test_spaced_thousands():
    assert generation.extract_numbers("15 000 dinars") == {"15000"}