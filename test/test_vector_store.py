"""Tests de la partie 2. Un faux modèle remplace le vrai : rien n'est téléchargé."""
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import evaluate_retrieval
import vector_store
from prepare_corpus import Chunk
from vector_store import build_index, load_chunks, search


# ============================================================
# OUTILS DE TEST
# ============================================================

class FakeModel:
    """Compte les mots : deux textes avec les mêmes mots ont des vecteurs proches."""

    def __init__(self):
        self.seen = []

    def encode(self, texts):
        self.seen += texts
        vectors = np.zeros((len(texts), 512))
        for i, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                vectors[i, zlib.crc32(word.encode()) % 512] += 1
        return vectors


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(vector_store, "load_model", lambda name: model)
    return model


def make_chunk(chunk_id, text):
    return Chunk(chunk_id, text, f"Titre | Section\n{text}",
                 {"filename": "a.md", "section": "Section", "chunk_id": chunk_id})


LIVRES = make_chunk("D1-000", "Emprunter trois livres maximum.")
STAGE = make_chunk("D2-000", "Le stage dure douze semaines.")


# ============================================================
# ÉTAPE 1 : CHARGEMENT
# ============================================================

def test_only_version_lines_are_removed():
    chunks = load_chunks()
    assert len(chunks) == 39
    assert not any(c.text.startswith("Version") for c in chunks)


def test_missing_chunks_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="prepare_corpus.py"):
        load_chunks(tmp_path / "absent.jsonl")


# ============================================================
# ÉTAPES 2 À 4 : VECTEURS, BASE, RECHERCHE
# ============================================================

def test_search_returns_best_passage_with_its_source(tmp_path):
    assert build_index([LIVRES, STAGE], db_dir=tmp_path) == 2
    results = search("emprunter des livres", db_dir=tmp_path)
    assert [r["chunk_id"] for r in results] == ["D1-000", "D2-000"]
    assert results[0]["text"] == LIVRES.text
    assert results[0]["metadata"] == LIVRES.metadata
    assert results[0]["score"] > results[1]["score"]


def test_same_text_scores_one(tmp_path):
    build_index([LIVRES, STAGE], db_dir=tmp_path)
    assert search(LIVRES.embedding_text, k=1, db_dir=tmp_path)[0]["score"] == pytest.approx(1)


def test_k_limits_results(tmp_path):
    build_index([LIVRES, STAGE], db_dir=tmp_path)
    assert len(search("stage", k=1, db_dir=tmp_path)) == 1


def test_rebuild_removes_old_passages(tmp_path):
    build_index([LIVRES, STAGE], db_dir=tmp_path)
    assert build_index([STAGE], db_dir=tmp_path) == 1


def test_model_failure_keeps_old_index(tmp_path, monkeypatch):
    build_index([LIVRES], db_dir=tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(vector_store, "embed_passages", lambda *args: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            build_index([STAGE], db_dir=tmp_path)
    assert search("livres", db_dir=tmp_path)[0]["chunk_id"] == "D1-000"


def test_e5_prefixes(tmp_path, fake_model):
    build_index([STAGE], "intfloat/multilingual-e5-small", db_dir=tmp_path)
    search("stage", db_dir=tmp_path)
    assert fake_model.seen == [f"passage: {STAGE.embedding_text}", "query: stage"]


def test_errors_are_clear(tmp_path):
    with pytest.raises(RuntimeError, match="vector_store.py build"):
        search("stage", db_dir=tmp_path)
    with pytest.raises(ValueError, match="vide"):
        search("   ", db_dir=tmp_path)
    with pytest.raises(ValueError, match="Aucun passage"):
        build_index([], db_dir=tmp_path)


# ============================================================
# ÉVALUATION
# ============================================================

def test_all_questions_are_read():
    questions = evaluate_retrieval.load_questions()
    assert list(questions) == [f"Q{i:02d}" for i in range(1, 16)]
    assert questions["Q01"] == "Puis-je m'inscrire après le 15 septembre ?"
    assert questions["Q02"].startswith("Quelle est la part")


def test_expected_passages_exist():
    ids = {c.chunk_id for c in load_chunks()}
    expected = {i for group in evaluate_retrieval.EXPECTED_PASSAGES.values() for i in group}
    assert expected <= ids


def test_threshold_message():
    describe = evaluate_retrieval.describe_threshold
    assert "0.600" in describe([0.7, 0.9], [0.5, 0.2])
    assert "chevauchent" in describe([0.4, 0.9], [0.5])
