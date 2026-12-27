import sys
import unicodedata
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from prepare_corpus import (
    CorpusError, clean_markdown, load_documents, load_jsonl, load_metadata, main,
    prepare_corpus, save_jsonl, split_sections, split_text,
)

HEADER = "identifiant;titre;type;date de publication;version;URL;nom du fichier\n"


def row(doc_id, filename, title="Inscriptions"):
    return f"{doc_id};{title};règlement;2026-09-01;1.0;https://univ-x.example/{doc_id};{filename}\n"


def make_corpus(root, files, rows):
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    (root / "metadata.csv").write_text(HEADER + "".join(rows), encoding="utf-8-sig")
    return root


@pytest.fixture
def corpus(tmp_path):
    text = (
        "# Inscriptions\n\n## Inscription administrative\n\n"
        "L'inscription doit être effectuée **avant le 15 septembre**.\n\n"
        "## Dérogation\n\nUne demande peut être déposée jusqu'au 30 septembre.\n"
    )
    return make_corpus(tmp_path, {"02_inscriptions.md": text},
                       [row("DOC02", "02_inscriptions.md")])


def test_chunks_carry_all_metadata(corpus):
    chunk = prepare_corpus(corpus)[0]
    expected = {
        "doc_id": "DOC02", "title": "Inscriptions", "doc_type": "règlement",
        "date": "2026-09-01", "version": "1.0", "url": "https://univ-x.example/DOC02",
        "filename": "02_inscriptions.md", "chunk_id": "DOC02-000", "chunk_index": 0,
        "section": "Inscriptions > Inscription administrative",
    }
    assert chunk.metadata == expected
    assert "**" not in chunk.text
    assert chunk.embedding_text.startswith("Inscriptions | ")


def test_sections_are_not_mixed(corpus):
    chunks = prepare_corpus(corpus)
    assert [c.chunk_id for c in chunks] == ["DOC02-000", "DOC02-001"]
    assert "30 septembre" not in chunks[0].text


def test_comma_separated_english_headers(tmp_path):
    path = tmp_path / "metadata.csv"
    path.write_text("id,title,type,date,version,url,filename\n"
                    'D1,"Stages, PFE",guide,2026-01-01,2,u,06_stages.md\n', encoding="utf-8")
    assert load_metadata(path)["06_stages.md"]["title"] == "Stages, PFE"


def test_missing_column(tmp_path):
    path = tmp_path / "metadata.csv"
    path.write_text("id,titre\n1,a\n", encoding="utf-8")
    with pytest.raises(CorpusError, match="missing columns"):
        load_metadata(path)


def test_accented_file_name_in_other_unicode_form(tmp_path):
    name = "07_bibliothèque.md"
    make_corpus(tmp_path, {unicodedata.normalize("NFD", name): "Ouverte."},
                [row("D7", unicodedata.normalize("NFC", name))])
    assert len(load_documents(tmp_path)) == 1


def test_folder_of_notes_shares_one_row(tmp_path):
    make_corpus(tmp_path, {"10_notes de service/a.md": "Note A.",
                           "10_notes de service/b.md": "Note B."},
                [row("D10", "10_notes de service")])
    chunks = prepare_corpus(tmp_path)
    assert [c.chunk_id for c in chunks] == ["D10-000", "D10-001"]
    assert chunks[1].metadata["filename"] == "10_notes de service/b.md"


def test_file_without_extension(tmp_path):
    make_corpus(tmp_path, {"10_notes de service": "Note."},
                [row("D10", "10_notes de service")])
    assert len(load_documents(tmp_path)) == 1


def test_questions_file_is_ignored(corpus):
    (corpus / "questions_test.csv").write_text("q\n", encoding="utf-8")
    assert len(load_documents(corpus)) == 1


def test_file_without_metadata_fails(corpus):
    (corpus / "extra.md").write_text("x", encoding="utf-8")
    with pytest.raises(CorpusError, match="extra.md"):
        load_documents(corpus)


def test_metadata_row_without_file_fails(tmp_path):
    make_corpus(tmp_path, {}, [row("D1", "absent.md")])
    with pytest.raises(CorpusError, match="absent.md"):
        load_documents(tmp_path)


def test_clean_markdown():
    text = "<!-- x -->\n*Important* : voir [le portail](http://p) 2 * 3, mon_fichier_test"
    assert clean_markdown(text) == "Important : voir le portail (http://p) 2 * 3, mon_fichier_test"


def test_hash_in_code_block_is_not_a_heading():
    sections = split_sections("# A\n```\n# commentaire\n```")
    assert len(sections) == 1 and sections[0][0] == "A"


@pytest.mark.parametrize("text", [
    "Une phrase assez courte. " * 100,
    "mot " * 500,
    "x" * 1000,
    "\n".join(f"- élément numéro {i}" for i in range(100)),
])
def test_passages_respect_max_size(text):
    passages = split_text(text, max_chars=200, overlap=50)
    assert len(passages) > 1
    assert all(0 < len(p) <= 200 for p in passages)


def test_nothing_is_lost_and_passages_overlap():
    text = " ".join(f"Phrase numéro {i}." for i in range(60))
    passages = split_text(text, max_chars=200, overlap=50)
    assert all(f"numéro {i}." in " ".join(passages) for i in range(60))
    assert passages[0].split(". ")[-1].rstrip(".") in passages[1]


def test_long_table_repeats_header():
    table = "| Bourse | Montant |\n|---|---|\n" + "\n".join(f"| B{i} | {i} |" for i in range(50))
    passages = split_text(table, max_chars=120, overlap=0)
    assert len(passages) > 1
    assert all(p.startswith("| Bourse | Montant |\n|---|---|") for p in passages)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        split_text("abc", max_chars=10, overlap=10)


def test_jsonl_round_trip(corpus, tmp_path):
    chunks = prepare_corpus(corpus)
    save_jsonl(chunks, tmp_path / "out.jsonl")
    assert load_jsonl(tmp_path / "out.jsonl") == chunks


def test_command_line(corpus, tmp_path, capsys):
    main([str(corpus), "-o", str(tmp_path / "c.jsonl")])
    assert "2 passages" in capsys.readouterr().out


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
def test_file_encodings(tmp_path, encoding):
    make_corpus(tmp_path, {"a.md": ""}, [row("D1", "a.md")])
    (tmp_path / "a.md").write_bytes("# Vie étudiante\r\n\r\n## Santé\r\n\r\nGratuit.".encode(encoding))
    chunk = prepare_corpus(tmp_path)[0]
    assert chunk.text == "Gratuit."
    assert chunk.metadata["section"] == "Vie étudiante > Santé"


def test_broken_encoding_is_reported(tmp_path):
    make_corpus(tmp_path, {"a.md": ""}, [row("D1", "a.md")])
    (tmp_path / "a.md").write_bytes("Texte".encode("utf-16-le"))
    with pytest.raises(CorpusError, match="a.md"):
        load_documents(tmp_path)