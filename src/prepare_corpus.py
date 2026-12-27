"""Part 1 of the RAG mini-project: load, clean, chunk and prepare the corpus.

Public API (for the embeddings / indexing part):

    from prepare_corpus import prepare_corpus
    chunks = prepare_corpus("data/corpus")
    texts     = [c.embedding_text for c in chunks]   # what to embed
    documents = [c.text for c in chunks]             # what to show / cite
    metadatas = [c.metadata for c in chunks]         # flat dicts (Chroma-ready)
    ids       = [c.chunk_id for c in chunks]

Command line:
    python src/prepare_corpus.py          (reads data/corpus, writes data/chunks.jsonl)

Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_MAX_CHARS = 800
DEFAULT_OVERLAP = 120
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Accepted column names in metadata.csv (compared without accents/case/punctuation).
COLUMN_ALIASES = {
    "doc_id": ("id", "identifiant", "docid", "documentid", "iddocument"),
    "title": ("titre", "title"),
    "doc_type": ("type", "typedocument", "typededocument", "doctype"),
    "date": ("date", "datepublication", "datedepublication", "publicationdate"),
    "version": ("version",),
    "url": ("url", "urlfictive", "lien", "sourceurl"),
    "filename": ("nomdufichier", "nomfichier", "fichier", "filename", "file"),
}
REQUIRED_FIELDS = ("doc_id", "title", "date", "version", "url", "filename")


class CorpusError(Exception):
    """Raised when the corpus or its metadata is inconsistent."""


@dataclass(frozen=True)
class Document:
    text: str
    metadata: dict


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str
    embedding_text: str
    metadata: dict


# ---------------------------------------------------------------- loading

def _normalize(name: str) -> str:
    """Make file names comparable (é can be stored in two Unicode forms)."""
    return unicodedata.normalize("NFC", name.strip().replace("\\", "/")).casefold()


def _column_key(header: str) -> str:
    decomposed = unicodedata.normalize("NFKD", header)
    return "".join(c for c in decomposed.casefold() if c.isalnum() and c.isascii())


def _read_text(path: Path) -> str:
    """Decode UTF-8, UTF-16 (with BOM, e.g. saved by Windows PowerShell) or cp1252."""
    data = path.read_bytes()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings = ("utf-16",)
    else:
        encodings = ("utf-8-sig", "cp1252")
    for encoding in encodings:
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if "\x00" not in text:
            return text
        break
    raise CorpusError(f"Unreadable encoding in {path.name}: save the file as UTF-8")


def load_metadata(csv_path: str | Path) -> dict[str, dict]:
    """Read metadata.csv (',' or ';' separated), indexed by normalized file name."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise CorpusError(f"Metadata file not found: {csv_path}")

    lines = _read_text(csv_path).splitlines()
    if not lines:
        raise CorpusError("metadata.csv is empty")
    delimiter = max(",;\t", key=lines[0].count)
    reader = csv.DictReader(lines, delimiter=delimiter)

    columns = {}
    for header in reader.fieldnames or []:
        for field, aliases in COLUMN_ALIASES.items():
            if _column_key(header) in aliases:
                columns[field] = header
    missing = [f for f in REQUIRED_FIELDS if f not in columns]
    if missing:
        raise CorpusError(f"metadata.csv is missing columns for: {', '.join(missing)}")

    table: dict[str, dict] = {}
    seen_ids: set[str] = set()
    for row in reader:
        record = {f: (row.get(h) or "").strip() for f, h in columns.items()}
        record.setdefault("doc_type", "")
        if not record["filename"] or not record["doc_id"]:
            raise CorpusError(f"Row without identifier or file name: {row}")
        key = _normalize(record["filename"]).rstrip("/")
        if key in table or record["doc_id"] in seen_ids:
            raise CorpusError(f"Duplicate entry in metadata.csv: {row}")
        table[key] = record
        seen_ids.add(record["doc_id"])
    return table


def clean_markdown(text: str) -> str:
    """Strip Markdown noise while keeping headings, lists and tables."""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.DOTALL)  # front matter
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)                # images
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text)     # links
    text = re.sub(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1", r"\2", text)    # bold
    text = re.sub(r"(?<![\w*])\*(?=[^\s*])([^*\n]+?)(?<=\S)\*(?![\w*])", r"\1", text)
    text = re.sub(r"[ \t]+$", "", text, flags=re.MULTILINE)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def load_documents(corpus_dir: str | Path, metadata_file: str = "metadata.csv") -> list[Document]:
    """Load every .md/.txt document of the corpus and attach its metadata.

    A metadata row may name a single file or a folder (e.g. "10_notes de service");
    in that case all the files of the folder share that row.
    """
    corpus_dir = Path(corpus_dir)
    if not corpus_dir.is_dir():
        raise CorpusError(f"Corpus folder not found: {corpus_dir}")
    table = load_metadata(corpus_dir / metadata_file)

    documents, used, orphans = [], set(), []
    for path in sorted(corpus_dir.rglob("*")):
        relative = path.relative_to(corpus_dir)
        if not path.is_file() or any(p.startswith(".") for p in relative.parts):
            continue
        if _normalize(path.name) in ("readme.md", _normalize(metadata_file)):
            continue

        # Try: relative path, file name, name without extension, parent folders.
        candidates = [relative.as_posix(), path.name, path.stem]
        candidates += [p.as_posix() for p in relative.parents if p.parts]
        key = next((_normalize(c) for c in candidates if _normalize(c) in table), None)

        if path.suffix.lower() not in (".md", ".markdown", ".txt", ""):
            continue
        if path.suffix == "" and key is None:
            continue
        if key is None:
            orphans.append(relative.as_posix())
            continue

        used.add(key)
        text = clean_markdown(_read_text(path))
        if not text:
            raise CorpusError(f"Empty document: {relative.as_posix()}")
        metadata = {**table[key], "filename": relative.as_posix()}
        documents.append(Document(text, metadata))

    unused = [r["filename"] for k, r in table.items() if k not in used]
    if orphans or unused:
        raise CorpusError(
            f"Corpus and metadata.csv do not match. Files without metadata: {orphans}. "
            f"Metadata rows without file: {unused}."
        )
    return documents


# ---------------------------------------------------------------- chunking

def split_sections(text: str) -> list[tuple[str, str]]:
    """Split on Markdown headings. Returns (section path, body) pairs."""
    sections: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    body: list[str] = []
    in_code = False

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:
            sections.append((" > ".join(t for _, t in stack), content))
        body.clear()

    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            in_code = not in_code
        heading = None if in_code else re.match(r"(#{1,6})\s+(.*?)[\s#]*$", line)
        if not heading:
            body.append(line)
            continue
        flush()
        level = len(heading.group(1))
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, heading.group(2)))
    flush()
    return sections


def _split_table(block: str, max_chars: int) -> list[str] | None:
    """Split a long table by rows, repeating its header in every piece."""
    rows = block.split("\n")
    if len(rows) < 3 or not all(r.lstrip().startswith("|") for r in rows):
        return None
    header = "\n".join(rows[:2])
    pieces, current = [], header
    for row in rows[2:]:
        if len(header) + 1 + len(row) > max_chars:
            return None  # one row is too big: fall back to plain splitting
        if len(current) + 1 + len(row) > max_chars:
            pieces.append(current)
            current = header
        current += "\n" + row
    pieces.append(current)
    return pieces


def _units(block: str, max_chars: int, level: int = 0) -> list[tuple[str, str]]:
    """Cut a block into (separator, piece) units no longer than max_chars.

    Tries lines first, then sentences, then words, then a hard cut.
    """
    if len(block) <= max_chars:
        return [("\n\n", block)]
    if level == 0:
        table = _split_table(block, max_chars)
        if table:
            return [("\n\n", piece) for piece in table]
    splitters = [(r"\n", "\n"), (r"(?<=[.!?;:])\s+", " "), (r"\s+", " ")]
    if level >= len(splitters):
        return [("", block[i:i + max_chars]) for i in range(0, len(block), max_chars)]
    pattern, joiner = splitters[level]
    units: list[tuple[str, str]] = []
    for part in re.split(pattern, block):
        if part:
            sub = _units(part, max_chars, level + 1)
            units.append((joiner, sub[0][1]))
            units.extend(sub[1:])
    return units


def _join(units: list[tuple[str, str]]) -> str:
    return "".join((sep if i else "") + piece for i, (sep, piece) in enumerate(units))


def split_text(text: str, max_chars: int = DEFAULT_MAX_CHARS,
               overlap: int = DEFAULT_OVERLAP) -> list[str]:
    """Pack paragraphs into passages of at most max_chars characters.

    Consecutive passages share whole units (up to `overlap` characters) when possible.
    """
    if max_chars <= 0 or not 0 <= overlap < max_chars:
        raise ValueError("Need max_chars > 0 and 0 <= overlap < max_chars")

    units = [u for block in re.split(r"\n\s*\n", text.strip()) if block
             for u in _units(block, max_chars)]
    passages: list[str] = []
    current: list[tuple[str, str]] = []
    for unit in units:
        if current and len(_join(current + [unit])) > max_chars:
            passages.append(_join(current))
            tail: list[tuple[str, str]] = []
            for previous in reversed(current):
                if len(_join([previous] + tail)) > overlap:
                    break
                tail.insert(0, previous)
            while tail and len(_join(tail + [unit])) > max_chars:
                tail.pop(0)
            current = tail
        current.append(unit)
    if current:
        passages.append(_join(current))
    return passages


def chunk_documents(documents: list[Document], max_chars: int = DEFAULT_MAX_CHARS,
                    overlap: int = DEFAULT_OVERLAP) -> list[Chunk]:
    """Turn documents into passages that carry their document's metadata."""
    chunks: list[Chunk] = []
    counters: dict[str, int] = {}
    for doc in documents:
        for section, body in split_sections(doc.text):
            for passage in split_text(body, max_chars, overlap):
                doc_id = doc.metadata["doc_id"]
                index = counters.get(doc_id, 0)
                counters[doc_id] = index + 1
                chunk_id = f"{doc_id}-{index:03d}"
                header = " | ".join(p for p in (doc.metadata["title"], section) if p)
                chunks.append(Chunk(
                    chunk_id=chunk_id,
                    text=passage,
                    embedding_text=f"{header}\n{passage}",
                    metadata={**doc.metadata, "section": section,
                              "chunk_index": index, "chunk_id": chunk_id},
                ))
    return chunks


# ---------------------------------------------------------------- pipeline

def prepare_corpus(corpus_dir: str | Path, max_chars: int = DEFAULT_MAX_CHARS,
                   overlap: int = DEFAULT_OVERLAP) -> list[Chunk]:
    return chunk_documents(load_documents(corpus_dir), max_chars, overlap)


def save_jsonl(chunks: list[Chunk], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path) -> list[Chunk]:
    with Path(path).open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare a corpus for embeddings.")
    parser.add_argument("corpus_dir", nargs="?", default=DATA_DIR / "corpus")
    parser.add_argument("-o", "--output", default=DATA_DIR / "chunks.jsonl")
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    args = parser.parse_args(argv)

    try:
        chunks = prepare_corpus(args.corpus_dir, args.max_chars, args.overlap)
    except (CorpusError, ValueError) as error:
        raise SystemExit(f"Error: {error}")
    save_jsonl(chunks, args.output)

    documents = {c.metadata["doc_id"] for c in chunks}
    longest = max((len(c.text) for c in chunks), default=0)
    print(f"{len(documents)} documents -> {len(chunks)} passages "
          f"(longest: {longest} characters) saved to {args.output}")


if __name__ == "__main__":
    main()