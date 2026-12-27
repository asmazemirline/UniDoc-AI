# Assistant documentaire (mini-projet RAG)

## Structure

```text
├── data/
│   ├── corpus/          # metadata.csv et documents/*.md
│   └── chunks.jsonl     # généré par la partie 1
├── src/
│   └── prepare_corpus.py
├── test/
│   └── test_prepare_corpus.py
├── README.md
└── requirements.txt
```

## Installation

Python 3.10 ou plus. Depuis la racine du projet :

```bash
python -m venv venv
venv\Scripts\activate        # Linux/macOS : source venv/bin/activate
python -m pip install -r requirements.txt
```

## Partie 1 : préparation du corpus

```bash
python src/prepare_corpus.py
```

Lit `data/corpus` et écrit `data/chunks.jsonl`. Autres chemins et options :

```bash
python src/prepare_corpus.py chemin/corpus -o sortie.jsonl --max-chars 800 --overlap 120
```

## Tests

```bash
python -m pytest test -v
```

## Utilisation par la partie embeddings / indexation

Depuis un script placé dans `src/` :

```python
from prepare_corpus import prepare_corpus

chunks = prepare_corpus("data/corpus")          # chemin relatif à la racine
ids       = [c.chunk_id for c in chunks]
texts     = [c.embedding_text for c in chunks]  # texte à vectoriser
documents = [c.text for c in chunks]            # extrait à afficher
metadatas = [c.metadata for c in chunks]        # compatibles Chroma
```

Métadonnées : `doc_id`, `title`, `doc_type`, `date`, `version`, `url`, `filename`,
`section`, `chunk_index`, `chunk_id`.

## Choix de découpage

1. Découpage par titres Markdown : un passage ne mélange jamais deux sections.
2. Les sections longues sont découpées par paragraphes, lignes, phrases puis mots.
3. Chevauchement d'unités entières entre passages d'une même section.
4. L'en-tête des longs tableaux est répété dans chaque passage.
5. Le titre du document et la section sont ajoutés au texte vectorisé.

La taille est mesurée en caractères, pas en tokens.

## En cas d'erreur

Le programme s'arrête si un fichier n'a pas de ligne dans `metadata.csv`, ou
l'inverse. Les fichiers UTF-8 et UTF-16 (avec BOM) sont acceptés.