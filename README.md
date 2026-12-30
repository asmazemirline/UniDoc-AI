# Assistant documentaire (mini-projet RAG)

## Structure

```text
├── data/
│   ├── corpus/          # metadata.csv et documents/*.md
│   ├── chunks.jsonl     # généré par la partie 1
│   └── chroma/          # généré par la partie 2 (absent de git)
├── src/
│   ├── prepare_corpus.py       # partie 1
│   ├── vector_store.py         # partie 2 : base et recherche
│   └── evaluate_retrieval.py   # partie 2 : mesure de la qualité
├── test/
│   ├── test_prepare_corpus.py
│   └── test_vector_store.py
├── README.md
└── requirements.txt
```

## Installation

Python 3.10 ou plus. Depuis la racine du projet :

```bash
python -m venv venv
venv\Scripts\activate        # Linux/macOS : source venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

La ligne `torch` installe la version sans carte graphique, plus légère et suffisante ici.

## Partie 1 : préparation du corpus

```bash
python src/prepare_corpus.py
```

Lit `data/corpus` et écrit `data/chunks.jsonl`. Autres chemins et options :

```bash
python src/prepare_corpus.py chemin/corpus -o sortie.jsonl --max-chars 800 --overlap 120
```

## Partie 2 : embeddings et base vectorielle

```bash
python src/vector_store.py build
python src/vector_store.py search "Combien de livres puis-je emprunter ?"
```

`build` lit `data/chunks.jsonl` et crée la base dans `data/chroma`. À relancer si le
corpus change. Le premier lancement télécharge le modèle BGE-M3 (2,3 Go).

Pour la partie 3, depuis un script placé dans `src/` :

```python
from vector_store import search

for passage in search("Combien de livres puis-je emprunter ?", k=4):
    passage["text"]       # extrait à donner au LLM et à afficher
    passage["score"]      # plus il est proche de 1, plus le sens est proche
    passage["metadata"]   # filename, section, title, url...
```

`search` renvoie toujours des passages, même pour une question hors sujet : c'est à la
partie 4 de refuser quand le score est trop faible.

Mesurer la qualité et comparer BGE-M3 à multilingual-e5-small :

```bash
python src/evaluate_retrieval.py
```

Résultats sur les 14 questions du corpus et 11 questions hors sujet :

| Mesure | BGE-M3 | multilingual-e5-small |
|---|---|---|
| Bon passage en 1re position | 12/14 | 12/14 |
| Bon passage dans les 4 premiers | 14/14 | 14/14 |
| Rang moyen du bon passage | 1,36 | 1,36 |
| Meilleur score, au plus bas (corpus) | 0,615 | 0,862 |
| Meilleur score, au plus haut (hors sujet) | 0,543 | 0,844 |
| Écart entre les deux | 0,072 | 0,018 |

Les deux modèles trouvent aussi bien les passages. BGE-M3 est retenu car il sépare mieux
les questions hors sujet de cette évaluation.

Attention, un seuil de score ne suffit pas pour refuser : « Où manger à midi ? » trouve le bon
passage avec seulement 0,48, alors qu'une question hors sujet atteint 0,54. Conseil pour la
partie 4 : refuser d'office sous 0,45 environ (à tester avec plus de questions), et au-dessus,
demander au LLM de répondre « information non disponible » si les passages ne répondent pas.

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