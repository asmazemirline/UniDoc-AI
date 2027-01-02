"""Partie 5 : interface. Lancement : streamlit run src/app.py"""
import re
import time

import pandas as pd
import streamlit as st

from evaluation import ROOT, evaluate, load_questions
from generation import DEFAULT_MODEL, generate_answer
from rag_pipeline import ollama_llm

BASELINE_PROMPT = "Tu es l'assistant de l'université X. Réponds en français, de façon concise."
NOTES = ["", "correct", "partiel", "faux"]

st.set_page_config(page_title="Université X, assistant étudiant", layout="centered")

st.markdown("""<style>
.stApp {background: #F4F4F5;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 900px; padding-top: 2rem;}
.hero {background: #E4E4E7; border-radius: 18px;
       padding: 34px 36px; margin-bottom: 1.5rem;}
.hero, .hero h1 {color: #27272A;}
.hero h1 {font-size: 2rem; padding: 0 0 6px 0;}
.hero p {margin: 0; font-size: 1.05rem;}
.hero .marque {font-size: .85rem; letter-spacing: 2px; opacity: .85; margin-bottom: 10px;}
div[data-testid="stButton"] button, div[data-testid="stExpander"],
div[data-testid="stForm"], div[data-testid="stChatMessage"] {background: #FFFFFF;}
div[data-testid="stButton"] button {border: 1px solid #D4D4D8; border-radius: 12px; color: #27272A;}
div[data-testid="stButton"] button:hover {border-color: #71717A; background: #E4E4E7;}
.st-key-themes button {height: 130px;}
.st-key-themes button * {white-space: normal !important; overflow: visible !important;
                         text-overflow: clip !important;}
.stBottom, .stBottom > div, div[data-testid="stBottomBlockContainer"] {background: #F4F4F5;}
div[data-testid="stChatInput"] > div {background: #FFFFFF;}
</style>
<div class="hero"><p class="marque">UNIVERSITÉ X</p>
<h1>Bienvenue sur votre assistant étudiant</h1>
</div>""", unsafe_allow_html=True)

model = DEFAULT_MODEL
llm = ollama_llm(model)
questions = load_questions()

THEMES = [
    (":material/how_to_reg:", "Inscriptions", "Puis-je m'inscrire après le 15 septembre ?"),
    (":material/edit_note:", "Examens", "Que se passe-t-il si je suis absent à un examen sans justificatif ?"),
    (":material/savings:", "Bourses", "Quels documents faut-il pour demander une bourse sociale ?"),
    (":material/wifi:", "Compte numérique", "Que faire si j'ai perdu l'accès à mon compte étudiant ?"),
    (":material/work:", "Stages", "Quelle est la durée minimale d'un stage de licence ?"),
    (":material/menu_book:", "Bibliothèque", "Puis-je emprunter 12 livres à la bibliothèque ?"),
]


def timed(function, *args):
    start = time.perf_counter()
    value = function(*args)
    return value, round(time.perf_counter() - start, 1)


def run_safely(function, *args):
    """Exécute un appel au modèle et affiche une erreur lisible."""
    try:
        with st.spinner("Recherche et rédaction (cela peut prendre quelques minutes)..."):
            return timed(function, *args)
    except OSError as error:
        st.error(f"Ollama ne répond pas. Vérifiez qu'il est démarré. Détail : {error}")
    except RuntimeError as error:
        st.error(str(error))
    return None


def show_rag(result: dict, seconds: float) -> None:
    with st.container(border=True):
        if result["refused"]:
            st.warning(result["answer"])
        else:
            st.markdown(result["answer"])
        st.caption(f"Temps de réponse : {seconds} s")
    if result["sources"]:
        st.markdown("**Sources utilisées**")
    for s in result["sources"]:
        with st.expander(f"[{s['number']}] {s['title']}, section « {s['section']} »"):
            st.caption(f"{s['filename']}, version {s['version']} du {s['date']}")
            st.text(s["excerpt"])
    for warning in result["warnings"]:
        st.caption(f"À vérifier : {warning}")


def question_input(key: str):
    """Renvoie la question envoyée, ou None."""
    with st.form(f"form_{key}"):
        question = st.selectbox(
            "Votre question", [q["question"] for q in questions], index=None,
            placeholder="Écrivez une question ou choisissez un exemple",
            accept_new_options=True, key=f"q_{key}")
        sent = st.form_submit_button("Envoyer", type="primary")
    if not sent:
        return None
    if not question or not question.strip():
        st.info("Écrivez ou choisissez une question.")
        return None
    return question.strip()


def student_page() -> None:
    history = st.session_state.setdefault("history", [])
    clicked = None
    zone = st.container()  # la conversation reste au-dessus du champ de saisie
    with zone:
        if not history:
            st.markdown("#### Que cherchez-vous ?")
            with st.container(key="themes"):
                columns = st.columns(3)
                for i, (icon, name, example) in enumerate(THEMES):
                    if columns[i % 3].button(f"**{name}**  \n{example}", icon=icon, use_container_width=True):
                        clicked = example
        for question, result, seconds in history:
            st.chat_message("user", avatar=":material/person:").write(question)
            with st.chat_message("assistant", avatar=":material/school:"):
                show_rag(result, seconds)
    question = st.chat_input("Écrivez votre question ici") or clicked
    if question:
        with zone:
            st.chat_message("user", avatar=":material/person:").write(question)
            if output := run_safely(generate_answer, question, llm):
                history.append((question, *output))
                st.rerun()
    if history and st.button("Nouvelle conversation", icon=":material/refresh:"):
        history.clear()
        st.rerun()


tab_chat, tab_compare, tab_eval = st.tabs(["Assistant", "Comparaison", "Évaluation"])

with tab_chat:
    student_page()

with tab_compare:
    if question := question_input("compare"):
        alone = run_safely(llm, BASELINE_PROMPT, question)
        rag = run_safely(generate_answer, question, llm) if alone else None
        if rag:
            st.session_state.compare = (question, alone, rag)
    if "compare" in st.session_state:
        question, alone, rag = st.session_state.compare
        st.subheader(question)
        left, right = st.columns(2)
        with left:
            st.markdown("#### LLM seul")
            with st.container(border=True):
                st.markdown(alone[0])
                st.caption(f"Temps de réponse : {alone[1]} s")
        with right:
            st.markdown("#### Système RAG")
            show_rag(*rag)

with tab_eval:
    # un fichier par modèle, pour ne pas mélanger les résultats
    path = ROOT / "data" / f"evaluation_{re.sub(r'[^A-Za-z0-9_-]', '_', model)}.csv"

    def read_results() -> pd.DataFrame:
        if path.exists():
            return pd.read_csv(path, dtype=str, keep_default_na=False)
        return pd.DataFrame()

    table = read_results()
    st.write(f"{len(table)} question(s) évaluée(s) sur {len(questions)}.")

    if st.button("Lancer ou reprendre l'évaluation"):
        done = set(table["question_id"]) if not table.empty else set()
        progress = st.progress(len(done) / len(questions))
        for q in questions:
            if q["question_id"] in done:
                continue
            alone = run_safely(llm, BASELINE_PROMPT, q["question"])
            rag = run_safely(generate_answer, q["question"], llm) if alone else None
            if not rag:
                break
            result, seconds = rag
            row = {
                "question_id": q["question_id"], "question": q["question"],
                "reponse_attendue": q["reponse_attendue"],
                "reponse_llm_seul": alone[0], "reponse_rag": result["answer"],
                "note_llm_seul": "", "note_rag": "",
                **evaluate(q, result),
                "temps_llm_seul": str(alone[1]), "temps_rag": str(seconds),
            }
            table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
            table.to_csv(path, index=False, encoding="utf-8-sig")  # sauvegarde à chaque question
            done.add(q["question_id"])
            progress.progress(len(done) / len(questions))

    if not table.empty:
        st.write("Notez chaque réponse dans les colonnes note_llm_seul et note_rag.")
        note = st.column_config.SelectboxColumn(options=NOTES)
        edited = st.data_editor(
            table, hide_index=True, key=f"editor_{path.stem}",
            column_config={"note_llm_seul": note, "note_rag": note},
            disabled=[c for c in table.columns if not c.startswith("note_")],
        )
        if st.button("Enregistrer les notes"):
            edited.fillna("").to_csv(path, index=False, encoding="utf-8-sig")
            st.success(f"Notes enregistrées dans data/{path.name}")

        refusals = (edited["refus_correct"] == "oui").sum()
        citations = edited["citation_correcte"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Refus corrects", f"{refusals}/{len(edited)}")
        c2.metric("Citations correctes", f"{(citations == 'oui').sum()}/{(citations != '').sum()}")
        c3.metric("RAG : réponses correctes", int((edited["note_rag"] == "correct").sum()))
        c4.metric("LLM seul : réponses correctes", int((edited["note_llm_seul"] == "correct").sum()))

        st.download_button("Télécharger le CSV", edited.to_csv(index=False).encode("utf-8-sig"),
                           file_name=path.name, mime="text/csv")

    if path.exists() and st.checkbox("Je veux effacer ces résultats"):
        if st.button("Effacer"):
            path.unlink()
            st.rerun()
