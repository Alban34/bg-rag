"""Streamlit web UI: game selection, question, French answer + sources."""

import streamlit as st

from src.rag import answer
from src.vector_store import list_games

st.set_page_config(page_title="Board Game Rules", page_icon="🎲")
st.title("🎲 Board game rules assistant")


@st.cache_data(ttl=300)
def _load_games() -> list[dict]:
    return list_games()


games = _load_games()

if not games:
    st.warning(
        "No game has been indexed yet. "
        "Run `python scripts/ingest.py` first to add a game."
    )
    st.stop()

game = st.selectbox(
    "Choose the game",
    options=games,
    format_func=lambda g: g["name"],
)

with st.form("question_form"):
    question = st.text_input("Your question (in French)")
    submitted = st.form_submit_button("Ask", type="primary")

if submitted and question:
    with st.spinner("Searching the rules..."):
        result = answer(question, game["id"])
    st.markdown(result.text)
    if result.sources:
        with st.expander("Sources"):
            for source in result.sources:
                st.caption(
                    f"{source.game_name} — page {source.page} "
                    f"({source.source_file})"
                )
