"""Streamlit web UI: game selection, question, French answer + sources."""

import hmac

import streamlit as st

from src.config import get_app_password
from src.rag import answer
from src.vector_store import list_games

st.set_page_config(page_title="Board Game Rules", page_icon="🎲")


def _check_password() -> bool:
    """Gate the app behind a password when APP_PASSWORD is set.

    If APP_PASSWORD is unset (e.g. a private deployment), access is open.
    The password is compared with hmac.compare_digest to avoid timing attacks.
    """
    expected = get_app_password()
    if not expected:
        return True  # No password configured -> open access.

    if st.session_state.get("password_ok"):
        return True

    def _on_submit() -> None:
        entered = st.session_state.get("password_input", "")
        st.session_state["password_ok"] = hmac.compare_digest(entered, expected)
        # Never keep the raw password in session state.
        st.session_state.pop("password_input", None)

    st.title("🎲 Board game rules assistant")
    st.text_input(
        "Password", type="password", key="password_input", on_change=_on_submit
    )
    if "password_ok" in st.session_state and not st.session_state["password_ok"]:
        st.error("Incorrect password.")
    return False


if not _check_password():
    st.stop()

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
