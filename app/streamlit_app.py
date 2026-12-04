"""Chat with your documents: a local web page. Run: .\\.venv\\Scripts\\streamlit.exe run app/streamlit_app.py"""

from __future__ import annotations

import threading
from pathlib import Path

import streamlit as st

from rag.chat import (
    check_upload,
    display_text,
    escape_markdown,
    is_lock_error,
    list_documents,
    save_and_ingest,
    source_rows,
    timing_line,
)
from rag.cli import check_ollama
from rag.config import get_settings
from rag.embed import SentenceTransformerEmbedder
from rag.pipeline import ask

UPLOADS = Path("data/uploads")
LOCKED = "The document database is in use by another program (`rag` CLI or an eval). Try again when it finishes."


@st.cache_resource
def embedder(name: str) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(name)


@st.cache_resource
def store_lock() -> threading.Lock:
    """One search or upload at a time: the database folder can't be opened twice."""
    return threading.Lock()


def documents(settings, emb) -> list[str] | None:
    try:
        with store_lock():
            return list_documents(settings, emb)
    except Exception as exc:
        if is_lock_error(exc):
            return None
        raise


def show_sources(rows) -> None:
    if rows:
        with st.expander(f"Sources ({len(rows)})"):
            for r in rows:
                st.markdown(f"**[{r.number}] {r.label}**  \n> {escape_markdown(r.snippet)}…")


st.set_page_config(page_title="Chat with your documents", page_icon="📄")
settings = get_settings()
emb = embedder(settings.embed_model)
st.title("Chat with your documents")
st.caption(f"Runs on this computer only · model {settings.llm_model} · search {settings.retrieval}")

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------- sidebar: documents ----------
with st.sidebar:
    st.header("Documents")
    files = st.file_uploader(
        "Add PDF, Markdown or text files", type=["pdf", "md", "txt"], accept_multiple_files=True
    )
    if files and st.button("Add to my documents", type="primary"):
        current = documents(settings, emb)
        if current is None:
            st.error(LOCKED)
        else:
            for f in files:
                if err := check_upload(f.name, f.size, current):
                    st.error(err)
                    continue
                with st.spinner(f"Adding {f.name}…"):
                    try:
                        with store_lock():
                            err = save_and_ingest(f.name, f.getvalue(), settings, emb, UPLOADS)
                    except Exception as exc:
                        if not is_lock_error(exc):
                            raise
                        err = LOCKED
                if err:
                    st.error(err)
                else:
                    st.success(f"Added {f.name}")
                    current.append(f.name)
    docs = documents(settings, emb)
    if docs is None:
        st.warning(LOCKED)
    else:
        st.write(f"{len(docs)} document(s)")
        for d in docs:
            st.markdown(f"- {d}")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ---------- chat ----------
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["text"])
        for w in m.get("warnings", []):
            st.warning(w)
        show_sources(m.get("sources", []))
        if m.get("timing"):
            st.caption(m["timing"])

question = st.chat_input("Ask a question about your documents")
if question:
    st.session_state.messages.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        if not docs:
            st.warning(
                "Add a document first (left sidebar), then ask again." if docs == [] else LOCKED
            )
            st.stop()
        if err := check_ollama(settings.ollama_host, settings.llm_model):
            st.error(err)
            st.stop()
        box = st.empty()
        box.markdown(
            "_Reading your documents… (the first words can take about a minute on this CPU)_"
        )
        streamed: list[str] = []

        def show(token: str) -> None:
            streamed.append(token)
            box.markdown("".join(streamed) + " ▌")

        try:
            # held for the whole answer: simple, and only one person uses this page
            with store_lock():
                answer = ask(question, settings, embedder=emb, on_token=show)
        except Exception as exc:
            if not is_lock_error(exc):
                raise
            box.empty()
            st.error(LOCKED)
            st.stop()
        status = answer.check.status
        text = display_text(answer.text, status)
        box.markdown(text)
        warnings = []
        if status == "uncited":
            warnings.append("This answer cites no sources, so it may not come from your documents.")
        elif status == "invalid":
            warnings.append(f"This answer cites sources that don't exist: {answer.check.invalid}")
        for w in warnings:
            st.warning(w)
        rows = source_rows(answer)
        show_sources(rows)
        timing = timing_line(answer.generation)
        st.caption(timing)
    st.session_state.messages.append(
        {"role": "assistant", "text": text, "warnings": warnings, "sources": rows, "timing": timing}
    )
