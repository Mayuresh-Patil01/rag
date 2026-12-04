"""Smoke test of the Streamlit page (loads the real embedding model; no Ollama needed)."""

from streamlit.testing.v1 import AppTest


def test_page_runs_and_asks_for_documents_first(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_QDRANT_PATH", str(tmp_path / "q"))
    monkeypatch.setenv("RAG_CONTEXTUAL", "false")
    at = AppTest.from_file("../app/streamlit_app.py", default_timeout=120).run()
    assert not at.exception
    assert "Chat with your documents" in at.title[0].value
    at.chat_input[0].set_value("Who was Ada Lovelace?").run()
    assert not at.exception
    assert any("Add a document first" in w.value for w in at.warning)
