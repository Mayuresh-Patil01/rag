# rag — chat with your documents, fully local

A private RAG app that runs entirely on your own PC (Ollama + Qdrant + sentence-transformers).
No API keys, no data leaves the machine. Every answer cites the passages it used, or says
"I couldn't find that in your documents." Work in progress: see [PLAN.md](PLAN.md).

## Quick start (Windows, PowerShell)
```powershell
ollama pull qwen3.5:4b
Copy-Item .env.example .env
uv sync                       # or: python -m venv .venv; .\.venv\Scripts\python.exe -m pip install -e . pytest ruff
uv run rag ingest data/sample # or: .\.venv\Scripts\rag.exe ingest data/sample
uv run rag ask "How big is the Great Barrier Reef?"
```

### Chat page
```powershell
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py
```
Opens http://localhost:8501. Add files in the sidebar (PDF, Markdown, text, up to 20 MB; saved in
`data/uploads/`, which is git-ignored), then ask. Sources are under each answer. The page only listens on
this computer and sends no usage statistics. Close it before running `rag ingest` or an eval.

Sample documents are listed with their licences in [data/SOURCES.md](data/SOURCES.md).
