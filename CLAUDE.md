# CLAUDE.md

Fully local, private RAG app ("chat with your documents") in Python. It's a learning
and portfolio project. **The full plan and phase checklists are in `PLAN.md`; read it first.**

## Machine (every choice must fit)
- Windows 11, 16 GB RAM, **CPU only (no GPU)**.
- Give commands for Windows (PowerShell or Git Bash), not macOS/Linux only.

## Running things on this PC
`uv.exe` can't reach the internet here (blocked locally), so the venv uses pip:
```powershell
python -m venv .venv; .\.venv\Scripts\python.exe -m pip install -e . pytest ruff
.\.venv\Scripts\rag.exe ingest data/sample
.\.venv\Scripts\rag.exe ask "question"
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py           # chat page; close it before evals
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe eval/run_eval.py --retrieval-only        # ~1 min, no LLM
.\.venv\Scripts\python.exe eval/run_eval.py --label <name>          # ~50 min on CPU, run in background
.\.venv\Scripts\ruff.exe format src tests; .\.venv\Scripts\ruff.exe check src tests
```
`git push` from Claude's shell failed at first (no GitHub sign-in) but worked on 2026-11-27. Push only when asked.
Commits credit only me: never add a `Co-Authored-By: Claude` line or any other Claude attribution.

## Summary of decisions
- Python 3.11+ with `uv`; `ruff`; `pytest`. No LangChain/LlamaIndex: plain modules in `src/rag/`.
- LLM via Ollama (`ollama` Python lib). The model name comes from `.env`. Default `qwen3.5:4b`,
  quality option `qwen3:8b`. Set `num_ctx` explicitly (8192), use the top 4–6 chunks, stream tokens,
  and print time-to-first-word and total time.
- Citations: chunks are numbered [1], [2]…; code checks the cited numbers were retrieved; answers
  with no citations are flagged. If the answer isn't in the docs, the app says "I couldn't find that in your documents".
- Embeddings: `sentence-transformers` + `BAAI/bge-small-en-v1.5`. Store: Qdrant local mode.
  PDF: `pypdf` (never PyMuPDF/AGPL). UI: Streamlit (Phase 4).
- `.env` + `.env.example`; models, Qdrant data and caches are git-ignored.
- Phases: 1 baseline → 2 eval baseline → 3 hybrid/rerank/contextual/model comparison
  (keep only what the measurements show helps, each behind a config switch) → 4 UI → 5 README.

## How to work with me
- I'm a beginner: explain each phase's idea in plain words first, and keep it short.
- Plan first (Superpowers planning), then small steps with tests.
- Ask before adding any dependency not in PLAN.md, and before any download over 1 GB (state the size).
- If something needs more RAM/GPU than I have, say so and offer a smaller option.
- End each phase with tests passing, PLAN.md ticked and a push.
