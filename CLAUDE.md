# CLAUDE.md

Fully local, private RAG app ("chat with your documents") in Python. It's a learning
and portfolio project. **The full plan and phase checklists are in `PLAN.md`; read it first.**

## Machine (every choice must fit)
- Windows 11, 16 GB RAM, **CPU only (no GPU)**.
- Give commands for Windows (PowerShell or Git Bash), not macOS/Linux only.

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
