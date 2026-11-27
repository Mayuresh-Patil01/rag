# PLAN — Local private RAG ("chat with your documents")

A Python app that answers questions about my own documents (PDF, Markdown, text),
running entirely on my PC: no API keys, no data leaves the machine, works offline
once the models are downloaded. Every answer cites the exact passages it used, and
says **"I couldn't find that in your documents"** instead of guessing.

Approach: build a simple version, measure it, then improve retrieval one technique
at a time and keep only what the measurements prove helps.

Each phase = its own Claude Code chat, and ends with tests passing, this file
updated and a push. To continue: open a new chat and say
"Read PLAN.md and do the next phase."

## Machine
Windows 11, 16 GB RAM, **no GPU (CPU only)**. Every choice must run well on it.

## Decisions (already made)
- Python 3.11+, managed with `uv`; `ruff` for formatting/linting; `pytest` for tests.
- No LangChain/LlamaIndex: plain Python modules, each step easy to read and swap.
- LLM: local open-weights model served by **Ollama**, called through the `ollama`
  Python library. Model name comes from `.env`, never hard-coded.
  - Default (fast): **`qwen3.5:4b`** (Qwen3.5 4B, 4-bit, roughly 3.4 GB, Apache 2.0).
    If it has a thinking mode, turn it off (`think=False`) because thinking tokens are slow on CPU.
  - Quality option (Phase 3): **`qwen3:8b`** (roughly 5.2 GB, Apache 2.0).
  - Alternatives to compare: `gemma3:4b` (Gemma licence), `phi4-mini` (MIT), `llama3.2:3b` (Llama licence).
  - Before pulling a model, check its exact size and licence on ollama.com.
- Ollama options: set `num_ctx` explicitly (8192) so the retrieved text is never
  silently cut off; retrieve only the top 4–6 chunks (reading long prompts is slow on CPU);
  stream tokens; print time-to-first-word and total time for every answer.
- Citations: retrieved chunks are numbered [1], [2]… in the prompt. Code checks that
  every cited number exists and was retrieved. Answers that cite nothing are dropped or flagged.
- Embeddings: `sentence-transformers` with **`BAAI/bge-small-en-v1.5`**
  (33M params, about 130 MB, MIT, fast on CPU). A possible upgrade to compare in Phase 3:
  `google/embeddinggemma-300m` (Gemma licence).
- Vector store: Qdrant local mode (`QdrantClient(path=...)`), payload = file name, page, chunk id.
- PDF: `pypdf` (permissive). **Not** PyMuPDF (AGPL).
- UI: Streamlit (Phase 4).
- Config: `.env` (git-ignored) plus `.env.example`. Models, Qdrant data and caches are git-ignored.
- Sample data: 10–30 pages of public, freely licensed documents in `data/sample/`,
  with their source and licence listed in `data/sample/SOURCES.md`.

## Rules for working
- Explain each phase's idea in plain words before building it (keep it short; I'm a beginner).
- Plan first (Superpowers planning), then build in small steps with tests.
- Ask before adding any dependency not listed here, and before any download over 1 GB (say the size).
- If something needs more RAM/GPU than I have, say so and suggest a smaller option.

## Project layout
```
src/rag/        config.py, ingest.py (load + chunk), embed.py, store.py,
                retrieve.py, generate.py, pipeline.py
eval/           golden.jsonl (questions + reference answers + source ids), run_eval.py
app/            streamlit_app.py
data/sample/    sample documents + SOURCES.md
tests/          unit tests for chunking, retrieval, citations
```

---

## Phase 0 — Project setup
- [x] Write PLAN.md and CLAUDE.md
- [ ] Install prerequisites: `uv`, Ollama, (optional) GitHub CLI `gh`
- [ ] Install the Superpowers plugin (coding kit)
- [ ] Connect to the private GitHub repo and push

## Phase 1 — Baseline RAG
- [ ] Check Ollama is installed and running; confirm the size of the default model, then pull it
- [ ] `uv` project skeleton (`pyproject.toml`, `src/rag/`, `rag` CLI entry point), `.env.example`, `config.py`
- [ ] Add sample documents to `data/sample/` + `SOURCES.md`
- [ ] `ingest.py`: load PDF/Markdown/text, keep page numbers
- [ ] Chunking: ~500–800 tokens, small overlap, chunk ids; unit tests
- [ ] `embed.py`: sentence-transformers embeddings
- [ ] `store.py`: Qdrant local mode with metadata
- [ ] `retrieve.py`: top-k vector search
- [ ] `generate.py`: prompt with numbered chunks, streamed Ollama answer, `num_ctx`, timings
- [ ] Citation check (cited numbers exist and were retrieved; no citation → flag/refuse); unit tests
- [ ] CLI: `uv run rag ingest data/sample` and `uv run rag ask "question"`
- [ ] Manual check: a sample question gets an answer with valid citations; tests pass

## Phase 2 — Measure it
- [ ] `eval/golden.jsonl`: 25–40 questions from the sample docs, including a few unanswerable ones
- [ ] `run_eval.py`: retrieval recall@5 and MRR (no LLM)
- [ ] Citation validity rate
- [ ] Correct "I couldn't find that" rate on unanswerable questions
- [ ] Answer correctness judged by the local model
- [ ] Print 10 random answers for me to grade by hand
- [ ] Save the baseline table in `eval/results.md`

## Phase 3 — Improve retrieval (one change at a time, each behind a config switch)
- [ ] Hybrid search: BM25 (`rank_bm25`) + vector, merged with reciprocal rank fusion → measure
- [ ] Reranking: 30–50 candidates → local cross-encoder → keep top 5–8 → measure
- [ ] Contextual retrieval: time it on 20 chunks, report the estimated total time, then (if OK) run → measure
- [ ] Model comparison: one smaller and one larger local model, quality vs speed → measure
- [ ] Keep only changes that `eval/results.md` shows help; record the decisions

## Phase 4 — Chat UI
- [ ] Streamlit page: upload documents
- [ ] Chat with history, streamed answers
- [ ] Sources (file + page) shown under each answer

## Phase 5 — Portfolio polish
- [ ] README: architecture diagram, setup steps for Windows
- [ ] Eval results table (baseline vs each improvement)
- [ ] Demo GIF or screenshots
- [ ] Optional extras: query rewriting, metadata filters, deployment
