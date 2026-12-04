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
  **On this PC `uv.exe` is blocked from the internet** (Python and curl are not), so for now
  the virtual env is made with `python -m venv .venv` + `pip install -e . pytest ruff`.
  `pyproject.toml` stays uv-compatible; switch back if uv gets unblocked.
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
- [x] Install prerequisites: `uv`, Ollama (`gh` not installed; optional)
- [ ] Install the Superpowers plugin (coding kit)
- [x] Connect to the private GitHub repo and push

## Phase 1 — Baseline RAG ✅
- [x] Check Ollama is installed and running; confirm the size of the default model, then pull it
- [x] Project skeleton (`pyproject.toml`, `src/rag/`, `rag` CLI entry point), `.env.example`, `config.py`
- [x] Add sample documents to `data/sample/` (sources in `data/SOURCES.md`)
- [x] `ingest.py`: load PDF/Markdown/text, keep page numbers
- [x] Chunking: 500 tokens (bge-small's limit is 512), 60 overlap, chunk ids; unit tests
- [x] `embed.py`: sentence-transformers embeddings (loads offline after first download)
- [x] `store.py`: Qdrant local mode with metadata; re-ingesting a file replaces its chunks
- [x] `retrieve.py`: top-k vector search
- [x] `generate.py`: prompt with numbered chunks, streamed Ollama answer, `num_ctx`, timings
- [x] Citation check (cited numbers exist and were retrieved; no citation → flag); unit tests
- [x] CLI: `rag ingest data/sample` and `rag ask "question"`
- [x] Manual check: sample questions answered with valid page citations; unanswerable one refused; 23 tests pass

**Phase 1 findings (2026-11-27, i7-1185G7, 4 cores):** 3 files → 97 chunks, ingest about 10 s.
A new question takes about 54 s to the first word and about 74 s in total. Nearly all the wait is the
model *reading* the ~2,400-token prompt (about 46 tokens/s); writing runs at about 6 tokens/s.
Ideas to measure in Phase 3: smaller chunks (~300 tokens), top_k 4, text-only `qwen3:4b`.

## Phase 2 — Measure it ✅
- [x] `eval/golden.jsonl`: 39 questions (33 answerable, 6 unanswerable). Each one records the file, page and an
      exact evidence quote, so "the right passage" doesn't depend on how the text is chunked
- [x] `run_eval.py`: retrieval recall@5 and MRR@10 (no LLM; `--retrieval-only` takes about 1 min)
- [x] Citation validity rate, plus "cites the right passage" (the cited chunk contains the evidence)
- [x] Correct "I couldn't find that" rate on unanswerable questions, plus the wrong-refusal rate
- [x] Answer correctness judged by the local model
- [x] 10 random answers written to `eval/hand_grading.md` for me to grade by hand
- [x] Baseline table in `eval/results.md`

**Baseline:** recall@5 94%, MRR 0.78, citations valid 100%, cites right passage 94%,
refuses unanswerable 100%, wrongly refuses 3%, judge correct 91%, median 53 s to first word.
Both misses are retrieval misses (rank 6 and 8). Phase 3 should aim to raise **MRR** without losing the refusals.
Also seen: the refusal detector misses refusals the model words in its own way ("the documents do not state…").

## Phase 3 — Improve retrieval (one change at a time, each behind a config switch)
- [x] Hybrid search code: BM25 (`rank_bm25`) + vector, merged with RRF (`RAG_RETRIEVAL=hybrid`)
- [x] Reranking code: 40 candidates → `cross-encoder/ms-marco-MiniLM-L6-v2` (about 90 MB, Apache 2.0) → top 5 (`RAG_RERANK=true`)
- [x] Retrieval-only comparison of all 4 setups (in `eval/results.md`)
- [x] Full eval run: hybrid. On in `.env` provisionally: ahead of baseline by one question (32 vs 31 of 33), within noise
- [x] Full eval run: hybrid + rerank. **Not adopted**: higher MRR but worse answers (31 of 33)
- [x] Strip source footnote markers like [35] from the prompt and detect paraphrased refusals; baseline and hybrid
      re-run as `baseline-v2` (31/33) and `hybrid-v2` (32/33). Hybrid kept; only 3 questions differ (see `eval/results.md`)
- [ ] Hybrid's ada-05 answer still invents a father inside a refusal; show the plain refusal instead of that text?
- [x] Contextual retrieval code (`RAG_CONTEXTUAL=true`, own collection `docs_ctx`, cached in `.cache/contexts.json`)
- [x] Time contextual retrieval (2026-11-30, 20 of 97 chunks): 33 s per chunk, about 54 min for all
- [x] Full contextual run and search-only test: **not adopted** (no gain over hybrid; test has a truncation flaw, see
      `eval/results.md`). Off by default; contexts stay cached in `.cache/`
- [ ] **RESUME HERE:** decide on the model comparison below
- [ ] Model comparison (ask before downloading). Options checked on ollama.com 2026-11-27:
      smaller `qwen3.5:2b` (2.7–3.1 GB) or `qwen3:1.7b` (1.4 GB, text only);
      larger `qwen3:8b` (5.2 GB, text only) or `qwen3.5:9b` (6.6–7.6 GB, tight on 16 GB RAM)
- [ ] Keep only changes that `eval/results.md` shows help; record the decisions

Each full run takes about 45 min: no sleep and nothing else heavy running. Each run writes `eval/hand_grading_<label>.md` and refuses to overwrite an existing one.

## Phase 4 — Chat UI ✅
- [x] Streamlit page: upload documents (`app/streamlit_app.py`, helpers in `src/rag/chat.py`)
- [x] Chat with history, streamed answers (each question stands alone; follow-ups are a Phase 5 extra)
- [x] Sources (file + page) shown under each answer
- [x] Private: no usage statistics, localhost only (`.streamlit/config.toml`); checked in the browser 2026-12-04

Design and plan: `docs/superpowers/specs/2026-12-04-chat-ui-design.md`, `docs/superpowers/plans/2026-12-04-chat-ui.md`.
The page and the CLI/evals can't use the database at the same time: close the page before running an eval.

## Phase 5 — Portfolio polish
- [ ] README: architecture diagram, setup steps for Windows
- [ ] Eval results table (baseline vs each improvement)
- [ ] Demo GIF or screenshots
- [ ] Optional extras: query rewriting, metadata filters, deployment
