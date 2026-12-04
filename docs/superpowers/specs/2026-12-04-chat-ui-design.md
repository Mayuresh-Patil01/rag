# Phase 4: chat UI (short design)

Approved by the user on 2026-12-04.

**Why:** a local web page in front of what `rag ask` already does, so the app is usable without the
command line and can be shown in the portfolio. Search and prompts are unchanged, so the eval results
in `eval/results.md` still describe what the page does.

**Goals:** add documents (PDF, Markdown, text) by upload; ask questions in a chat; stream the answer;
show the sources (file, page, snippet) under each answer; show time to first word and total time.

**Non-goals:** follow-up questions that depend on earlier ones (each question stands alone; history is
only shown), deleting documents, logins, saving chats across page reloads, contextual retrieval for uploads.

**Anti-goals:** anything leaving the laptop (Streamlit usage statistics off, server bound to localhost only);
an upload silently replacing an existing document's chunks; a reworded refusal's invented claims staying on screen.

**Approaches considered:**
- All logic inside the Streamlit page: quickest, but hard to test.
- **Chosen:** a small tested module `src/rag/chat.py` (upload checks, source rows, refusal text, timing line)
  plus a thin page `app/streamlit_app.py` that only lays things out.
- A separate API server plus a front end: more parts than one local user needs.

**Decided:**
- Uploads saved to `data/uploads/` (git-ignored), then ingested with the existing pipeline. Rejected: names that
  already exist in the index, unsupported types, files over 20 MB, files with no extractable text (scanned PDFs).
- After a refusal or reworded refusal finishes streaming, only "I couldn't find that in your documents." stays shown.
- The Qdrant folder is opened only for a search or an upload; if another program holds it, the page says so.
- Streamlit config in `.streamlit/config.toml`: `gatherUsageStats = false`, `address = "localhost"`, upload limit 20 MB.

**Builder's calls:** caching of the embedding model between questions, exact wording and layout, test design.
