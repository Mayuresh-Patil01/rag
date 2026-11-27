"""Settings, read from environment variables and an optional `.env` file.

A tiny .env reader is used instead of an extra dependency: lines of KEY=VALUE,
'#' starts a comment. Real environment variables win over the file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def load_dotenv(path: str | Path = ".env") -> dict[str, str]:
    """Read KEY=VALUE pairs from a .env file (missing file -> empty dict)."""
    values: dict[str, str] = {}
    p = Path(path)
    if not p.is_file():
        return values
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


@dataclass(frozen=True)
class Settings:
    llm_model: str = "qwen3.5:4b"
    ollama_host: str = "http://localhost:11434"
    num_ctx: int = 8192
    temperature: float = 0.1
    embed_model: str = "BAAI/bge-small-en-v1.5"
    qdrant_path: str = "qdrant_data"
    collection: str = "docs"
    chunk_tokens: int = 500
    chunk_overlap: int = 60
    top_k: int = 5
    # Phase 3 switches
    retrieval: str = "vector"  # "vector" or "hybrid" (BM25 + vector, merged with RRF)
    candidates: int = 40  # how many chunks each search list returns before merging/reranking
    rerank: bool = False
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    contextual: bool = False  # use the contextual-retrieval index (built by `rag ingest`)
    context_cache: str = ".cache/contexts.json"

    @property
    def active_collection(self) -> str:
        """Contextual chunks live in their own collection, so switching back is instant."""
        return f"{self.collection}_ctx" if self.contextual else self.collection


def _bool(raw: str) -> bool:
    return raw.strip().lower() in {"1", "true", "yes", "on"}


_ENV_KEYS = {
    "llm_model": ("RAG_LLM_MODEL", str),
    "ollama_host": ("OLLAMA_HOST", str),
    "num_ctx": ("RAG_NUM_CTX", int),
    "temperature": ("RAG_TEMPERATURE", float),
    "embed_model": ("RAG_EMBED_MODEL", str),
    "qdrant_path": ("RAG_QDRANT_PATH", str),
    "collection": ("RAG_COLLECTION", str),
    "chunk_tokens": ("RAG_CHUNK_TOKENS", int),
    "chunk_overlap": ("RAG_CHUNK_OVERLAP", int),
    "top_k": ("RAG_TOP_K", int),
    "retrieval": ("RAG_RETRIEVAL", str),
    "candidates": ("RAG_CANDIDATES", int),
    "rerank": ("RAG_RERANK", _bool),
    "rerank_model": ("RAG_RERANK_MODEL", str),
    "contextual": ("RAG_CONTEXTUAL", _bool),
    "context_cache": ("RAG_CONTEXT_CACHE", str),
}


def get_settings(env_file: str | Path = ".env") -> Settings:
    file_values = load_dotenv(env_file)
    kwargs = {}
    for field, (key, cast) in _ENV_KEYS.items():
        raw = os.environ.get(key, file_values.get(key))
        if raw not in (None, ""):
            kwargs[field] = cast(raw)
    return Settings(**kwargs)
