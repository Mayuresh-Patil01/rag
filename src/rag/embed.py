"""Turn text into vectors (lists of numbers) that capture meaning.

Texts with similar meaning get vectors that point in similar directions, so we can
find relevant chunks by comparing vectors. Runs locally via sentence-transformers.
"""

from __future__ import annotations

from typing import Protocol

# bge models work best when search queries (not documents) get this prefix.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...

    def count_tokens(self, text: str) -> int: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        import logging
        import os

        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # harmless on Windows
        from sentence_transformers import SentenceTransformer

        # silence "sequence longer than 512" warnings: we only count tokens there
        logging.getLogger("transformers.tokenization_utils_base").setLevel(logging.ERROR)
        self.model_name = model_name
        try:  # use the downloaded copy, no internet needed
            self.model = SentenceTransformer(model_name, device="cpu", local_files_only=True)
        except Exception:  # first run: download once from Hugging Face
            self.model = SentenceTransformer(model_name, device="cpu")
        get_dim = getattr(self.model, "get_embedding_dimension", None) or (
            self.model.get_sentence_embedding_dimension
        )
        self.dim = get_dim()
        self._query_prefix = BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vecs = self.model.encode(
            texts, batch_size=16, normalize_embeddings=True, show_progress_bar=len(texts) > 32
        )
        return vecs.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode(self._query_prefix + text, normalize_embeddings=True).tolist()

    def count_tokens(self, text: str) -> int:
        return len(self.model.tokenizer.encode(text, add_special_tokens=False))
