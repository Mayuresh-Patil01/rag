"""Save chunk vectors in a local Qdrant database (a folder on disk, no server)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from rag.ingest import Chunk

_NAMESPACE = uuid.UUID("6f1c2b8e-2f43-4d7e-9a51-3c0d6a1e9b77")


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def _to_chunk(payload: dict) -> Chunk:
    return Chunk(
        payload["chunk_id"],
        payload["source"],
        payload["page"],
        payload["text"],
        payload.get("context", ""),  # older indexes have no context field
    )


def point_id(chunk_id: str) -> str:
    """Qdrant needs UUID ids; derive a stable one from our readable chunk id."""
    return str(uuid.uuid5(_NAMESPACE, chunk_id))


class VectorStore:
    def __init__(self, path: str, collection: str, dim: int):
        self.client = QdrantClient(path=path)
        self.collection = collection
        self.dim = dim
        if not self.client.collection_exists(collection):
            self.client.create_collection(
                collection,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            )

    def delete_source(self, source: str) -> None:
        """Remove old chunks of a file before re-adding it (so edits don't leave stale text)."""
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(key="source", match=models.MatchValue(value=source))
                    ]
                )
            ),
        )

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        points = [
            models.PointStruct(
                id=point_id(c.chunk_id),
                vector=v,
                payload={
                    "chunk_id": c.chunk_id,
                    "source": c.source,
                    "page": c.page,
                    "text": c.text,
                    "context": c.context,
                },
            )
            for c, v in zip(chunks, vectors, strict=True)
        ]
        for i in range(0, len(points), 256):
            self.client.upsert(self.collection, points=points[i : i + 256])

    def search(self, vector: list[float], k: int) -> list[Hit]:
        res = self.client.query_points(self.collection, query=vector, limit=k, with_payload=True)
        return [Hit(_to_chunk(p.payload), p.score) for p in res.points]

    def all_chunks(self) -> list[Chunk]:
        """Every stored chunk (used to build the BM25 keyword index)."""
        chunks: list[Chunk] = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection, limit=256, offset=offset, with_payload=True
            )
            chunks += [_to_chunk(p.payload) for p in points]
            if offset is None:
                return sorted(chunks, key=lambda c: c.chunk_id)

    def count(self) -> int:
        return self.client.count(self.collection).count

    def close(self) -> None:
        self.client.close()
