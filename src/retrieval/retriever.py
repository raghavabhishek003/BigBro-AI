"""Semantic retrieval over ingested PDF chunks stored in ChromaDB."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.embeddings.embedder import Embedder
from src.memory.vector_store import VectorStore


class RetrievalError(Exception):
    """Raised when embedding a query or searching the vector store fails."""


@dataclass(frozen=True)
class RetrievedChunk:
    """A single document chunk returned from semantic search."""

    id: str
    text: str
    source: str
    page_number: int | None
    chunk_index: int | None
    distance: float


class Retriever:
    """Retrieves the most relevant PDF chunks for a user query.

    Reuses the existing ``Embedder`` and ``VectorStore`` through dependency
    injection without duplicating embedding or search logic.
    """

    def __init__(
        self,
        embedder: Embedder | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        self.embedder = embedder if embedder is not None else Embedder()
        self.vector_store = (
            vector_store if vector_store is not None else VectorStore()
        )

    @staticmethod
    def _validate_query(query: str) -> str:
        """Ensure query is a non-empty string and trim outer whitespace."""
        if not isinstance(query, str):
            raise ValueError("Query must be a string.")

        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query cannot be empty or whitespace.")

        return cleaned

    @staticmethod
    def _validate_top_k(top_k: int) -> None:
        """Ensure top_k is a positive integer (booleans rejected)."""
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise ValueError("top_k must be a positive integer.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

    @staticmethod
    def _to_retrieved_chunk(match: dict[str, Any]) -> RetrievedChunk:
        """Convert a raw VectorStore.search() match dict into a RetrievedChunk."""
        metadata = match.get("metadata") or {}
        if not isinstance(metadata, dict):
            raise RetrievalError("Vector store returned invalid chunk metadata.")

        try:
            return RetrievedChunk(
                id=str(match["id"]),
                text=str(match["document"]),
                source=str(metadata.get("source", "")),
                page_number=metadata.get("page_number"),
                chunk_index=metadata.get("chunk_index"),
                distance=float(match["distance"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise RetrievalError(
                "Vector store returned a malformed search result."
            ) from exc

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Embed a query and retrieve the top-k most similar PDF chunks.

        Args:
            query: User's natural-language question.
            top_k: Maximum number of matching chunks to return.

        Returns:
            Ordered list of ``RetrievedChunk`` objects (empty if store is empty).

        Raises:
            ValueError: If ``query`` or ``top_k`` fails validation.
            RetrievalError: If embedding generation or vector search fails.
        """
        cleaned_query = self._validate_query(query)
        self._validate_top_k(top_k)

        # 1. Embed the user's question using the existing Embedder.
        try:
            query_embedding = self.embedder.generate_embedding(cleaned_query)
        except Exception as exc:
            raise RetrievalError(
                f"Failed to generate embedding for query: {exc}"
            ) from exc

        # 2. Search ChromaDB using the existing VectorStore.
        try:
            matches = self.vector_store.search(
                query_embedding=query_embedding,
                n_results=top_k,
            )
        except Exception as exc:
            raise RetrievalError(
                f"Failed to search vector store: {exc}"
            ) from exc

        if not matches:
            return []

        return [self._to_retrieved_chunk(match) for match in matches]
