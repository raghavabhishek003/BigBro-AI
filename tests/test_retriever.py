"""Unit tests for src/retrieval/retriever.py."""

from __future__ import annotations

import pytest

from src.embeddings.embedder import EmbeddingGenerationError
from src.memory.vector_store import VectorStoreError
from src.retrieval.retriever import RetrievalError, RetrievedChunk, Retriever


class FakeEmbedder:
    """Lightweight stub that records queries and returns fixed embeddings."""

    def __init__(self, embedding: list[float] | None = None) -> None:
        self.embedding = embedding if embedding is not None else [0.1, 0.2, 0.3]
        self.queries: list[str] = []

    def generate_embedding(self, text: str) -> list[float]:
        self.queries.append(text)
        return list(self.embedding)


class FailingEmbedder:
    """Stub that simulates an embedding generation failure."""

    def generate_embedding(self, _text: str) -> list[float]:
        raise EmbeddingGenerationError("Simulated query embedding failure.")


class FakeVectorStore:
    """Stub matching VectorStore.search() return format."""

    def __init__(self, matches: list[dict] | None = None) -> None:
        self.matches = matches if matches is not None else []
        self.calls: list[tuple[list[float], int]] = []

    def search(
        self,
        query_embedding: list[float],
        n_results: int = 5,
    ) -> list[dict]:
        self.calls.append((query_embedding, n_results))
        return self.matches[:n_results]


class FailingVectorStore:
    """Stub that simulates a ChromaDB search failure."""

    def search(
        self,
        query_embedding: list[float],
        n_results: int = 5,
    ) -> list[dict]:
        raise VectorStoreError("Simulated vector store search failure.")


def _sample_matches() -> list[dict]:
    return [
        {
            "id": "notes.pdf:page_1:chunk_0",
            "document": "RAG combines retrieval with generation.",
            "metadata": {
                "source": "notes.pdf",
                "page_number": 1,
                "chunk_index": 0,
            },
            "distance": 0.12,
        },
        {
            "id": "notes.pdf:page_2:chunk_1",
            "document": "ChromaDB stores vector embeddings.",
            "metadata": {
                "source": "notes.pdf",
                "page_number": 2,
                "chunk_index": 1,
            },
            "distance": 0.28,
        },
        {
            "id": "guide.pdf:page_4:chunk_2",
            "document": "PyMuPDF extracts text page by page.",
            "metadata": {
                "source": "guide.pdf",
                "page_number": 4,
                "chunk_index": 2,
            },
            "distance": 0.45,
        },
    ]


def test_successful_retrieval_and_metadata_preservation() -> None:
    embedder = FakeEmbedder(embedding=[0.4, 0.5, 0.6])
    vector_store = FakeVectorStore(matches=_sample_matches())
    retriever = Retriever(embedder=embedder, vector_store=vector_store)

    results = retriever.retrieve("  What is RAG?  ")

    assert embedder.queries == ["What is RAG?"]
    assert vector_store.calls == [([0.4, 0.5, 0.6], 5)]
    assert len(results) == 3
    assert all(isinstance(item, RetrievedChunk) for item in results)

    first = results[0]
    assert first.id == "notes.pdf:page_1:chunk_0"
    assert first.text == "RAG combines retrieval with generation."
    assert first.source == "notes.pdf"
    assert first.page_number == 1
    assert first.chunk_index == 0
    assert first.distance == pytest.approx(0.12)

    third = results[2]
    assert third.source == "guide.pdf"
    assert third.page_number == 4
    assert third.chunk_index == 2
    assert third.distance == pytest.approx(0.45)


def test_top_k_passed_to_vector_store_and_limits_results() -> None:
    embedder = FakeEmbedder()
    vector_store = FakeVectorStore(matches=_sample_matches())
    retriever = Retriever(embedder=embedder, vector_store=vector_store)

    results = retriever.retrieve("embeddings", top_k=2)

    assert vector_store.calls == [([0.1, 0.2, 0.3], 2)]
    assert len(results) == 2
    assert [item.id for item in results] == [
        "notes.pdf:page_1:chunk_0",
        "notes.pdf:page_2:chunk_1",
    ]


def test_empty_vector_store_returns_empty_list() -> None:
    embedder = FakeEmbedder()
    vector_store = FakeVectorStore(matches=[])
    retriever = Retriever(embedder=embedder, vector_store=vector_store)

    results = retriever.retrieve("anything")

    assert results == []
    assert embedder.queries == ["anything"]
    assert vector_store.calls == [([0.1, 0.2, 0.3], 5)]


@pytest.mark.parametrize("bad_query", ["", "   ", "\t\n"])
def test_empty_or_whitespace_query_raises_value_error(bad_query: str) -> None:
    embedder = FakeEmbedder()
    vector_store = FakeVectorStore(matches=_sample_matches())
    retriever = Retriever(embedder=embedder, vector_store=vector_store)

    with pytest.raises(ValueError, match="empty"):
        retriever.retrieve(bad_query)

    assert embedder.queries == []
    assert vector_store.calls == []


@pytest.mark.parametrize("bad_query", [None, 123, ["query"], {"q": "test"}])
def test_non_string_query_raises_value_error(bad_query: object) -> None:
    retriever = Retriever(
        embedder=FakeEmbedder(),
        vector_store=FakeVectorStore(),
    )

    with pytest.raises(ValueError, match="string"):
        retriever.retrieve(bad_query)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_top_k", [0, -1, 1.5, "5", None, True, False])
def test_invalid_top_k_raises_value_error(bad_top_k: object) -> None:
    embedder = FakeEmbedder()
    vector_store = FakeVectorStore()
    retriever = Retriever(embedder=embedder, vector_store=vector_store)

    with pytest.raises(ValueError):
        retriever.retrieve("valid query", top_k=bad_top_k)  # type: ignore[arg-type]

    assert embedder.queries == []
    assert vector_store.calls == []


def test_embedding_generation_failure_chains_exception() -> None:
    vector_store = FakeVectorStore(matches=_sample_matches())
    retriever = Retriever(
        embedder=FailingEmbedder(),
        vector_store=vector_store,
    )

    with pytest.raises(RetrievalError, match="generate embedding") as exc_info:
        retriever.retrieve("What is RAG?")

    assert isinstance(exc_info.value.__cause__, EmbeddingGenerationError)
    assert vector_store.calls == []


def test_vector_store_search_failure_chains_exception() -> None:
    embedder = FakeEmbedder()
    retriever = Retriever(
        embedder=embedder,
        vector_store=FailingVectorStore(),
    )

    with pytest.raises(RetrievalError, match="search vector store") as exc_info:
        retriever.retrieve("What is RAG?")

    assert isinstance(exc_info.value.__cause__, VectorStoreError)
    assert embedder.queries == ["What is RAG?"]


def test_malformed_vector_store_match_raises_retrieval_error() -> None:
    embedder = FakeEmbedder()
    vector_store = FakeVectorStore(matches=[{"id": "only_id"}])
    retriever = Retriever(embedder=embedder, vector_store=vector_store)

    with pytest.raises(RetrievalError, match="malformed"):
        retriever.retrieve("What is RAG?")
