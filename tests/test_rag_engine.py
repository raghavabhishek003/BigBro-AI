"""Unit tests for src/routing/rag_engine.py using fake Retriever and Generator."""

from __future__ import annotations

from typing import Any

import pytest

from src.generation.generator import GenerationError
from src.retrieval.retriever import RetrievalError, RetrievedChunk
from src.routing.rag_engine import (
    RAGEngine,
    RAGEngineError,
    RAGResponse,
    SourceReference,
)


class FakeRetriever:
    """Stub matching Retriever.retrieve()."""

    def __init__(
        self,
        chunks: list[RetrievedChunk] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.chunks = chunks if chunks is not None else []
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        self.calls.append({"query": query, "top_k": top_k})
        if self.error is not None:
            raise self.error
        return self.chunks


class FakeGenerator:
    """Stub matching Generator.generate_answer()."""

    def __init__(
        self,
        answer: str = "Sample grounded answer.",
        error: Exception | None = None,
    ) -> None:
        self.answer = answer
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: list[Any],
        chat_history: list[dict[str, Any]] | None = None,
    ) -> str:
        self.calls.append(
            {
                "question": question,
                "retrieved_chunks": retrieved_chunks,
                "chat_history": chat_history,
            }
        )
        if self.error is not None:
            raise self.error
        return self.answer


def _sample_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            id="notes.pdf:page_1:chunk_0",
            text="RAG grounds LLM answers in retrieved documents.",
            source="notes.pdf",
            page_number=1,
            chunk_index=0,
            distance=0.10,
        ),
        RetrievedChunk(
            id="notes.pdf:page_1:chunk_1",
            text="Second chunk from the same source and page.",
            source="notes.pdf",
            page_number=1,
            chunk_index=1,
            distance=0.18,
        ),
        RetrievedChunk(
            id="guide.pdf:page_3:chunk_0",
            text="ChromaDB persists embeddings locally.",
            source="guide.pdf",
            page_number=3,
            chunk_index=0,
            distance=0.25,
        ),
    ]


def test_successful_end_to_end_orchestration_and_result() -> None:
    chunks = _sample_chunks()
    history = [{"role": "user", "content": "Hi"}]
    retriever = FakeRetriever(chunks=chunks)
    generator = FakeGenerator(answer="RAG uses retrieved docs (notes.pdf, Page 1).")
    engine = RAGEngine(retriever=retriever, generator=generator)

    response = engine.ask(
        question="  What is RAG?  ",
        top_k=3,
        chat_history=history,
    )

    assert isinstance(response, RAGResponse)
    assert response.question == "What is RAG?"
    assert response.answer == "RAG uses retrieved docs (notes.pdf, Page 1)."
    assert response.retrieved_chunks == chunks
    assert response.sources == [
        SourceReference(source="notes.pdf", page_number=1),
        SourceReference(source="guide.pdf", page_number=3),
    ]

    assert retriever.calls == [{"query": "What is RAG?", "top_k": 3}]
    assert generator.calls == [
        {
            "question": "What is RAG?",
            "retrieved_chunks": chunks,
            "chat_history": history,
        }
    ]


def test_empty_retrieval_still_invokes_generator() -> None:
    retriever = FakeRetriever(chunks=[])
    generator = FakeGenerator(
        answer="This information is not available in the uploaded documents."
    )
    engine = RAGEngine(retriever=retriever, generator=generator)

    response = engine.ask("What is the exam date?")

    assert response.retrieved_chunks == []
    assert response.sources == []
    assert "not available in the uploaded documents" in response.answer
    assert retriever.calls == [{"query": "What is the exam date?", "top_k": 5}]
    assert generator.calls == [
        {
            "question": "What is the exam date?",
            "retrieved_chunks": [],
            "chat_history": None,
        }
    ]


def test_unique_source_references_preserve_order() -> None:
    chunks = [
        RetrievedChunk("a:2:0", "text", "a.pdf", 2, 0, 0.1),
        RetrievedChunk("b:1:0", "text", "b.pdf", 1, 0, 0.2),
        RetrievedChunk("a:2:1", "text", "a.pdf", 2, 1, 0.3),  # duplicate
        RetrievedChunk("a:3:0", "text", "a.pdf", 3, 0, 0.4),  # same file, diff page
        RetrievedChunk("b:1:1", "text", "b.pdf", 1, 1, 0.5),  # duplicate
    ]
    engine = RAGEngine(
        retriever=FakeRetriever(chunks=chunks),
        generator=FakeGenerator(),
    )

    response = engine.ask("Tell me more")

    assert response.sources == [
        SourceReference(source="a.pdf", page_number=2),
        SourceReference(source="b.pdf", page_number=1),
        SourceReference(source="a.pdf", page_number=3),
    ]


@pytest.mark.parametrize("bad_question", ["", "   ", "\n\t", None, 123, ["q"]])
def test_invalid_question_raises_value_error(bad_question: object) -> None:
    retriever = FakeRetriever(chunks=_sample_chunks())
    generator = FakeGenerator()
    engine = RAGEngine(retriever=retriever, generator=generator)

    with pytest.raises(ValueError):
        engine.ask(bad_question)  # type: ignore[arg-type]

    assert retriever.calls == []
    assert generator.calls == []


@pytest.mark.parametrize("bad_top_k", [0, -2, 2.5, "3", None, True, False])
def test_invalid_top_k_raises_value_error(bad_top_k: object) -> None:
    retriever = FakeRetriever(chunks=_sample_chunks())
    generator = FakeGenerator()
    engine = RAGEngine(retriever=retriever, generator=generator)

    with pytest.raises(ValueError):
        engine.ask("Valid question?", top_k=bad_top_k)  # type: ignore[arg-type]

    assert retriever.calls == []
    assert generator.calls == []


def test_retrieval_failure_raises_chained_rag_engine_error() -> None:
    root_error = RetrievalError("Vector database unreachable.")
    retriever = FakeRetriever(error=root_error)
    generator = FakeGenerator()
    engine = RAGEngine(retriever=retriever, generator=generator)

    with pytest.raises(RAGEngineError, match="Retrieval failed") as exc_info:
        engine.ask("What is RAG?")

    assert exc_info.value.__cause__ is root_error
    assert generator.calls == []


def test_generation_failure_raises_chained_rag_engine_error() -> None:
    chunks = _sample_chunks()
    root_error = GenerationError("Gemini request timed out.")
    retriever = FakeRetriever(chunks=chunks)
    generator = FakeGenerator(error=root_error)
    engine = RAGEngine(retriever=retriever, generator=generator)

    with pytest.raises(RAGEngineError, match="Answer generation failed") as exc_info:
        engine.ask("What is RAG?")

    assert exc_info.value.__cause__ is root_error
    assert len(retriever.calls) == 1
