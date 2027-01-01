"""RAG orchestration engine coordinating retrieval and answer generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.generation.generator import Generator
from src.retrieval.retriever import RetrievedChunk, Retriever


class RAGEngineError(Exception):
    """Raised when retrieval or answer generation fails in the RAG engine."""


@dataclass(frozen=True)
class SourceReference:
    """Unique source filename and page number reference for a retrieved chunk."""

    source: str
    page_number: int | None


@dataclass(frozen=True)
class RAGResponse:
    """Structured result returned by ``RAGEngine.ask()``."""

    question: str
    answer: str
    retrieved_chunks: list[RetrievedChunk]
    sources: list[SourceReference]


class RAGEngine:
    """Coordinates ``Retriever`` and ``Generator`` to answer user questions."""

    def __init__(
        self,
        retriever: Retriever | None = None,
        generator: Generator | None = None,
    ) -> None:
        self.retriever = retriever if retriever is not None else Retriever()
        self.generator = generator if generator is not None else Generator()

    @staticmethod
    def _validate_question(question: str) -> str:
        if not isinstance(question, str):
            raise ValueError("Question must be a string.")

        cleaned = question.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty or whitespace.")

        return cleaned

    @staticmethod
    def _validate_top_k(top_k: int) -> None:
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise ValueError("top_k must be a positive integer.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

    @staticmethod
    def _extract_sources(chunks: list[Any]) -> list[SourceReference]:
        """Collect unique ``(source, page_number)`` pairs in first-seen order."""
        sources: list[SourceReference] = []
        seen: set[tuple[str, int | None]] = set()

        for chunk in chunks:
            if isinstance(chunk, dict):
                metadata = (
                    chunk.get("metadata")
                    if isinstance(chunk.get("metadata"), dict)
                    else {}
                )
                source = str(
                    chunk.get("source") or metadata.get("source") or ""
                ).strip()
                page_number = chunk.get("page_number", metadata.get("page_number"))
            else:
                source = str(getattr(chunk, "source", "") or "").strip()
                page_number = getattr(chunk, "page_number", None)

            if not source and page_number is None:
                continue

            key = (source, page_number)
            if key in seen:
                continue
            seen.add(key)
            sources.append(SourceReference(source=source, page_number=page_number))

        return sources

    def ask(
        self,
        question: str,
        top_k: int = 5,
        chat_history: list[dict[str, Any]] | None = None,
    ) -> RAGResponse:
        """Retrieve relevant PDF chunks and generate a grounded answer.

        Args:
            question: User's natural-language question.
            top_k: Maximum number of chunks to retrieve.
            chat_history: Optional conversation history list passed to Generator.

        Returns:
            ``RAGResponse`` containing question, answer, retrieved chunks, and
            deduplicated source/page references.

        Raises:
            ValueError: If ``question`` or ``top_k`` fails validation.
            RAGEngineError: If retrieval or generation fails.
        """
        cleaned_question = self._validate_question(question)
        self._validate_top_k(top_k)

        # 1. Retrieve relevant chunks from the vector store.
        try:
            retrieved_chunks = self.retriever.retrieve(
                query=cleaned_question,
                top_k=top_k,
            )
        except Exception as exc:
            raise RAGEngineError(f"Retrieval failed: {exc}") from exc

        # 2. Generate an answer (also runs when retrieved_chunks is empty so
        #    Generator handles the no-context case consistently).
        try:
            answer = self.generator.generate_answer(
                question=cleaned_question,
                retrieved_chunks=retrieved_chunks,
                chat_history=chat_history,
            )
        except Exception as exc:
            raise RAGEngineError(f"Answer generation failed: {exc}") from exc

        sources = self._extract_sources(retrieved_chunks)

        return RAGResponse(
            question=cleaned_question,
            answer=answer,
            retrieved_chunks=retrieved_chunks,
            sources=sources,
        )
