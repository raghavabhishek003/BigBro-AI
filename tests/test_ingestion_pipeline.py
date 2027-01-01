"""Automated tests for src/ingestion/ingestion_pipeline.py."""

from __future__ import annotations

import io
from pathlib import Path

import pymupdf
import pytest

from src.embeddings.embedder import EmbeddingGenerationError
from src.ingestion.ingestion_pipeline import (
    DuplicateDocumentError,
    IngestionPipeline,
    IngestionPipelineError,
    IngestionResult,
)
from src.ingestion.pdf_loader import EmptyPDFError, InvalidPDFError, NoExtractableTextError
from src.ingestion.text_chunker import TextChunker
from src.memory.vector_store import VectorStore, VectorStoreError


class FakeEmbedder:
    """Lightweight deterministic embedder that avoids downloading real models."""

    def __init__(self, dim: int = 4) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    def generate_embeddings(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        return [[float(idx + 1)] * self.dim for idx in range(len(texts))]


class FailingEmbedder:
    """Embedder stub that simulates an embedding generation failure."""

    def generate_embeddings(self, _texts: list[str]) -> list[list[float]]:
        raise EmbeddingGenerationError("Simulated embedding failure.")


class MismatchedEmbedder:
    """Embedder stub that returns the wrong number of embeddings."""

    def generate_embeddings(self, _texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3, 0.4]]


class FailingVectorStore:
    """VectorStore stub that simulates a ChromaDB storage failure."""

    def add_documents(self, **_kwargs) -> None:
        raise VectorStoreError("Simulated ChromaDB failure.")


class _NamedBytesIO(io.BytesIO):
    """BytesIO stand-in with a .name attribute like Streamlit's UploadedFile."""

    def __init__(self, name: str, data: bytes) -> None:
        super().__init__(data)
        self.name = name


def _create_pdf_bytes(pages_text: list[str]) -> bytes:
    """Create a temporary PDF document in memory for testing."""
    with pymupdf.open() as doc:
        for text in pages_text:
            page = doc.new_page()
            if text:
                page.insert_text((72, 72), text)
        return doc.tobytes()


@pytest.fixture
def vector_store(tmp_path: Path) -> VectorStore:
    """Provide an isolated temporary ChromaDB instance."""
    return VectorStore(
        persist_directory=str(tmp_path / "test_chroma_db"),
        collection_name="pipeline_test_collection",
    )


def test_successful_pdf_ingestion_and_result(
    tmp_path: Path,
    vector_store: VectorStore,
) -> None:
    pdf_path = tmp_path / "rag_notes.pdf"
    pdf_path.write_bytes(
        _create_pdf_bytes(
            [
                "Page one explains Retrieval Augmented Generation.",
                "Page two explains vector embeddings and ChromaDB.",
            ]
        )
    )

    chunker = TextChunker(chunk_size=100, overlap=20)
    embedder = FakeEmbedder(dim=4)
    pipeline = IngestionPipeline(
        chunker=chunker,
        embedder=embedder,
        vector_store=vector_store,
    )

    result = pipeline.ingest_pdf(pdf_path)

    assert isinstance(result, IngestionResult)
    assert result.filename == "rag_notes.pdf"
    assert result.total_pages == 2
    assert result.chunks_created == 2
    assert result.chunks_stored == 2
    assert vector_store.count() == 2
    assert len(embedder.calls) == 1
    assert len(embedder.calls[0]) == 2


def test_chunk_count_matches_chunker_output_for_long_pdf(
    tmp_path: Path,
    vector_store: VectorStore,
) -> None:
    long_text = " ".join(f"word{i}" for i in range(60))
    pdf_path = tmp_path / "long_notes.pdf"
    pdf_path.write_bytes(_create_pdf_bytes([long_text]))

    chunker = TextChunker(chunk_size=80, overlap=20)
    embedder = FakeEmbedder(dim=4)
    pipeline = IngestionPipeline(
        chunker=chunker,
        embedder=embedder,
        vector_store=vector_store,
    )

    result = pipeline.ingest_pdf(pdf_path)

    assert result.chunks_created > 1
    assert result.chunks_stored == result.chunks_created
    assert vector_store.count() == result.chunks_stored


def test_metadata_preservation_in_vector_store(
    tmp_path: Path,
    vector_store: VectorStore,
) -> None:
    page_one = " ".join(f"alpha{i}" for i in range(25))
    page_three = "Page three concise content."
    pdf_bytes = _create_pdf_bytes([page_one, "", page_three])
    stream = _NamedBytesIO("uploaded_notes.pdf", pdf_bytes)

    chunker = TextChunker(chunk_size=60, overlap=10)
    embedder = FakeEmbedder(dim=4)
    pipeline = IngestionPipeline(
        chunker=chunker,
        embedder=embedder,
        vector_store=vector_store,
    )

    result = pipeline.ingest_pdf(stream, filename="custom_name.pdf")

    assert result.filename == "custom_name.pdf"
    assert result.total_pages == 3

    stored = vector_store.search(
        query_embedding=[1.0, 1.0, 1.0, 1.0],
        n_results=result.chunks_stored,
    )
    assert len(stored) == result.chunks_stored

    metadatas = [item["metadata"] for item in stored]
    assert all(meta["source"] == "custom_name.pdf" for meta in metadatas)
    assert {meta["page_number"] for meta in metadatas} == {1, 3}

    page_one_indices = sorted(
        meta["chunk_index"] for meta in metadatas if meta["page_number"] == 1
    )
    assert page_one_indices == list(range(len(page_one_indices)))
    assert len(page_one_indices) > 1

    page_three_indices = [
        meta["chunk_index"] for meta in metadatas if meta["page_number"] == 3
    ]
    assert page_three_indices == [0]


def test_empty_pdf_raises_pipeline_error_without_storing(
    tmp_path: Path,
    vector_store: VectorStore,
) -> None:
    empty_path = tmp_path / "empty.pdf"
    empty_path.write_bytes(b"")

    pipeline = IngestionPipeline(
        chunker=TextChunker(),
        embedder=FakeEmbedder(),
        vector_store=vector_store,
    )

    with pytest.raises(IngestionPipelineError, match="no usable text") as exc_info:
        pipeline.ingest_pdf(empty_path)

    assert isinstance(exc_info.value.__cause__, EmptyPDFError)
    assert vector_store.count() == 0


def test_pdf_with_no_extractable_text_raises_pipeline_error(
    tmp_path: Path,
    vector_store: VectorStore,
) -> None:
    blank_pdf = tmp_path / "scanned.pdf"
    blank_pdf.write_bytes(_create_pdf_bytes(["", ""]))

    pipeline = IngestionPipeline(
        chunker=TextChunker(),
        embedder=FakeEmbedder(),
        vector_store=vector_store,
    )

    with pytest.raises(IngestionPipelineError, match="no usable text") as exc_info:
        pipeline.ingest_pdf(blank_pdf)

    assert isinstance(exc_info.value.__cause__, NoExtractableTextError)
    assert vector_store.count() == 0


def test_embedding_generation_failure_raises_pipeline_error(
    tmp_path: Path,
    vector_store: VectorStore,
) -> None:
    pdf_path = tmp_path / "notes.pdf"
    pdf_path.write_bytes(_create_pdf_bytes(["Valid PDF content."]))

    pipeline = IngestionPipeline(
        chunker=TextChunker(),
        embedder=FailingEmbedder(),
        vector_store=vector_store,
    )

    with pytest.raises(IngestionPipelineError, match="Failed to generate embeddings") as exc_info:
        pipeline.ingest_pdf(pdf_path)

    assert isinstance(exc_info.value.__cause__, EmbeddingGenerationError)
    assert vector_store.count() == 0


def test_mismatched_embedding_count_raises_pipeline_error(
    tmp_path: Path,
    vector_store: VectorStore,
) -> None:
    pdf_path = tmp_path / "two_pages.pdf"
    pdf_path.write_bytes(_create_pdf_bytes(["Page one.", "Page two."]))

    pipeline = IngestionPipeline(
        chunker=TextChunker(),
        embedder=MismatchedEmbedder(),
        vector_store=vector_store,
    )

    with pytest.raises(IngestionPipelineError, match="does not match"):
        pipeline.ingest_pdf(pdf_path)

    assert vector_store.count() == 0


def test_vector_store_failure_raises_pipeline_error(tmp_path: Path) -> None:
    pdf_path = tmp_path / "notes.pdf"
    pdf_path.write_bytes(_create_pdf_bytes(["Valid PDF content."]))

    pipeline = IngestionPipeline(
        chunker=TextChunker(),
        embedder=FakeEmbedder(),
        vector_store=FailingVectorStore(),
    )

    with pytest.raises(IngestionPipelineError, match="Failed to store chunks") as exc_info:
        pipeline.ingest_pdf(pdf_path)

    assert isinstance(exc_info.value.__cause__, VectorStoreError)


def test_invalid_inputs_raise_pipeline_error(
    tmp_path: Path,
    vector_store: VectorStore,
) -> None:
    pipeline = IngestionPipeline(
        chunker=TextChunker(),
        embedder=FakeEmbedder(),
        vector_store=vector_store,
    )

    with pytest.raises(IngestionPipelineError, match="cannot be None"):
        pipeline.ingest_pdf(None)  # type: ignore[arg-type]

    valid_pdf = tmp_path / "valid.pdf"
    valid_pdf.write_bytes(_create_pdf_bytes(["Some text."]))
    with pytest.raises(IngestionPipelineError, match="non-empty string"):
        pipeline.ingest_pdf(valid_pdf, filename="   ")

    with pytest.raises(IngestionPipelineError, match="Failed to load PDF") as exc_info:
        pipeline.ingest_pdf(tmp_path / "missing.pdf")

    assert isinstance(exc_info.value.__cause__, InvalidPDFError)
    assert vector_store.count() == 0


def test_zero_chunks_returns_zero_counts_without_embedding(
    tmp_path: Path,
    vector_store: VectorStore,
) -> None:
    class EmptyChunker:
        def chunk_document(self, _document) -> list:
            return []

    pdf_path = tmp_path / "notes.pdf"
    pdf_path.write_bytes(_create_pdf_bytes(["Some text."]))

    embedder = FakeEmbedder()
    pipeline = IngestionPipeline(
        chunker=EmptyChunker(),
        embedder=embedder,
        vector_store=vector_store,
    )

    result = pipeline.ingest_pdf(pdf_path)

    assert result == IngestionResult(
        filename="notes.pdf",
        total_pages=1,
        chunks_created=0,
        chunks_stored=0,
    )
    assert embedder.calls == []
    assert vector_store.count() == 0


def test_duplicate_document_raises_duplicate_error(
    tmp_path: Path,
    vector_store: VectorStore,
) -> None:
    pdf_path = tmp_path / "repeat.pdf"
    pdf_path.write_bytes(_create_pdf_bytes(["Repeated lecture notes."]))

    embedder = FakeEmbedder(dim=4)
    pipeline = IngestionPipeline(
        chunker=TextChunker(chunk_size=100, overlap=20),
        embedder=embedder,
        vector_store=vector_store,
    )

    first = pipeline.ingest_pdf(pdf_path)
    assert first.chunks_stored == 1
    assert vector_store.count() == 1

    with pytest.raises(DuplicateDocumentError, match="already has 1 matching chunk"):
        pipeline.ingest_pdf(pdf_path)

    # Embedder must not be called again and count stays unchanged.
    assert len(embedder.calls) == 1
    assert vector_store.count() == 1
