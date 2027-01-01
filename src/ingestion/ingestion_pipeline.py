"""End-to-end PDF ingestion pipeline for BigBro-AI.

Connects the existing components without duplicating their logic:
PDF Loader -> Text Chunker -> Embedder -> ChromaDB Vector Store.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.embeddings.embedder import Embedder
from src.ingestion.pdf_loader import (
    EmptyPDFError,
    NoExtractableTextError,
    PDFLoadError,
    PDFSource,
    load_pdf,
)
from src.ingestion.text_chunker import TextChunk, TextChunker
from src.memory.vector_store import VectorStore


class IngestionPipelineError(Exception):
    """Raised when any stage of the PDF ingestion pipeline fails."""


class DuplicateDocumentError(IngestionPipelineError):
    """Raised when matching chunk IDs already exist in the vector store."""


@dataclass(frozen=True)
class IngestionResult:
    """Summary returned after ingesting a PDF document."""

    filename: str
    total_pages: int
    chunks_created: int
    chunks_stored: int


class IngestionPipeline:
    """Coordinates PDF loading, chunking, embedding, and vector storage."""

    def __init__(
        self,
        chunker: TextChunker | None = None,
        embedder: Embedder | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        self.chunker = chunker if chunker is not None else TextChunker()
        self.embedder = embedder if embedder is not None else Embedder()
        self.vector_store = (
            vector_store if vector_store is not None else VectorStore()
        )

    @staticmethod
    def _build_metadatas(chunks: list[TextChunk]) -> list[dict[str, str | int]]:
        """Build ChromaDB-compatible metadata dictionaries for each chunk."""
        return [
            {
                "source": chunk.source,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
            }
            for chunk in chunks
        ]

    def ingest_pdf(
        self,
        source: PDFSource,
        filename: str | None = None,
    ) -> IngestionResult:
        """Run the full ingestion pipeline for a single PDF document.

        Args:
            source: File path (str or Path) or binary file-like PDF object.
            filename: Optional explicit filename to associate with extracted chunks.

        Returns:
            IngestionResult summarizing the processed document and stored chunks.

        Raises:
            IngestionPipelineError: If validation, loading, chunking, embedding,
                or vector storage fails.
        """
        if source is None:
            raise IngestionPipelineError("PDF source cannot be None.")

        if filename is not None and (
            not isinstance(filename, str) or not filename.strip()
        ):
            raise IngestionPipelineError("Filename must be a non-empty string.")

        # 1. Load and extract text from the PDF.
        try:
            document = load_pdf(source, filename=filename)
        except (EmptyPDFError, NoExtractableTextError) as exc:
            raise IngestionPipelineError(
                f"Cannot ingest PDF because it contains no usable text: {exc}"
            ) from exc
        except PDFLoadError as exc:
            raise IngestionPipelineError(
                f"Failed to load PDF: {exc}"
            ) from exc
        except Exception as exc:
            raise IngestionPipelineError(
                f"Unexpected error while loading PDF: {exc}"
            ) from exc

        # 2. Split extracted pages into overlapping text chunks.
        try:
            chunks = self.chunker.chunk_document(document)
        except Exception as exc:
            raise IngestionPipelineError(
                f"Failed to chunk PDF '{document.filename}': {exc}"
            ) from exc

        if not chunks:
            return IngestionResult(
                filename=document.filename,
                total_pages=document.total_pages,
                chunks_created=0,
                chunks_stored=0,
            )

        # 3. Check for duplicate chunk IDs before embedding/storing.
        ids = [chunk.chunk_id for chunk in chunks]
        get_existing_ids = getattr(self.vector_store, "get_existing_ids", None)
        if callable(get_existing_ids):
            try:
                existing_ids = get_existing_ids(ids)
            except Exception as exc:
                raise IngestionPipelineError(
                    f"Failed to check existing chunks for '{document.filename}': {exc}"
                ) from exc

            if existing_ids:
                raise DuplicateDocumentError(
                    f"'{document.filename}' already has {len(existing_ids)} "
                    f"matching chunk(s) in the database. Skipping duplicate upload "
                    "to avoid silent overwrites or mixed chunks."
                )

        # 4. Generate embeddings for every chunk.
        texts = [chunk.text for chunk in chunks]
        try:
            embeddings = self.embedder.generate_embeddings(texts)
        except Exception as exc:
            raise IngestionPipelineError(
                f"Failed to generate embeddings for '{document.filename}': {exc}"
            ) from exc

        if len(embeddings) != len(chunks):
            raise IngestionPipelineError(
                f"Embedding count ({len(embeddings)}) does not match "
                f"chunk count ({len(chunks)}) for '{document.filename}'."
            )

        # 5. Store chunks, embeddings, and metadata in ChromaDB.
        metadatas = self._build_metadatas(chunks)
        try:
            self.vector_store.add_documents(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
            )
        except Exception as exc:
            raise IngestionPipelineError(
                f"Failed to store chunks for '{document.filename}': {exc}"
            ) from exc

        return IngestionResult(
            filename=document.filename,
            total_pages=document.total_pages,
            chunks_created=len(chunks),
            chunks_stored=len(chunks),
        )
