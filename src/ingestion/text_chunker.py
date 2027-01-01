
"""Text chunking for extracted PDF pages."""

from dataclasses import dataclass

from src.ingestion.pdf_loader import LoadedPDF


@dataclass(frozen=True)
class TextChunk:
    """A text chunk with its original PDF location."""

    chunk_id: str
    text: str
    source: str
    page_number: int
    chunk_index: int


class TextChunker:
    """Splits extracted PDF pages into overlapping text chunks."""

    def __init__(
        self,
        chunk_size: int = 1000,
        overlap: int = 200,
    ):
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
            raise ValueError("Chunk size must be an integer.")

        if isinstance(overlap, bool) or not isinstance(overlap, int):
            raise ValueError("Overlap must be an integer.")

        if chunk_size <= 0:
            raise ValueError("Chunk size must be greater than zero.")

        if overlap < 0:
            raise ValueError("Overlap cannot be negative.")

        if overlap >= chunk_size:
            raise ValueError("Overlap must be smaller than chunk size.")

        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_document(self, document: LoadedPDF) -> list[TextChunk]:
        """Split a loaded PDF into chunks while preserving page metadata."""

        if not isinstance(document, LoadedPDF):
            raise ValueError("Input must be a LoadedPDF object.")

        chunks = []
        step = self.chunk_size - self.overlap

        for page in document.pages:
            text = page.text.strip()

            if not text:
                continue

            start = 0
            chunk_index = 0

            while start < len(text):
                end = min(start + self.chunk_size, len(text))

                # Prefer ending at a word boundary when possible.
                if end < len(text):
                    boundary = text.rfind(" ", start, end)

                    if boundary > start:
                        end = boundary

                chunk_text = text[start:end].strip()

                if chunk_text:
                    chunk_id = (
                        f"{page.source}:page_{page.page_number}:"
                        f"chunk_{chunk_index}"
                    )

                    chunks.append(
                        TextChunk(
                            chunk_id=chunk_id,
                            text=chunk_text,
                            source=page.source,
                            page_number=page.page_number,
                            chunk_index=chunk_index,
                        )
                    )

                    chunk_index += 1

                if end >= len(text):
                    break

                start += step

        return chunks
