
import pytest

from src.ingestion.pdf_loader import ExtractedPage, LoadedPDF
from src.ingestion.text_chunker import TextChunker, TextChunk


@pytest.fixture
def sample_document():
    return LoadedPDF(
        filename="AI_notes.pdf",
        total_pages=2,
        pages=[
            ExtractedPage(
                page_number=1,
                text="A" * 150,
                source="AI_notes.pdf",
            ),
            ExtractedPage(
                page_number=2,
                text="B" * 100,
                source="AI_notes.pdf",
            ),
        ],
    )


def test_chunker_initialization():
    chunker = TextChunker(chunk_size=100, overlap=20)

    assert chunker.chunk_size == 100
    assert chunker.overlap == 20


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        TextChunker(chunk_size=0)


def test_negative_overlap():
    with pytest.raises(ValueError):
        TextChunker(chunk_size=100, overlap=-1)


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        TextChunker(chunk_size=100, overlap=100)


def test_non_integer_configuration():
    with pytest.raises(ValueError):
        TextChunker(chunk_size=100.5)


def test_chunk_document(sample_document):
    chunker = TextChunker(chunk_size=100, overlap=20)

    chunks = chunker.chunk_document(sample_document)

    assert len(chunks) == 3
    assert all(isinstance(chunk, TextChunk) for chunk in chunks)


def test_chunk_size_is_respected(sample_document):
    chunker = TextChunker(chunk_size=100, overlap=20)

    chunks = chunker.chunk_document(sample_document)

    assert all(len(chunk.text) <= 100 for chunk in chunks)


def test_page_metadata_is_preserved(sample_document):
    chunker = TextChunker(chunk_size=100, overlap=20)

    chunks = chunker.chunk_document(sample_document)

    assert chunks[0].page_number == 1
    assert chunks[-1].page_number == 2
    assert all(chunk.source == "AI_notes.pdf" for chunk in chunks)


def test_chunk_ids_are_unique(sample_document):
    chunker = TextChunker(chunk_size=100, overlap=20)

    chunks = chunker.chunk_document(sample_document)

    ids = [chunk.chunk_id for chunk in chunks]

    assert len(ids) == len(set(ids))


def test_invalid_document():
    chunker = TextChunker()

    with pytest.raises(ValueError):
        chunker.chunk_document("This is not a PDF document")


def test_empty_page_text():
    document = LoadedPDF(
        filename="empty.pdf",
        total_pages=1,
        pages=[
            ExtractedPage(
                page_number=1,
                text="   ",
                source="empty.pdf",
            )
        ],
    )

    chunks = TextChunker().chunk_document(document)

    assert chunks == []
