"""Automated tests for src/ingestion/pdf_loader.py."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pymupdf
import pytest

from src.ingestion.pdf_loader import (
    CorruptedPDFError,
    EmptyPDFError,
    InvalidPDFError,
    NoExtractableTextError,
    PDFLoadError,
    clean_text,
    load_pdf,
    safe_load_pdf,
)


def _create_pdf_bytes(
    pages_text: list[str],
    metadata: dict[str, str] | None = None,
) -> bytes:
    """Generate a temporary PDF in memory for testing."""
    with pymupdf.open() as doc:
        if metadata:
            doc.set_metadata(metadata)
        for text in pages_text:
            page = doc.new_page()
            if text:
                page.insert_text((72, 72), text)
        return doc.tobytes()


class _NamedBytesIO(io.BytesIO):
    """BytesIO stand-in with a .name attribute like Streamlit's UploadedFile."""

    def __init__(self, name: str, data: bytes) -> None:
        super().__init__(data)
        self.name = name


# --- Text normalization ---


def test_clean_text_normalizes_whitespace_and_preserves_paragraphs() -> None:
    raw = "  Hello\t\tworld\u00a0!\r\n\r\n\r\n\r\n  Paragraph   two.  \r\nLine 2\t  "
    assert clean_text(raw) == "Hello world !\n\nParagraph two.\nLine 2"


def test_clean_text_handles_empty_and_whitespace_only_input() -> None:
    assert clean_text("") == ""
    assert clean_text("   \n\n\t  ") == ""


# --- Successful multi-page extraction & metadata ---


def test_load_pdf_from_path_extracts_multipage_text_and_metadata(tmp_path: Path) -> None:
    pdf_path = tmp_path / "study_notes.pdf"
    pdf_bytes = _create_pdf_bytes(
        pages_text=[
            "Page one introduces RAG.",
            "",  # blank page should be skipped without shifting page 3's number
            "Page three explains PyMuPDF.",
        ],
        metadata={
            "title": "BigBro-AI Notes",
            "author": "Test Author",
            "subject": "Day 2 Ingestion",
        },
    )
    pdf_path.write_bytes(pdf_bytes)

    loaded = load_pdf(pdf_path)

    assert loaded.filename == "study_notes.pdf"
    assert loaded.total_pages == 3
    assert loaded.has_text is True
    assert loaded.skipped_pages == 1
    assert len(loaded.pages) == 2

    assert loaded.pages[0].page_number == 1
    assert "Page one introduces RAG." in loaded.pages[0].text
    assert loaded.pages[0].source == "study_notes.pdf"

    assert loaded.pages[1].page_number == 3
    assert "Page three explains PyMuPDF." in loaded.pages[1].text
    assert loaded.pages[1].source == "study_notes.pdf"

    assert loaded.metadata.get("title") == "BigBro-AI Notes"
    assert loaded.metadata.get("author") == "Test Author"
    assert loaded.metadata.get("subject") == "Day 2 Ingestion"
    # Empty metadata fields should be omitted.
    assert all(bool(value.strip()) for value in loaded.metadata.values())


def test_load_pdf_from_uploaded_stream_resets_cursor() -> None:
    pdf_bytes = _create_pdf_bytes(["First page content.", "Second page content."])
    stream = _NamedBytesIO("uploaded_lecture.pdf", pdf_bytes)
    stream.seek(10)  # simulate a previously read stream

    loaded = load_pdf(stream)

    assert loaded.filename == "uploaded_lecture.pdf"
    assert loaded.total_pages == 2
    assert [p.page_number for p in loaded.pages] == [1, 2]
    assert [p.source for p in loaded.pages] == [
        "uploaded_lecture.pdf",
        "uploaded_lecture.pdf",
    ]
    assert stream.tell() == 0


# --- Empty & no-extractable-text PDFs ---


def test_load_pdf_rejects_empty_file(tmp_path: Path) -> None:
    empty_path = tmp_path / "empty.pdf"
    empty_path.write_bytes(b"")

    with pytest.raises(EmptyPDFError, match="empty"):
        load_pdf(empty_path)


def test_load_pdf_rejects_empty_stream() -> None:
    with pytest.raises(EmptyPDFError, match="empty"):
        load_pdf(_NamedBytesIO("empty.pdf", b""))


def test_load_pdf_rejects_pdf_with_no_extractable_text(tmp_path: Path) -> None:
    blank_pdf_path = tmp_path / "scanned_or_blank.pdf"
    blank_pdf_path.write_bytes(_create_pdf_bytes(["", ""]))

    with pytest.raises(NoExtractableTextError, match="No extractable text"):
        load_pdf(blank_pdf_path)


# --- Invalid & corrupted PDFs ---


def test_load_pdf_rejects_missing_path(tmp_path: Path) -> None:
    with pytest.raises(InvalidPDFError, match="not found"):
        load_pdf(tmp_path / "does_not_exist.pdf")


def test_load_pdf_rejects_non_pdf_extension(tmp_path: Path) -> None:
    txt_path = tmp_path / "notes.txt"
    txt_path.write_bytes(_create_pdf_bytes(["Hello"]))

    with pytest.raises(InvalidPDFError, match="Only .pdf files"):
        load_pdf(txt_path)


def test_load_pdf_rejects_non_pdf_bytes_with_pdf_extension(tmp_path: Path) -> None:
    fake_path = tmp_path / "fake.pdf"
    fake_path.write_bytes(b"This is plain text, not a PDF.")

    with pytest.raises(InvalidPDFError, match="does not appear to be a valid PDF"):
        load_pdf(fake_path)


@pytest.mark.parametrize(
    "corrupt_bytes",
    [
        b"%PDF-1.7\nbroken content",  # triggers PyMuPDF FileDataError
        b"%PDF-1.7\n1 0 obj\n<<<corrupted bytes>>>\n%%EOF",  # repaired to 0 pages
    ],
)
def test_load_pdf_rejects_corrupted_pdf(tmp_path: Path, corrupt_bytes: bytes) -> None:
    corrupt_path = tmp_path / "corrupt.pdf"
    corrupt_path.write_bytes(corrupt_bytes)

    with pytest.raises(CorruptedPDFError, match="corrupted"):
        load_pdf(corrupt_path)


def test_load_pdf_rejects_unsupported_source_type() -> None:
    with pytest.raises(InvalidPDFError, match="Unsupported PDF source"):
        load_pdf(12345)  # type: ignore[arg-type]


# --- safe_load_pdf wrapper ---


def test_safe_load_pdf_returns_structured_success(tmp_path: Path) -> None:
    pdf_path = tmp_path / "valid.pdf"
    pdf_path.write_bytes(_create_pdf_bytes(["Safe wrapper works."]))

    result = safe_load_pdf(pdf_path)

    assert result.success is True
    assert result.error is None
    assert result.error_code is None
    assert result.document is not None
    assert result.document.filename == "valid.pdf"


def test_safe_load_pdf_returns_structured_error_without_raising(tmp_path: Path) -> None:
    corrupt_path = tmp_path / "broken.pdf"
    corrupt_path.write_bytes(b"%PDF-1.7\nbroken content")

    result = safe_load_pdf(corrupt_path)

    assert result.success is False
    assert result.document is None
    assert result.error is not None
    assert result.error_code == "corrupted_pdf"


# --- Resource cleanup ---


def test_load_pdf_closes_document_on_success(monkeypatch: pytest.MonkeyPatch) -> None:
    opened_docs: list[pymupdf.Document] = []
    real_open = pymupdf.open

    def tracking_open(*args: Any, **kwargs: Any) -> pymupdf.Document:
        doc = real_open(*args, **kwargs)
        opened_docs.append(doc)
        return doc

    monkeypatch.setattr(pymupdf, "open", tracking_open)

    pdf_bytes = _create_pdf_bytes(["Check cleanup on success."])
    opened_docs.clear()  # ignore helper's own doc

    loaded = load_pdf(_NamedBytesIO("cleanup.pdf", pdf_bytes))

    assert loaded.has_text is True
    assert len(opened_docs) == 1
    assert opened_docs[0].is_closed is True


def test_load_pdf_closes_document_on_extraction_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened_docs: list[pymupdf.Document] = []
    real_open = pymupdf.open

    def tracking_open(*args: Any, **kwargs: Any) -> pymupdf.Document:
        doc = real_open(*args, **kwargs)
        opened_docs.append(doc)
        return doc

    def failing_extract(*_args: Any, **_kwargs: Any) -> list[Any]:
        raise RuntimeError("boom during extraction")

    pdf_bytes = _create_pdf_bytes(["Page text."])
    monkeypatch.setattr(pymupdf, "open", tracking_open)
    monkeypatch.setattr("src.ingestion.pdf_loader._extract_pages", failing_extract)

    with pytest.raises(PDFLoadError, match="boom during extraction"):
        load_pdf(_NamedBytesIO("cleanup_err.pdf", pdf_bytes))

    assert len(opened_docs) == 1
    assert opened_docs[0].is_closed is True
