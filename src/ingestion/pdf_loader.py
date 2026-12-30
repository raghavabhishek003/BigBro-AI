"""PDF ingestion and text extraction using PyMuPDF.

This module loads PDFs from file paths or uploaded file-like objects, extracts
text page by page while preserving 1-indexed page numbers and document metadata,
and applies safe text normalization without modifying the original meaning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import BinaryIO, Union

import pymupdf

PDF_MAGIC_BYTES = b"%PDF-"
PDFSource = Union[str, Path, BinaryIO]

_HORIZONTAL_WHITESPACE_RE = re.compile(r"[ \t]+")
_EXCESSIVE_NEWLINES_RE = re.compile(r"\n{3,}")


class PDFLoadError(Exception):
    """Base exception raised when a PDF cannot be loaded or extracted."""

    error_code: str = "pdf_load_error"


class InvalidPDFError(PDFLoadError):
    """Raised when the input is missing, not a PDF, unreadable, or encrypted."""

    error_code: str = "invalid_pdf"


class CorruptedPDFError(PDFLoadError):
    """Raised when a PDF file appears corrupted or structurally invalid."""

    error_code: str = "corrupted_pdf"


class EmptyPDFError(PDFLoadError):
    """Raised when a PDF file is 0 bytes or contains no pages."""

    error_code: str = "empty_pdf"


class NoExtractableTextError(PDFLoadError):
    """Raised when a PDF opens cleanly but yields no readable text."""

    error_code: str = "no_extractable_text"


@dataclass(frozen=True)
class ExtractedPage:
    """Text extracted from a single PDF page."""

    page_number: int
    text: str
    source: str


@dataclass(frozen=True)
class LoadedPDF:
    """Structured result of loading and extracting a PDF document."""

    filename: str
    total_pages: int
    pages: list[ExtractedPage]
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def has_text(self) -> bool:
        """Return True if at least one page contains extractable text."""
        return bool(self.pages)

    @property
    def skipped_pages(self) -> int:
        """Return the number of pages that contained no extractable text."""
        return max(0, self.total_pages - len(self.pages))


@dataclass(frozen=True)
class PDFLoadResult:
    """Non-raising wrapper suitable for UI layers such as Streamlit."""

    document: LoadedPDF | None = None
    error: str | None = None
    error_code: str | None = None

    @property
    def success(self) -> bool:
        """Return True when extraction succeeded without errors."""
        return self.document is not None and self.error is None


def clean_text(raw_text: str) -> str:
    """Safely normalize whitespace and excessive blank lines.

    Preserves single line breaks, paragraph boundaries (one blank line),
    punctuation, numbers, and casing.
    """
    if not raw_text:
        return ""

    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\u00a0", " ")

    cleaned_lines = [
        _HORIZONTAL_WHITESPACE_RE.sub(" ", line).strip()
        for line in normalized.split("\n")
    ]
    joined = "\n".join(cleaned_lines)
    joined = _EXCESSIVE_NEWLINES_RE.sub("\n\n", joined)
    return joined.strip()


def extract_metadata(doc: pymupdf.Document) -> dict[str, str]:
    """Extract non-empty PDF metadata fields as clean strings."""
    raw_meta = doc.metadata or {}
    cleaned: dict[str, str] = {}
    for key, value in raw_meta.items():
        if value is None:
            continue
        text = str(value).strip()
        if text:
            cleaned[str(key)] = text
    return cleaned


def _validate_pdf_extension(filename: str) -> None:
    if not filename.lower().endswith(".pdf"):
        raise InvalidPDFError(
            f"Unsupported file type for '{filename}'. Only .pdf files are allowed."
        )


def _validate_pdf_bytes(raw_bytes: bytes, filename: str) -> None:
    if not raw_bytes:
        raise EmptyPDFError(f"The PDF file '{filename}' is empty (0 bytes).")
    if not raw_bytes.lstrip()[: len(PDF_MAGIC_BYTES)] == PDF_MAGIC_BYTES:
        raise InvalidPDFError(
            f"The file '{filename}' does not appear to be a valid PDF."
        )


def _read_source(
    source: PDFSource,
    filename: str | None = None,
) -> tuple[str, bytes]:
    """Resolve a path or uploaded binary stream into ``(filename, raw_bytes)``."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        resolved_name = Path(filename).name if filename else path.name
        if not path.exists():
            raise InvalidPDFError(f"PDF file not found: '{resolved_name}'.")
        if not path.is_file():
            raise InvalidPDFError(f"Path is not a file: '{resolved_name}'.")
        _validate_pdf_extension(resolved_name)
        try:
            raw_bytes = path.read_bytes()
        except OSError as exc:
            raise InvalidPDFError(
                f"Could not read PDF file '{resolved_name}': {exc}"
            ) from exc
        _validate_pdf_bytes(raw_bytes, resolved_name)
        return resolved_name, raw_bytes

    if callable(getattr(source, "read", None)):
        inferred_name = filename or getattr(source, "name", None) or "uploaded.pdf"
        resolved_name = Path(str(inferred_name)).name.strip() or "uploaded.pdf"
        _validate_pdf_extension(resolved_name)
        try:
            if callable(getattr(source, "seek", None)):
                source.seek(0)
            raw_data = source.read()
        except Exception as exc:
            raise InvalidPDFError(
                f"Could not read uploaded PDF '{resolved_name}': {exc}"
            ) from exc
        finally:
            if callable(getattr(source, "seek", None)):
                try:
                    source.seek(0)
                except Exception:
                    pass

        if not isinstance(raw_data, (bytes, bytearray)):
            raise InvalidPDFError(
                f"Uploaded source '{resolved_name}' did not return binary PDF data."
            )
        raw_bytes = bytes(raw_data)
        _validate_pdf_bytes(raw_bytes, resolved_name)
        return resolved_name, raw_bytes

    raise InvalidPDFError(
        "Unsupported PDF source. Provide a file path or a binary file-like object."
    )


def _extract_pages(doc: pymupdf.Document, filename: str) -> list[ExtractedPage]:
    """Extract and clean text from every page, keeping 1-indexed page numbers."""
    extracted: list[ExtractedPage] = []
    for page_index, page in enumerate(doc):
        raw_text = page.get_text("text")
        cleaned = clean_text(raw_text)
        if not cleaned:
            continue
        extracted.append(
            ExtractedPage(
                page_number=page_index + 1,
                text=cleaned,
                source=filename,
            )
        )
    return extracted


def load_pdf(
    source: PDFSource,
    *,
    filename: str | None = None,
) -> LoadedPDF:
    """Open a PDF and extract structured pages and metadata.

    Always closes the underlying PyMuPDF document, even if extraction fails.

    Raises:
        InvalidPDFError: Missing, unsupported, non-PDF, unreadable, or encrypted file.
        EmptyPDFError: 0-byte file or PDF with 0 pages.
        CorruptedPDFError: Structurally damaged PDF that PyMuPDF cannot parse.
        NoExtractableTextError: Valid PDF with no readable text (e.g., blank or scanned).
        PDFLoadError: Unexpected extraction error.
    """
    resolved_name, raw_bytes = _read_source(source, filename=filename)

    try:
        with pymupdf.open(stream=raw_bytes, filetype="pdf") as doc:
            if doc.needs_pass:
                raise InvalidPDFError(
                    f"The PDF '{resolved_name}' is password-protected and cannot be read."
                )

            total_pages = len(doc)
            if total_pages == 0:
                if getattr(doc, "is_repaired", False):
                    raise CorruptedPDFError(
                        f"The PDF '{resolved_name}' appears to be corrupted or unreadable."
                    )
                raise EmptyPDFError(
                    f"The PDF '{resolved_name}' contains no pages."
                )

            metadata = extract_metadata(doc)
            pages = _extract_pages(doc, resolved_name)
    except PDFLoadError:
        raise
    except pymupdf.EmptyFileError as exc:
        raise EmptyPDFError(
            f"The PDF file '{resolved_name}' is empty."
        ) from exc
    except pymupdf.FileDataError as exc:
        raise CorruptedPDFError(
            f"The PDF '{resolved_name}' appears to be corrupted or unreadable."
        ) from exc
    except Exception as exc:
        raise PDFLoadError(
            f"Failed to extract text from '{resolved_name}': {exc}"
        ) from exc

    if not pages:
        raise NoExtractableTextError(
            f"No extractable text was found in '{resolved_name}' "
            f"({total_pages} page{'s' if total_pages != 1 else ''}). "
            "The PDF may be blank or scanned."
        )

    return LoadedPDF(
        filename=resolved_name,
        total_pages=total_pages,
        pages=pages,
        metadata=metadata,
    )


def safe_load_pdf(
    source: PDFSource,
    *,
    filename: str | None = None,
) -> PDFLoadResult:
    """Load a PDF without raising exceptions, returning a structured result."""
    try:
        document = load_pdf(source, filename=filename)
        return PDFLoadResult(document=document)
    except PDFLoadError as exc:
        return PDFLoadResult(error=str(exc), error_code=exc.error_code)
    except Exception as exc:
        return PDFLoadResult(
            error=f"Unexpected error while processing PDF: {exc}",
            error_code="unexpected_error",
        )
