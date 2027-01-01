"""Unit tests for sidebar PDF validation and formatting helpers."""

from __future__ import annotations

import io
from typing import Any

import pytest

from app.components.sidebar import (
    MAX_FILE_SIZE_BYTES,
    MAX_FILE_SIZE_MB,
    _validate_pdf_file,
    compute_file_fingerprint,
    format_file_size,
    ingest_uploaded_file,
    process_uploaded_files,
)
from src.ingestion.ingestion_pipeline import (
    DuplicateDocumentError,
    IngestionPipelineError,
    IngestionResult,
)


class FakeUploadedFile(io.BytesIO):
    """Minimal stand-in matching the interface used by sidebar validators."""

    def __init__(self, name: str, data: bytes, size: int | None = None) -> None:
        super().__init__(data)
        self.name = name
        self.size = len(data) if size is None else size


class UnreadableFile:
    """Stand-in whose read() method raises an OSError."""

    def __init__(self, name: str = "broken.pdf", size: int = 128) -> None:
        self.name = name
        self.size = size

    def read(self, _n: int = -1) -> bytes:
        raise OSError("Simulated read failure")

    def seek(self, _offset: int) -> int:
        return 0


# --- File-size formatting ---


@pytest.mark.parametrize(
    ("size_bytes", "expected"),
    [
        (-100, "0 B"),
        (0, "0 B"),
        (512, "512 B"),
        (1023, "1023 B"),
        (1024, "1.00 KB"),
        (1536, "1.50 KB"),
        (1024 * 1024, "1.00 MB"),
        (2 * 1024 * 1024 + 512 * 1024, "2.50 MB"),
        (1024**3, "1.00 GB"),
        (5 * 1024**3, "5.00 GB"),
    ],
)
def test_format_file_size(size_bytes: int, expected: str) -> None:
    assert format_file_size(size_bytes) == expected


# --- Single PDF validation ---


def test_validate_pdf_accepts_valid_pdf_and_resets_pointer() -> None:
    payload = b"%PDF-1.7\nhello world"
    fake_file = FakeUploadedFile("Lecture_Notes.pdf", payload)

    metadata, error = _validate_pdf_file(fake_file)

    assert error is None
    assert metadata == {
        "name": "Lecture_Notes.pdf",
        "size": len(payload),
        "size_label": f"{len(payload)} B",
    }
    assert fake_file.tell() == 0


def test_validate_pdf_accepts_uppercase_extension_and_exact_size_limit() -> None:
    fake_file = FakeUploadedFile("SLIDES.PDF", b"%PDF-1.4\n", size=MAX_FILE_SIZE_BYTES)

    metadata, error = _validate_pdf_file(fake_file)

    assert error is None
    assert metadata is not None
    assert metadata["name"] == "SLIDES.PDF"
    assert metadata["size"] == MAX_FILE_SIZE_BYTES
    assert metadata["size_label"] == f"{MAX_FILE_SIZE_MB}.00 MB"


def test_validate_pdf_rejects_empty_filename() -> None:
    metadata, error = _validate_pdf_file(FakeUploadedFile("   ", b"%PDF-1.7"))

    assert metadata is None
    assert error == "File has no valid name."


@pytest.mark.parametrize("filename", ["notes.txt", "report.docx", "script.pdf.exe"])
def test_validate_pdf_rejects_non_pdf_extension(filename: str) -> None:
    metadata, error = _validate_pdf_file(FakeUploadedFile(filename, b"%PDF-1.7"))

    assert metadata is None
    assert error == "Only .pdf files are supported."


def test_validate_pdf_rejects_missing_size() -> None:
    fake_file = FakeUploadedFile("unknown.pdf", b"%PDF-1.7")
    fake_file.size = None  # type: ignore[assignment]

    metadata, error = _validate_pdf_file(fake_file)

    assert metadata is None
    assert error == "Could not determine file size."


def test_validate_pdf_rejects_empty_pdf() -> None:
    metadata, error = _validate_pdf_file(FakeUploadedFile("empty.pdf", b""))

    assert metadata is None
    assert error == "File is empty (0 B)."


def test_validate_pdf_rejects_oversized_pdf() -> None:
    fake_file = FakeUploadedFile(
        "huge.pdf",
        b"%PDF-1.7\n",
        size=MAX_FILE_SIZE_BYTES + 1,
    )

    metadata, error = _validate_pdf_file(fake_file)

    assert metadata is None
    assert error == f"Exceeds the {MAX_FILE_SIZE_MB} MB upload limit."


@pytest.mark.parametrize("bad_content", [b"plain text pretending to be pdf", b"%PDF"])
def test_validate_pdf_rejects_invalid_pdf_header(bad_content: bytes) -> None:
    metadata, error = _validate_pdf_file(FakeUploadedFile("fake.pdf", bad_content))

    assert metadata is None
    assert error == "File content does not appear to be a valid PDF."


def test_validate_pdf_handles_unreadable_file_gracefully() -> None:
    metadata, error = _validate_pdf_file(UnreadableFile())

    assert metadata is None
    assert error == "Could not read file header safely."


# --- Batch processing & deduplication ---


@pytest.mark.parametrize("empty_input", [None, []])
def test_process_uploaded_files_handles_empty_input(empty_input: list[Any] | None) -> None:
    valid, rejected = process_uploaded_files(empty_input)

    assert valid == []
    assert rejected == []


def test_process_uploaded_files_deduplicates_matching_name_and_size() -> None:
    files = [
        FakeUploadedFile("notes.pdf", b"%PDF-1.7\nsame"),
        FakeUploadedFile("notes.pdf", b"%PDF-1.7\nsame"),  # exact duplicate
        FakeUploadedFile("notes.pdf", b"%PDF-1.7\ndifferent size"),  # same name, diff size
        FakeUploadedFile("copy.pdf", b"%PDF-1.7\nsame"),  # diff name, same size
    ]

    valid, rejected = process_uploaded_files(files)

    assert rejected == []
    assert [doc["name"] for doc in valid] == ["notes.pdf", "notes.pdf", "copy.pdf"]
    assert len(valid) == 3


def test_process_uploaded_files_separates_valid_and_rejected_items() -> None:
    files = [
        FakeUploadedFile("good.pdf", b"%PDF-1.7\ncontent"),
        FakeUploadedFile("empty.pdf", b""),
        FakeUploadedFile("fake.pdf", b"not a pdf"),
        FakeUploadedFile("readme.md", b"%PDF-1.7\ncontent"),
        FakeUploadedFile("big.pdf", b"%PDF-1.7\n", size=MAX_FILE_SIZE_BYTES + 1),
        FakeUploadedFile("", b"%PDF-1.7\ncontent"),
    ]

    valid, rejected = process_uploaded_files(files)

    assert [doc["name"] for doc in valid] == ["good.pdf"]
    assert len(rejected) == 5
    rejected_by_name = {item["name"]: item["reason"] for item in rejected}
    assert rejected_by_name["empty.pdf"] == "File is empty (0 B)."
    assert rejected_by_name["fake.pdf"] == "File content does not appear to be a valid PDF."
    assert rejected_by_name["readme.md"] == "Only .pdf files are supported."
    assert rejected_by_name["big.pdf"] == f"Exceeds the {MAX_FILE_SIZE_MB} MB upload limit."
    assert rejected_by_name["Unnamed file"] == "File has no valid name."


# --- Fingerprinting & rerun-safe ingestion ---


def test_compute_file_fingerprint_is_stable_and_resets_cursor() -> None:
    payload = b"%PDF-1.7\nhello world"
    file_a = FakeUploadedFile("notes.pdf", payload)
    file_b = FakeUploadedFile("notes.pdf", payload)
    file_c = FakeUploadedFile("other.pdf", payload)

    fp_a = compute_file_fingerprint(file_a, filename="notes.pdf")
    fp_b = compute_file_fingerprint(file_b, filename="notes.pdf")
    fp_c = compute_file_fingerprint(file_c, filename="other.pdf")

    assert fp_a == fp_b
    assert fp_a != fp_c
    assert file_a.tell() == 0


def test_ingest_uploaded_file_runs_once_and_skips_on_rerun() -> None:
    class FakePipeline:
        def __init__(self) -> None:
            self.calls = 0

        def ingest_pdf(self, _source: Any, filename: str | None = None) -> IngestionResult:
            self.calls += 1
            return IngestionResult(
                filename=filename or "notes.pdf",
                total_pages=2,
                chunks_created=5,
                chunks_stored=5,
            )

    pipeline = FakePipeline()
    records: dict[str, dict[str, Any]] = {}
    uploaded = FakeUploadedFile("notes.pdf", b"%PDF-1.7\ncontent")
    fp = compute_file_fingerprint(uploaded, filename="notes.pdf")

    first_record, is_new_first = ingest_uploaded_file(
        uploaded, "notes.pdf", fp, records, lambda: pipeline
    )
    second_record, is_new_second = ingest_uploaded_file(
        uploaded, "notes.pdf", fp, records, lambda: pipeline
    )

    assert is_new_first is True
    assert is_new_second is False
    assert pipeline.calls == 1
    assert first_record == second_record
    assert first_record["status"] == "ingested"
    assert first_record["pages"] == 2
    assert first_record["chunks_stored"] == 5


def test_ingest_uploaded_file_marks_duplicate_and_errors() -> None:
    class DupPipeline:
        def ingest_pdf(self, _source: Any, filename: str | None = None) -> IngestionResult:
            raise DuplicateDocumentError(f"'{filename}' already exists.")

    class ErrPipeline:
        def ingest_pdf(self, _source: Any, filename: str | None = None) -> IngestionResult:
            raise IngestionPipelineError("Corrupted PDF.")

    records: dict[str, dict[str, Any]] = {}
    dup_rec, dup_new = ingest_uploaded_file(
        FakeUploadedFile("dup.pdf", b"%PDF-1.7\na"),
        "dup.pdf",
        "fp_dup",
        records,
        DupPipeline,
    )
    err_rec, err_new = ingest_uploaded_file(
        FakeUploadedFile("bad.pdf", b"%PDF-1.7\nb"),
        "bad.pdf",
        "fp_err",
        records,
        ErrPipeline,
    )

    assert dup_new is True
    assert dup_rec["status"] == "duplicate"
    assert "already exists" in dup_rec["message"]
    assert err_new is True
    assert err_rec["status"] == "error"
    assert "Corrupted PDF" in err_rec["message"]
