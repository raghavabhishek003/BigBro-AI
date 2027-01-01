"""Sidebar UI component for BigBro-AI: PDF upload, ingestion, and status."""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import html
from typing import Any

import streamlit as st

from src.ingestion.ingestion_pipeline import (
    DuplicateDocumentError,
    IngestionPipelineError,
)

MAX_FILE_SIZE_MB = 25
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
PDF_MAGIC_BYTES = b"%PDF-"


def format_file_size(size_bytes: int) -> str:
    """Format a byte count into a human-readable string."""
    if size_bytes < 0:
        return "0 B"
    units = ("B", "KB", "MB", "GB")
    size = float(size_bytes)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            if unit == "B":
                return f"{int(size)} {unit}"
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size_bytes} B"


def _validate_pdf_file(uploaded_file: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Validate an uploaded PDF file before ingestion.

    Returns ``(metadata, None)`` when valid, or ``(None, reason)`` when invalid.
    """
    filename = (getattr(uploaded_file, "name", "") or "").strip()
    if not filename:
        return None, "File has no valid name."

    if not filename.lower().endswith(".pdf"):
        return None, "Only .pdf files are supported."

    size_bytes = getattr(uploaded_file, "size", None)
    if size_bytes is None:
        return None, "Could not determine file size."
    if size_bytes == 0:
        return None, "File is empty (0 B)."
    if size_bytes > MAX_FILE_SIZE_BYTES:
        return None, f"Exceeds the {MAX_FILE_SIZE_MB} MB upload limit."

    try:
        header = uploaded_file.read(len(PDF_MAGIC_BYTES))
        uploaded_file.seek(0)
    except Exception:
        return None, "Could not read file header safely."

    if header != PDF_MAGIC_BYTES:
        return None, "File content does not appear to be a valid PDF."

    return {
        "name": filename,
        "size": size_bytes,
        "size_label": format_file_size(size_bytes),
    }, None


def process_uploaded_files(
    uploaded_files: list[Any] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Validate and deduplicate uploaded PDF files."""
    if not uploaded_files:
        return [], []

    valid_docs: list[dict[str, Any]] = []
    rejected_docs: list[dict[str, str]] = []
    seen: set[tuple[str, int]] = set()

    for file_obj in uploaded_files:
        metadata, error_reason = _validate_pdf_file(file_obj)
        if error_reason is not None or metadata is None:
            rejected_name = (getattr(file_obj, "name", "") or "Unnamed file").strip()
            rejected_docs.append(
                {
                    "name": rejected_name,
                    "reason": error_reason or "Invalid PDF file.",
                }
            )
            continue

        dedup_key = (metadata["name"], metadata["size"])
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        valid_docs.append(metadata)

    return valid_docs, rejected_docs


def compute_file_fingerprint(uploaded_file: Any, filename: str = "") -> str:
    """Build a stable SHA-256 fingerprint combining filename and file bytes."""
    hasher = hashlib.sha256()
    hasher.update(filename.encode("utf-8"))
    hasher.update(b"\0")
    try:
        if callable(getattr(uploaded_file, "seek", None)):
            uploaded_file.seek(0)
        data = uploaded_file.read()
    finally:
        if callable(getattr(uploaded_file, "seek", None)):
            try:
                uploaded_file.seek(0)
            except Exception:
                pass
    hasher.update(data)
    return hasher.hexdigest()


def ingest_uploaded_file(
    uploaded_file: Any,
    filename: str,
    fingerprint: str,
    ingestion_records: dict[str, dict[str, Any]],
    get_pipeline: Callable[[], Any],
) -> tuple[dict[str, Any], bool]:
    """Ingest a PDF once per fingerprint and cache its result in session state.

    Returns ``(record, is_newly_processed)``.
    """
    existing = ingestion_records.get(fingerprint)
    if existing is not None:
        return existing, False

    try:
        pipeline = get_pipeline()
        result = pipeline.ingest_pdf(uploaded_file, filename=filename)
        record: dict[str, Any] = {
            "name": result.filename,
            "status": "ingested",
            "pages": result.total_pages,
            "chunks_created": result.chunks_created,
            "chunks_stored": result.chunks_stored,
            "message": (
                f"Indexed {result.chunks_stored} chunk"
                f"{'s' if result.chunks_stored != 1 else ''} "
                f"from {result.total_pages} page"
                f"{'s' if result.total_pages != 1 else ''}."
            ),
        }
    except DuplicateDocumentError as exc:
        record = {
            "name": filename,
            "status": "duplicate",
            "pages": None,
            "chunks_created": 0,
            "chunks_stored": 0,
            "message": str(exc),
        }
    except IngestionPipelineError as exc:
        record = {
            "name": filename,
            "status": "error",
            "pages": None,
            "chunks_created": 0,
            "chunks_stored": 0,
            "message": str(exc),
        }
    except Exception as exc:
        record = {
            "name": filename,
            "status": "error",
            "pages": None,
            "chunks_created": 0,
            "chunks_stored": 0,
            "message": f"Unexpected error while indexing '{filename}': {exc}",
        }

    ingestion_records[fingerprint] = record
    return record, True


def _map_valid_files(
    uploaded_files: list[Any] | None,
    valid_docs: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], Any]]:
    """Pair each deduplicated metadata entry with its original uploaded file object."""
    if not uploaded_files or not valid_docs:
        return []

    lookup: dict[tuple[str, int], Any] = {}
    for file_obj in uploaded_files:
        name = (getattr(file_obj, "name", "") or "").strip()
        size = getattr(file_obj, "size", None)
        if name and size is not None:
            lookup.setdefault((name, size), file_obj)

    paired: list[tuple[dict[str, Any], Any]] = []
    for doc in valid_docs:
        file_obj = lookup.get((doc["name"], doc["size"]))
        if file_obj is not None:
            paired.append((doc, file_obj))
    return paired


def _render_doc_card(doc: dict[str, Any], record: dict[str, Any] | None) -> None:
    """Render a compact status card for one uploaded PDF."""
    with st.container(border=True):
        st.markdown(f"**{doc['name']}**")
        if record is None:
            st.caption(f"Size: {doc['size_label']} · Pending")
            return

        status = record.get("status")
        if status == "ingested":
            st.caption(
                f"Size: {doc['size_label']} · "
                f"{record.get('pages', 0)} page(s) · "
                f"{record.get('chunks_stored', 0)} chunk(s)"
            )
            st.caption(":green[:material/check_circle:] Indexed")
        elif status == "duplicate":
            st.caption(f"Size: {doc['size_label']}")
            st.caption(":orange[:material/info:] Already indexed (duplicate skipped)")
        else:
            st.caption(f"Size: {doc['size_label']}")
            st.caption(":red[:material/error:] Failed to index")


def render_sidebar(
    app_status: dict[str, Any],
    on_new_chat: Callable[[], None],
    get_pipeline: Callable[[], Any],
    get_stored_chunk_count: Callable[[], int],
) -> None:
    """Render the BigBro-AI sidebar with PDF ingestion and live status."""
    with st.sidebar:
        # --- Branding ---
        st.markdown(
            """
            <div class="bb-brand">
                <div class="bb-brand-title">BigBro-AI</div>
                <div class="bb-brand-subtitle">AI Learning &amp; Coding Companion</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("RAG PDF Question-Answering Assistant")

        st.divider()

        # --- New Chat section ---
        st.subheader("New chat")
        if st.button(
            "Start new chat",
            key="sidebar_new_chat_btn",
            type="primary",
            icon=":material/add_comment:",
            width="stretch",
            help="Clear conversation messages while keeping indexed PDFs in ChromaDB.",
        ):
            on_new_chat()
            st.toast("Started a new chat.", icon=":material/check_circle:")
            st.rerun()
        st.caption("Indexed PDFs stay available in the vector database.")

        st.divider()

        # --- Document Upload section ---
        st.subheader("Documents")
        uploader_key = f"pdf_uploader_{st.session_state.get('uploader_version', 0)}"
        ingestion_records: dict[str, dict[str, Any]] = st.session_state.setdefault(
            "ingestion_records", {}
        )
        doc_records: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
        fresh_feedback: list[dict[str, Any]] = []

        try:
            uploaded_files = st.file_uploader(
                "Upload PDF files",
                type=["pdf"],
                accept_multiple_files=True,
                max_upload_size=MAX_FILE_SIZE_MB,
                key=uploader_key,
                help=f"Upload one or more PDF files (max {MAX_FILE_SIZE_MB} MB each).",
            )
            valid_docs, rejected_docs = process_uploaded_files(uploaded_files)
            st.session_state["uploaded_docs"] = valid_docs
            st.session_state["rejected_docs"] = rejected_docs

            for doc, file_obj in _map_valid_files(uploaded_files, valid_docs):
                fingerprint = compute_file_fingerprint(file_obj, filename=doc["name"])
                if fingerprint not in ingestion_records:
                    with st.spinner(f"Indexing {doc['name']}..."):
                        record, is_new = ingest_uploaded_file(
                            uploaded_file=file_obj,
                            filename=doc["name"],
                            fingerprint=fingerprint,
                            ingestion_records=ingestion_records,
                            get_pipeline=get_pipeline,
                        )
                else:
                    record, is_new = ingestion_records[fingerprint], False

                doc_records.append((doc, record))
                if is_new:
                    fresh_feedback.append(record)
        except Exception as exc:
            st.error(f"Unable to process uploaded files: {exc}")
            valid_docs = st.session_state.get("uploaded_docs", [])
            rejected_docs = []

        for item in rejected_docs:
            st.warning(f"Skipped **{item['name']}**: {item['reason']}")

        for record in fresh_feedback:
            if record["status"] == "ingested":
                st.success(f"**{record['name']}**: {record['message']}")
            elif record["status"] == "duplicate":
                st.warning(f"**{record['name']}**: {record['message']}")
            else:
                st.error(f"**{record['name']}**: {record['message']}")

        # --- Uploaded Document List ---
        st.markdown("**Uploaded documents**")
        if doc_records:
            total_bytes = sum(doc["size"] for doc, _ in doc_records)
            st.caption(
                f"{len(doc_records)} PDF{'s' if len(doc_records) != 1 else ''} "
                f"· {format_file_size(total_bytes)} total"
            )
            for doc, record in doc_records:
                _render_doc_card(doc, record)
        else:
            st.caption("No PDFs uploaded in this session.")

        st.divider()

        # --- Application Status ---
        st.subheader("Application status")
        api_key_ready = bool(app_status.get("api_key_configured", False))
        env_name = app_status.get("app_env", "development")
        model_name = app_status.get("gemini_model", "Not set")
        message_count = len(st.session_state.get("messages", []))

        try:
            stored_chunks = get_stored_chunk_count()
            kb_label = f"{stored_chunks} chunk{'s' if stored_chunks != 1 else ''}"
        except Exception:
            kb_label = "Unavailable"

        status_rows = [
            ("UI", "Ready"),
            ("Environment", env_name),
            ("Model", model_name),
            ("API key", "Configured" if api_key_ready else "Not configured"),
            ("Knowledge base", kb_label),
            ("Session PDFs", str(len(doc_records))),
            ("Messages", str(message_count)),
        ]
        with st.container(border=True):
            for label, value in status_rows:
                col_label, col_value = st.columns([1.2, 1.3])
                col_label.caption(label)
                col_value.markdown(
                    f"<div class='bb-status-val'>{html.escape(str(value))}</div>",
                    unsafe_allow_html=True,
                )
